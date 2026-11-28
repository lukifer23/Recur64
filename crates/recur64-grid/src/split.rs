//! Canonical split files. Little-endian. The byte layout is the seal.

use std::fs;
use std::path::Path;

use crate::maze::{CELLS, DIR_WEST, HEIGHT, WIDTH, generate_sample};
use crate::rng::Rng;

pub const MAGIC: &[u8; 4] = b"RG01";
pub const VERSION: u32 = 1;
pub const SPLIT_TRAIN: u32 = 1;
pub const SPLIT_TUNE: u32 = 2;
pub const SPLIT_CONFIRM: u32 = 3;

pub const TRAIN_SEED: u64 = 0x6772_6964_0000_0001;
pub const TUNE_SEED: u64 = 0x6772_6964_0000_0002;
pub const CONFIRM_SEED: u64 = 0x6772_6964_0000_0003;
pub const TRAIN_COUNT: u32 = 8192;
pub const TUNE_COUNT: u32 = 1024;
pub const CONFIRM_COUNT: u32 = 2048;

const H_BYTES: usize = (HEIGHT * (WIDTH - 1) + 7) / 8;
const V_BYTES: usize = ((HEIGHT - 1) * WIDTH + 7) / 8;
pub const RECORD_LEN: usize = H_BYTES + V_BYTES + 8;
const HEADER_LEN: usize = 4 + 4 + 4 + 4 + 8 + 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitFile {
    pub split_id: u32,
    pub seed: u64,
    pub records: Vec<Record>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub h_open: [bool; HEIGHT * (WIDTH - 1)],
    pub v_open: [bool; (HEIGHT - 1) * WIDTH],
    pub query: u16,
    pub goal: u16,
    pub label: u8,
    pub degree: u8,
    pub distance: u16,
}

pub fn encode_split(split: &SplitFile) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + split.records.len() * RECORD_LEN);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&split.split_id.to_le_bytes());
    out.extend_from_slice(&(split.records.len() as u32).to_le_bytes());
    out.extend_from_slice(&split.seed.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for record in &split.records {
        debug_assert!(record.query < CELLS as u16);
        debug_assert!(record.goal < CELLS as u16);
        debug_assert!(record.label <= DIR_WEST);
        push_bits(&mut out, &record.h_open);
        push_bits(&mut out, &record.v_open);
        out.extend_from_slice(&record.query.to_le_bytes());
        out.extend_from_slice(&record.goal.to_le_bytes());
        out.push(record.label);
        out.push(record.degree);
        out.extend_from_slice(&record.distance.to_le_bytes());
    }
    out
}

pub fn decode_split(bytes: &[u8]) -> Result<SplitFile, String> {
    if bytes.len() < HEADER_LEN || &bytes[0..4] != MAGIC {
        return Err("not an RG01 split".to_string());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != VERSION {
        return Err(format!("unsupported grid split version {version}"));
    }
    let split_id = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let seed = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let reserved = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    if reserved != 0 {
        return Err("reserved header word is not zero".to_string());
    }
    let need = HEADER_LEN + count * RECORD_LEN;
    if bytes.len() != need {
        return Err(format!("split length {0} != {need}", bytes.len()));
    }
    let mut records = Vec::with_capacity(count);
    for index in 0..count {
        let start = HEADER_LEN + index * RECORD_LEN;
        let body = &bytes[start..start + RECORD_LEN];
        let h_open = read_bits::<{ HEIGHT * (WIDTH - 1) }>(&body[0..H_BYTES]);
        let v_open = read_bits::<{ (HEIGHT - 1) * WIDTH }>(&body[H_BYTES..H_BYTES + V_BYTES]);
        let rest = &body[H_BYTES + V_BYTES..];
        records.push(Record {
            h_open,
            v_open,
            query: u16::from_le_bytes(rest[0..2].try_into().unwrap()),
            goal: u16::from_le_bytes(rest[2..4].try_into().unwrap()),
            label: rest[4],
            degree: rest[5],
            distance: u16::from_le_bytes(rest[6..8].try_into().unwrap()),
        });
    }
    Ok(SplitFile {
        split_id,
        seed,
        records,
    })
}

pub fn build_split(split_id: u32, seed: u64, count: u32) -> SplitFile {
    let mut rng = Rng::new(seed);
    let records = (0..count)
        .map(|_| {
            let sample = generate_sample(&mut rng);
            Record {
                h_open: sample.maze.h_open,
                v_open: sample.maze.v_open,
                query: sample.query,
                goal: sample.goal,
                label: sample.label,
                degree: sample.degree,
                distance: sample.distance,
            }
        })
        .collect();
    SplitFile {
        split_id,
        seed,
        records,
    }
}

pub fn write_standard_splits(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    for (name, id, seed, count) in [
        ("train.rg01", SPLIT_TRAIN, TRAIN_SEED, TRAIN_COUNT),
        ("tune.rg01", SPLIT_TUNE, TUNE_SEED, TUNE_COUNT),
        ("confirm.rg01", SPLIT_CONFIRM, CONFIRM_SEED, CONFIRM_COUNT),
    ] {
        let bytes = encode_split(&build_split(id, seed, count));
        fs::write(dir.join(name), bytes)?;
    }
    Ok(())
}

fn push_bits(out: &mut Vec<u8>, bits: &[bool]) {
    let start = out.len();
    let nbytes = bits.len().div_ceil(8);
    out.resize(start + nbytes, 0);
    for (index, bit) in bits.iter().enumerate() {
        if *bit {
            out[start + index / 8] |= 1 << (index % 8);
        }
    }
}

fn read_bits<const N: usize>(bytes: &[u8]) -> [bool; N] {
    let mut out = [false; N];
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = bytes[index / 8] & (1 << (index % 8)) != 0;
    }
    out
}
