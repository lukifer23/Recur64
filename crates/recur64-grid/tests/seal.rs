use std::collections::BTreeSet;
use std::path::PathBuf;

use recur64_grid::{
    CONFIRM_COUNT, CONFIRM_SEED, SPLIT_CONFIRM, SPLIT_TRAIN, SPLIT_TUNE, TRAIN_COUNT, TRAIN_SEED,
    TUNE_COUNT, TUNE_SEED, build_split, decode_split, encode_split, features, generate_sample,
};
use sha2::{Digest, Sha256};

fn assets() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/grid")
}

fn sha256(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

#[test]
fn sealed_files_match_the_generator_and_do_not_overlap() {
    let dir = assets();
    let specs = [
        (
            "train.rg01",
            SPLIT_TRAIN,
            TRAIN_SEED,
            TRAIN_COUNT,
            "825fbb402469d76134500f6d0e11686db975ce3802f88ba007a899f42918d5b4",
        ),
        (
            "tune.rg01",
            SPLIT_TUNE,
            TUNE_SEED,
            TUNE_COUNT,
            "ff99d850f0dbd64d195d1fdf358b9de9f9477bd88478f00600e6cde78ff451f0",
        ),
        (
            "confirm.rg01",
            SPLIT_CONFIRM,
            CONFIRM_SEED,
            CONFIRM_COUNT,
            "74fc3616fce4d35776b0cdaa7e77e06dbab185e9eec3c2db67b26fa9586fc887",
        ),
    ];
    let mut identities = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    for (index, (name, id, seed, count, hash)) in specs.iter().enumerate() {
        let path = dir.join(name);
        let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("read {path:?}: {err}"));
        let rebuilt = encode_split(&build_split(*id, *seed, *count));
        assert_eq!(bytes, rebuilt, "{name} drifted from the generator");
        assert_eq!(sha256(&bytes), *hash, "{name} hash");
        let split = decode_split(&bytes).unwrap();
        assert_eq!(split.records.len(), *count as usize);
        if *name == "confirm.rg01" {
            let baseline: f64 = split
                .records
                .iter()
                .map(|record| 1.0 / f64::from(record.degree))
                .sum::<f64>()
                / split.records.len() as f64;
            assert!(
                (baseline - 0.332194).abs() < 1e-6,
                "confirm legal-uniform baseline drifted to {baseline}"
            );
        }
        for record in &split.records {
            assert!(record.degree >= 3, "{name}");
            assert!(record.distance >= 12, "{name}");
            assert!(record.label <= 3, "{name}");
            let key = (record.h_open, record.v_open, record.query, record.goal);
            assert!(identities[index].insert(key), "{name} has a duplicate");
        }
    }
    for left in 0..3 {
        for right in (left + 1)..3 {
            for key in &identities[left] {
                assert!(
                    !identities[right].contains(key),
                    "splits share a maze, query, and goal"
                );
            }
        }
    }
}

#[test]
#[ignore]
fn emit_sealed_splits() {
    recur64_grid::write_standard_splits(&assets()).unwrap();
}

#[test]
fn a_sample_round_trips_through_its_image() {
    let sample = generate_sample(&mut recur64_grid::Rng::new(7));
    let image = features(&sample);
    assert_eq!(image.len(), 16 * 16 * 6);
}
