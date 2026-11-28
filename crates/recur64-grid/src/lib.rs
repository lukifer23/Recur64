//! Recur64 grid task.
//!
//! A 16×16 perfect maze, rendered as a 6-channel cell image, with an exact
//! shortest-path label. This crate has no model and no GPU path. The sealed
//! splits it writes are the data contract for `docs/GRID_PREREG.md`.

mod maze;
mod rng;
mod split;

pub use maze::{
    DIR_EAST, DIR_NORTH, DIR_SOUTH, DIR_WEST, FEATURES, HEIGHT, SAMPLE_ATTEMPTS, WIDTH, features,
    generate_sample,
};
pub use rng::Rng;
pub use split::{
    CONFIRM_COUNT, CONFIRM_SEED, MAGIC, RECORD_LEN, SPLIT_CONFIRM, SPLIT_TRAIN, SPLIT_TUNE,
    SplitFile, TRAIN_COUNT, TRAIN_SEED, TUNE_COUNT, TUNE_SEED, build_split, decode_split,
    encode_split, write_standard_splits,
};
