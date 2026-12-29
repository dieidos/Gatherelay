//! Test wrappers — delegate to `gatherelay_harness::cooperation`.
//!
//! - `cargo cooperation` (or `cargo test --test cooperation_challenge
//!   cooperation_bench`) — ONE canonical seed, records the replay JSONs
//!   that feed `cargo viz`.
//! - `cargo test -p gatherelay-harness --test cooperation_challenge --release
//!   -- --ignored` — the 5-seed validation: the matrix is measured on EVERY
//!   seed, and NO replay is written (multi-seed recording would overwrite the
//!   seed-11 gallery).

use gatherelay_harness::cooperation;

/// The single-seed campaign — 5 models × 5 cells, and it records the replays
/// that feed `cargo viz`.
///
/// Rule 15 of [`METHODOLOGY.md`] says the unit of a benchmark is the ARM, never
/// the hour. This test is a CAMPAIGN wearing a test's clothes: once C5 became
/// the long chain (`far_x = 16`), it stopped returning inside an hour. A gate
/// nobody can afford to run is not a gate — and `cargo test` had quietly become
/// something you skip before committing.
///
/// ```text
/// cargo run --release --bin cooperation -- --model q --cell C5 --seed 11
/// ```
///
/// Run this one explicitly when the verdict table itself changes, and run it
/// with `-- --nocapture`: without it `cargo test` buffers everything until the
/// end, which is rule 16 broken by the harness rather than by the bench.
#[test]
#[ignore = "campaign: 4 models x 4 cells (viz profile) — run explicitly, see the doc comment"]
fn cooperation_bench() {
    cooperation::run(false);
}

/// The robustness judge: 5 seeds × 5 models × 5 cells under the dual criterion.
#[test]
#[ignore = "long: 5-seed validation, measured"]
fn cooperation_validation_5_seeds() {
    cooperation::campaign(false);
}
