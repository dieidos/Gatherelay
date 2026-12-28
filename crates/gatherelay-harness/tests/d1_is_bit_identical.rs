//! The arena moved code out of the bench — `is_a_win`, the profiles, the cells, the tutor
//! into `gatherelay::play` — under the promise that no reading of D1 moves: no version
//! bump, D1 is still `Gatherelay-Bench-v1`. This guard holds that promise on arms of the
//! committed campaign (`bench/results/D1_v1/`): each is replayed NOW through `run_arm`
//! and its counts must be the committed ones, to the unit.
//!
//! The sample is the tabular learners on every cell at the first canonical seed — the
//! arms this suite can afford on each run. The 125 arms are replayed by the campaign
//! gate (phase 10), never here: *a sample is a sentinel, not the measure*.

use gatherelay_harness::bench::{Cell, Model, run_arm};

fn field(json: &str, key: &str) -> String {
    let at = json
        .find(&format!("\"{key}\":"))
        .unwrap_or_else(|| panic!("no `{key}` in {json:.200}"));
    let rest = json[at + key.len() + 3..].trim_start();
    rest.chars()
        .take_while(|c| !matches!(c, ',' | '}' | '\n' | '\r'))
        .collect::<String>()
        .trim()
        .to_string()
}

#[test]
fn the_committed_d1_arms_replay_to_the_unit() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/results/D1_v1");
    let models = [(Model::Q, "q"), (Model::Sarsa, "sarsa")];
    let cells = [
        (Cell::C1NearClear, "C1"),
        (Cell::C2FarClear, "C2"),
        (Cell::C3NearForest, "C3"),
        (Cell::C4FarForest, "C4"),
        (Cell::C5Composition, "C5"),
    ];
    let mut checked = 0;
    for (model, slug) in models {
        for (cell, id) in cells {
            let path = format!("{dir}/{slug}_{id}_11.json");
            let committed =
                std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let now = run_arm(model, cell, 11);
            for key in [
                "near",
                "far",
                "far_relayed",
                "win",
                "reach_far",
                "reach_total",
            ] {
                assert_eq!(
                    field(&now, key),
                    field(&committed, key),
                    "D1 moved: {slug} × {id} × 11, `{key}` — decision 26 promised bit-identity"
                );
            }
            checked += 1;
        }
    }
    println!("D1 — {checked} committed arms replayed to the unit");
}
