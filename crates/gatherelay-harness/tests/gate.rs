//! 1. **C1 / seed 11 — STABILITY** — here. The THREE deterministic public arms
//!    must reproduce their canonical witness. This is the bit-identity check: if
//!    a change moves any of these numbers, it was not neutral. (MAPPO is not one
//!    of them — see `C1_SEED11_FAR` below; it is asserted as a REGIME instead.)
//!
//! `#[ignore]`d by default because it is SLOW (seconds per arm). Run explicitly:
//!
//! ```text
//! cargo test -p gatherelay-harness --test gate --release -- --ignored --nocapture
//! ```

use gatherelay_harness::cooperation::{self, Cell, Model};

/// Short label for a model — `Model::short()` is `pub(crate)`, so tests
/// need their own. Kept in sync manually; if it drifts, the gate still
/// works (it checks `far`, not the label).
fn model_label(m: Model) -> &'static str {
    match m {
        Model::Q => "Q",
        Model::Sarsa => "SARSA",
        Model::SarsaLambda => "SARSA(λ)",
        Model::Mc => "MC",
        Model::RisenLearning => "Risen Learning",
        Model::Mappo => "MAPPO",
        Model::ActorCritic => "AC",
        Model::Bc => "BC",
        Model::External => "EXT",
    }
}

/// The canonical witness for C1 / seed 11, measured and stable.
///
/// | Model | far | near | far_relayed |
/// |-------|-----|------|-------------|
/// | Q     | 0   | >0   | 0           |
/// | SARSA | 7700| >0   | >0          |
/// | MC    | 3850| >0   | >0          |
///
/// Exact equality presupposes a **deterministic** quantity. Q, SARSA and MC are:
/// same seed, same figure, always. **MAPPO is not, from one seed to the next**, and
/// the archived campaign says so:
///
/// ```text
/// MAPPO × C1, far    seed 11 : 7700     seed 42 : 7700
///                    seed 97 :    0     seed 123:    0     seed 777 : 0
/// ```
const C1_SEED11_FAR: &[(Model, u32)] = &[(Model::Q, 0), (Model::Sarsa, 7700), (Model::Mc, 3850)];

/// What the gate can honestly assert about a bimodal quantity is not a value but a
/// **REGIME**: how many seeds reach the world's full reach. Measured 2/5 twice, on
/// two different encodings — *the stability of that RATIO is the property, not the
/// stability of any one draw.*
const CAMPAIGN_SEEDS: &[u64] = &[11, 42, 97, 123, 777];
/// C1's full reach — what a MAPPO that found the relay returns.
const MAPPO_FULL_FAR: u32 = 7700;
const MAPPO_MIN_SUCCESSES: usize = 2;

/// Parse the `far` field from the JSON string returned by `run_arm`.
fn parse_far(json: &str) -> u32 {
    // The JSON is a flat object with a "far" field. We avoid a serde
    // dependency in tests by extracting the field directly.
    let key = "\"far\":";
    let start = json
        .find(key)
        .unwrap_or_else(|| panic!("'far' field not found in run_arm JSON: {json}"))
        + key.len();
    let rest = &json[start..];
    let end = rest.find(',').unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse::<u32>()
        .unwrap_or_else(|_| panic!("'far' field is not a u32 in run_arm JSON: {json}"))
}

/// The three deterministic public arms must reproduce their canonical `far`.
/// If any number moves, the change was not neutral — the gate FAILS.
#[test]
#[ignore = "gate: C1/seed 11 stability — run explicitly, see doc comment"]
fn gate_c1_seed11_stability() {
    let cell = Cell::C1NearClear;
    let seed = 11;

    eprintln!("GATE C1/seed 11 — STABILITY (3 DETERMINISTIC arms)");
    eprintln!("  Expected: Q=0 · SARSA=7700 · MC=3850");
    eprintln!("  MAPPO is NOT here: it is bimodal on C1 (2/5). See");
    eprintln!("     `gate_c1_mappo_regime`, which asserts it as a REGIME.");
    eprintln!();

    let mut failures: Vec<String> = Vec::new();

    for &(model, expected_far) in C1_SEED11_FAR {
        let json = cooperation::run_arm_with(model, cell, seed, None);
        let far = parse_far(&json);

        let status = if far == expected_far { "" } else { "❌" };
        eprintln!(
            "  {status} {:>6} far = {far:>5} (expected {expected_far:>5})",
            model_label(model)
        );

        if far != expected_far {
            failures.push(format!(
                "{}: far = {far}, expected {expected_far}",
                model_label(model)
            ));
        }
    }

    eprintln!();

    if failures.is_empty() {
        eprintln!("GATE C1 — PASSED. The three deterministic arms are bit-identical.");
    } else {
        eprintln!("GATE C1 — FAILED. {} arm(s) moved:", failures.len());
        for f in &failures {
            eprintln!("    • {f}");
        }
        panic!("C1 stability gate failed: {} arm(s) moved", failures.len());
    }
}

/// MAPPO is bimodal on C1: it finds the relay chain, or it does not. What is guarded
/// is therefore not a figure but **how many seeds reach the full reach** — a ratio
/// that is stable where no single draw is.
///
/// # Why it is SEPARATE from the stability gate
///
/// It does not say WHICH seeds succeed. An encoding substitution moved the success
/// from seed 11 to seed 97 without changing the ratio — *and that is exactly the kind
/// of displacement an exact equality denounced wrongly.* If the identity of the
/// winning seeds ever becomes a claim, it will need another gate, and saying so.
#[test]
#[ignore = "gate: C1/MAPPO regime — 5 seeds, ~30 min, run before publishing"]
fn gate_c1_mappo_regime() {
    let cell = Cell::C1NearClear;

    eprintln!("GATE C1/MAPPO — REGIME (5 campaign seeds)");
    eprintln!(
        "  Expected: at least {MAPPO_MIN_SUCCESSES} seeds out of {} at far = {MAPPO_FULL_FAR}",
        CAMPAIGN_SEEDS.len()
    );
    eprintln!();

    let mut successes = 0usize;
    for &seed in CAMPAIGN_SEEDS {
        let json = cooperation::run_arm_with(Model::Mappo, cell, seed, None);
        let far = parse_far(&json);
        let full = far == MAPPO_FULL_FAR;
        if full {
            successes += 1;
        }
        eprintln!(
            "  {} seed {seed:>4} far = {far:>5}",
            if full { "" } else { "·" }
        );
    }

    eprintln!();
    eprintln!(
        "MEASURED REGIME: {successes}/{} (floor {MAPPO_MIN_SUCCESSES})",
        CAMPAIGN_SEEDS.len()
    );
    assert!(
        successes >= MAPPO_MIN_SUCCESSES,
        "MAPPO's regime on C1 fell to {successes}/{} — the measured floor is \
         {MAPPO_MIN_SUCCESSES}, twice, on two different encodings",
        CAMPAIGN_SEEDS.len()
    );
}

// And it deferred "to the private crate's test suite", which did not exist.
// *A pointer to an empty address costs more than a declared gap: the first
// reads as coverage.*

/// The repository's four deterministic models. **MAPPO is not among them**, for the
/// two reasons that already excluded it from `C1_SEED11_FAR`: it is bimodal from one
/// seed to the next, and it costs ~12 minutes per arm (CI yardstick:
/// `gate_c1_mappo_regime`, 5 arms, 3 654 s).
const DETERMINISTIC_MODELS: &[Model] = &[Model::Q, Model::Sarsa, Model::Mc, Model::Bc];

/// A cell's short label — `Cell::name()` is `pub(crate)`, like `Model::short()`. Same
/// workaround as `model_label` just above, and the same reservation: if it drifts the
/// gate still works (it compares `far`, not labels).
fn cell_label(c: Cell) -> &'static str {
    match c {
        Cell::C1NearClear => "C1",
        Cell::C2FarClear => "C2",
        Cell::C3NearForest => "C3",
        Cell::C4FarForest => "C4",
        Cell::C5Composition => "C5",
    }
}

/// The five cells, named here rather than imported: `ALL_CELLS` is `pub(crate)`, and
/// an integration test lives outside.
const EVERY_CELL: &[Cell] = &[
    Cell::C1NearClear,
    Cell::C2FarClear,
    Cell::C3NearForest,
    Cell::C4FarForest,
    Cell::C5Composition,
];

/// # What it does assert
///
/// The one invariant the whole bench rests on and that nothing guarded: **same seed,
/// same figure, always.** Each arm is run twice in the same process, and the two
/// readings must be equal.
///
/// A bench one of whose arms stops being deterministic returns figures no campaign
/// can replay — and **no verdict would see it**, exactly as the 5/5 verdict did not
/// see C3's drift.
///
/// **It catches no drift of VALUE.** A fix moving `MC × C3` from 924 to 2310 leaves
/// it green. *It guards REPRODUCIBILITY, not STABILITY* — and for stability, C1
/// remains the only cell with anything to assert it with.
#[test]
#[ignore = "gate: 200 arms over five cells — run explicitly, see the `gate-determinism` job"]
fn gate_all_cells_are_deterministic() {
    println!(
        "DETERMINISM GATE — {} models × {} cells × {} seeds, two passes",
        DETERMINISTIC_MODELS.len(),
        EVERY_CELL.len(),
        CAMPAIGN_SEEDS.len()
    );
    println!("   it guards REPRODUCIBILITY, not stability: a drift of value leaves");
    println!("      it green. See the doc comment.");
    println!("   MAPPO is not in it — bimodal, and ~12 min per arm.");

    let mut mismatches: Vec<String> = Vec::new();
    let mut arms = 0usize;

    for &model in DETERMINISTIC_MODELS {
        for &cell in EVERY_CELL {
            for &seed in CAMPAIGN_SEEDS {
                let first = parse_far(&cooperation::run_arm_with(model, cell, seed, None));
                let second = parse_far(&cooperation::run_arm_with(model, cell, seed, None));
                arms += 2;
                if first != second {
                    mismatches.push(format!(
                        "{} × {} seed {seed}: {first} then {second}",
                        model_label(model),
                        cell_label(cell)
                    ));
                }
            }
        }
    }

    if mismatches.is_empty() {
        println!(
            "\nDETERMINISM GATE — PASSED. {arms} arms, {} pairs, no divergence.",
            arms / 2
        );
    } else {
        panic!(
            "DETERMINISM GATE — FAILED. {} arms return two figures:\n    • {}\n\n\
             A non-deterministic arm returns figures no campaign can replay, and no \
             verdict sees it.",
            mismatches.len(),
            mismatches.join("\n    • ")
        );
    }
}
