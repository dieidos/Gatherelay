//! **The socket publishes the DENOMINATOR** — not just the count.
//!
//! `exam_*` has printed the fulfilment rates on the console since Regime II
//! step 1, then dropped them: `run_arm` serialised `far` and nothing to read it
//! against. A third party therefore received `far = 3850` with no way to know
//! whether the world had allowed 3850 or 7700 — the same number meaning
//! "perfect" or "half", indistinguishably.

use gatherelay_harness::bench::{Cell, Model, run_arm};

/// Pull one integer field out of the arm's JSON. Deliberately crude: the point
/// is to read what a third party reads, not to re-implement a parser.
fn field(json: &str, name: &str) -> u64 {
    let key = format!("\"{name}\":");
    let start = json
        .find(&key)
        .unwrap_or_else(|| panic!("field `{name}` missing from the arm JSON:\n{json}"))
        + key.len();
    let rest = &json[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end]
        .parse()
        .unwrap_or_else(|_| panic!("field `{name}` is not an integer:\n{json}"))
}

/// SARSA on C1 is the cheapest arm that actually banks: it relays perfectly,
/// so the reachable and the banked coincide — which makes the assertion below
/// exact rather than approximate.
#[test]
fn an_arm_publishes_what_the_world_allowed_not_only_what_was_banked() {
    let json = run_arm(Model::Sarsa, Cell::C1NearClear, 11);

    eprintln!(
        "JSON = {}",
        &json[..json.find("\"regard\"").unwrap_or(json.len())]
    );
    let far = field(&json, "far");
    let reach_far = field(&json, "reach_far");
    let reach_total = field(&json, "reach_total");

    assert!(
        reach_far > 0,
        "reach_far came out zero — the field is present but carries nothing:\n{json}"
    );
    assert!(
        reach_total >= reach_far,
        "reach_total ({reach_total}) is below reach_far ({reach_far}): the total \
         must include the far it contains"
    );

    // Nobody banks more than the world allowed. If this ever fires, the
    // denominator is measuring a different world from the numerator — which is
    // exactly the defect the oracle was caught in on C5.
    assert!(
        far <= reach_far,
        "banked far ({far}) exceeds what was reachable ({reach_far}) — numerator \
         and denominator do not describe the same world"
    );
}

#[test]
fn a_tabular_arm_reports_nothing_and_says_so_in_the_shape() {
    let json = run_arm(Model::Sarsa, Cell::C1NearClear, 11);

    assert!(
        json.contains("\"reports\":"),
        "the `reports` field has vanished from the published surface:\n{json}"
    );
    assert!(
        json.contains("\"reports\":[]"),
        "a TABULAR arm reported something — yet it has no instrument to declare, \
         and a Q-table report would be a report of nothing:\n{json}"
    );
}
