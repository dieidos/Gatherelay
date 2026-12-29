//! **Mixed teams — two species facing the same dilemma.**
//!
//! The question a mixed team asks is not *can two species cooperate*; it is
//! **what does sealed memory add to what the world already transmits?** That is
//! read as the gap between two arms — one without channel (pure stigmergy, the
//! world as the only medium) and one with — and neither arm exists if a team
//! can hold only one species.

use gatherelay::envs::gatherelay::{GatherelayConfig, Preset};
use gatherelay_harness::drivers::iql::IqlTeam;
use gatherelay_harness::learner::LearnerKind;

fn config() -> GatherelayConfig {
    GatherelayConfig::preset(Preset::Small)
}

/// A mixed team really holds both species, seat by seat.
///
/// Without the accessor this would be untestable, and "the team is mixed" would
/// be a claim resting on the constructor having been called — not on anything
/// observed.
#[test]
fn a_mixed_team_holds_one_species_per_seat() {
    let cfg = config();
    let kinds: Vec<LearnerKind> = (0..cfg.n_agents)
        .map(|i| {
            if i % 2 == 0 {
                LearnerKind::Baseline
            } else {
                LearnerKind::Mc
            }
        })
        .collect();

    let team = IqlTeam::new_mixed(&cfg, &kinds, 11, None);

    assert_eq!(
        team.kinds(),
        kinds.as_slice(),
        "the seats were not honoured"
    );
    assert!(
        team.kinds().contains(&LearnerKind::Baseline) && team.kinds().contains(&LearnerKind::Mc),
        "the team came back single-species — there is nothing mixed to measure"
    );
}

/// Either would build a team whose composition is not the one asked for, and
/// every number it produced would be attributed to the wrong mix — silently.
/// That is the exact failure family this repository spent a day finding.
#[test]
#[should_panic(expected = "mismatched list")]
fn too_few_kinds_stops_instead_of_cycling() {
    let cfg = config();
    assert!(cfg.n_agents > 1, "this test needs a team of at least two");
    IqlTeam::new_mixed(&cfg, &[LearnerKind::Baseline], 11, None);
}

/// And too MANY stops as well — the asymmetric case is the one a `min()` would
/// have swallowed.
#[test]
#[should_panic(expected = "mismatched list")]
fn too_many_kinds_stops_too() {
    let cfg = config();
    let kinds = vec![LearnerKind::Baseline; cfg.n_agents + 1];
    IqlTeam::new_mixed(&cfg, &kinds, 11, None);
}

/// `new` delegates to `new_mixed`, so a uniform team must be indistinguishable
/// from what `new` built before mixed teams existed. There is one constructor
/// and no second body to drift — this test is what makes that a fact rather
/// than an intention.
///
/// It asserts on the SEATS, which is what `spawn_learner` now reads: the arms
/// themselves are checked by the bit-identical protocol on the five models,
/// which no unit test can replace.
#[test]
fn a_uniform_mixed_team_is_the_team_new_builds() {
    let cfg = config();
    for kind in [
        LearnerKind::Baseline,
        LearnerKind::Mc,
        LearnerKind::Sarsa,
        LearnerKind::QLambda,
    ] {
        let by_new = IqlTeam::new(&cfg, kind, 11, None);
        let by_mixed = IqlTeam::new_mixed(&cfg, &vec![kind; cfg.n_agents], 11, None);
        assert_eq!(
            by_new.kinds(),
            by_mixed.kinds(),
            "`new` and `new_mixed` disagree on a uniform team of {kind:?}"
        );
        assert_eq!(
            by_new.kinds().len(),
            cfg.n_agents,
            "`new` did not give every agent a seat"
        );
    }
}
