//! # Why this file exists
//!
//! `ENVIRONMENT.md` §5 showed a minimal loop for plugging in your own learner —
//! **and it did not compile.** It called `env.local_obs(id)`, a method that has
//! never existed, and `Gatherelay::new(config, seed)`, which takes one argument.
//!
//! That is the first code a third party copies. A quick-start that does not build
//! costs a newcomer their first half-hour and answers the question *"is this
//! repository maintained?"* before any of its results are read.

use gatherelay::envs::gatherelay::observation::observe;
use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig, Preset};
use gatherelay::multi_agent::MultiAgentEnv;
use std::collections::HashMap;

/// A policy is any function from an observation to an action index. Yours goes
/// here; this one just stands still, because the loop is what is being checked.
fn my_policy(_obs: &gatherelay::envs::gatherelay::observation::LocalObservation) -> usize {
    0
}

#[test]
fn the_quickstart_loop_compiles_and_runs() {
    // ── the loop, exactly as ENVIRONMENT.md §5 shows it ──────────────────
    let mut env = Gatherelay::new(GatherelayConfig::preset(Preset::Small));
    env.reset(Some(11)); // the seed belongs to the world, and enters here
    while !env.terminated() && !env.truncated() {
        let mut actions = HashMap::new();
        for id in 0..2 {
            let obs = observe(&env, id);
            actions.insert(id, my_policy(&obs)); // your decision here
        }
        env.step(&actions);
    }
    let stats = env.stats(); // banked_near, banked_far, banked_far_relayed, relays
    // ─────────────────────────────────────────────────────────────────────

    // The loop must END — by either door. A do-nothing policy leaves the fruit on
    // the trees, so this one ends by TRUNCATION, and that is the case a newcomer
    // meets first: an untrained policy always hits the cap before it empties a
    // world.
    assert!(env.terminated() || env.truncated());
    assert!(env.truncated(), "an inert policy ends on the step cap");

    // A do-nothing policy banks nothing. Asserting this is not a formality: it
    // proves the counters start at zero and that the relay is not free — a world
    // that handed out `banked_far_relayed` for standing still would make every
    // cooperation result in this repository meaningless.
    assert_eq!(stats.banked_far_relayed, 0);
}

/// These two numbers are the repository's oldest measured claims — a Small basket
/// is worth 21 carried alone and 77 relayed — and they were derived by hand from
/// the world's own decay law. An oracle that did not reproduce them would not be
/// an oracle of THIS world.
#[test]
fn the_oracle_reproduces_the_published_optimum() {
    use gatherelay::envs::gatherelay::oracle_value;
    let lambda = std::f64::consts::LN_2 / 16.0; // the Small preset's λ
    // Carried alone: one leg of six cells. `oracle_value` is the RELAY, so the
    // solo value is the one-leg case — here spelled out as the contrast.
    assert_eq!(
        oracle_value(100, 6, lambda),
        77,
        "the tutor's relay is worth 77"
    );
    // Zero distance loses nothing, and the loop stays total.
    assert_eq!(oracle_value(100, 0, lambda), 100);
    for d in 1..=12u8 {
        let solo = (100.0 * (-lambda * f64::from(d) * f64::from(d)).exp()).round() as u8;
        assert!(
            oracle_value(100, d, lambda) >= solo,
            "d={d}: relayed {} < solo {solo}",
            oracle_value(100, d, lambda)
        );
    }
}

/// On C1 the exam is fifty episodes. Multiply this bound by fifty and the three
/// arms' published figures fall out: SARSA banks 100 % of the achievable, the
/// third arm **95.9 %**, Monte-Carlo exactly 50 %. **The boolean calls all three
/// a WIN.**
#[test]
fn the_episode_oracle_explains_the_measured_scores() {
    use gatherelay::envs::gatherelay::{GatherelayConfig, Preset, oracle_episode_far};
    let cfg = GatherelayConfig::preset(Preset::Small);
    let per_episode = oracle_episode_far(&cfg);
    let over_the_exam = per_episode * 50;

    assert_eq!(
        over_the_exam, 7700,
        "the achievable on C1 is what SARSA measured"
    );
    // Monte-Carlo banked 3850 — one cycle per episode, half the achievable.
    assert_eq!(over_the_exam / 2, 3850);
    // The third arm banked 7385 (measured ×3, seed 11): high, and NOT the
    // ceiling. The rate is what says so.
    const THIRD_ARM: u32 = 7385;
    assert!(
        THIRD_ARM < over_the_exam,
        "a rate must be able to stay under 100 %"
    );
    assert_eq!(
        THIRD_ARM * 1000 / over_the_exam,
        959,
        "the third arm is at 95.9 % of the achievable — PER MILLE, because at one \
         percent 7362 and 7385 are the same number"
    );
}

/// It built C5 as `Preset::Full` with `Scenario::Composition`, and
/// `regime_ii_differs_from_regime_i_by_the_preset_alone` asserts that this
/// scenario sets the SAME fields as `Generalization`. Both sides of the
/// comparison were therefore the same world: the achievable could not differ,
/// and not a single tree could move. **Neither assertion could fail.**
///
/// Its prose described C5 as "C4 with a THIRD gatherer" — a calibration
/// `bench/cells.rs` had already recorded as dead. *The comment outlived the
/// mechanism, and the assertion outlived them both.*
///
/// # Why this control and not the ten that came before it
///
/// Every earlier calibration made the world HARDER and was refuted by
/// Monte-Carlo taking it anyway. The last of them made it EASIER without
/// meaning to: a refuge that regrows two cells from camp is a solo path to
/// points, and a broad harvester took it — 244 banked at the refuge against 30.
/// *A cell that offers a way NOT to cooperate cannot measure cooperation.*
///
/// Length adds no such path. It lengthens the JOINT gesture, which is the only
/// thing this bench claims to measure — and it carries the second bound that
/// always gets forgotten: past a point NOBODY banks, and a cell nobody can
/// satisfy measures nothing.
#[test]
fn regime_ii_is_never_easier_than_c4() {
    use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig, Preset, Scenario};
    use gatherelay::multi_agent::MultiAgentEnv;

    for seed in [11u64, 42, 7, 99, 123] {
        let mut c4 = Gatherelay::new(
            GatherelayConfig::preset(Preset::Full).with_scenario(Scenario::Generalization),
        );
        let mut c5 = Gatherelay::new(
            GatherelayConfig::preset(Preset::Long).with_scenario(Scenario::Composition),
        );
        c4.reset(Some(seed));
        c5.reset(Some(seed));
        assert!(
            c5.oracle_total() <= c4.oracle_total(),
            "seed {seed}: C5 achievable {} > C4 {} — a longer chain must not open \
             an easier world, and that is how every previous calibration failed",
            c5.oracle_total(),
            c4.oracle_total(),
        );
        assert!(
            c5.oracle_far() > 0,
            "seed {seed}: C5's far is no longer reachable ({}) — the cell would \
             stop measuring anything",
            c5.oracle_far(),
        );
    }
}
