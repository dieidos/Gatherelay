//! The seat, against the reference agent on a real pipe.
//!
//! `wire_agent_is_driven.rs` proves `ProcessAgent` speaks the protocol. These
//! prove the SEAT — that a contestant reached through `Plugged` decides, is
//! scored, and **aborts rather than degrades** when it misbehaves.

use gatherelay::envs::gatherelay::observation::{encode_features, observe};
use gatherelay::envs::gatherelay::{
    EncodeCtx, Gatherelay, GatherelayConfig, LocalObservation, Preset,
};
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay::policies::{Learner, Percept};
use gatherelay_harness::drivers::submitted_seat::SubmittedSeat;

const AGENT: &str = env!("CARGO_BIN_EXE_wire-agent");

fn seat(flags: &[&str]) -> SubmittedSeat {
    let mut cmd = vec![AGENT.to_string()];
    cmd.extend(flags.iter().map(|s| s.to_string()));
    SubmittedSeat::spawn(&cmd, 6, 22).expect("the reference agent handshakes")
}

/// A REAL observation from a REAL world, not a synthetic one.
///
/// `LocalObservation` has no `Default`, and inventing one for the test would have
/// been the wrong fix: the seat's job is to carry what the world actually emits.
fn a_real_percept() -> (LocalObservation, Vec<f32>) {
    let cfg = GatherelayConfig::preset(Preset::Small);
    let ctx = EncodeCtx::from_config(&cfg);
    let mut env = Gatherelay::new(cfg);
    env.reset(Some(11));
    let obs = observe(&env, 0);
    let features = encode_features(&obs, &ctx);
    (obs, features)
}

/// The positive control. Everything below is read against it.
#[test]
fn a_submitted_seat_decides_through_the_plugged_trait() {
    let mut s = seat(&[]);
    assert_eq!(s.declared_name(), "first-legal");

    let (obs, features) = a_real_percept();
    let p = Percept {
        obs: &obs,
        features: &features,
    };

    // The reference agent elects the FIRST legal action — so the seat's answer is
    // predictable, which is what makes this an assertion rather than a smoke test.
    assert_eq!(s.decide(p, &[2, 3, 5]), 2);

    let p = Percept {
        obs: &obs,
        features: &features,
    };
    assert_eq!(s.greedy(p, &[4]), 4);
}

/// Seen red first — with the `abort` bodies replaced by "return the first legal
/// action", this test passes a figure through and fails only here. That is the
/// whole reason it exists: the failure mode being guarded is *a plausible number*,
/// and a plausible number is invisible to every other test in this repository.
#[test]
#[should_panic(expected = "violated the protocol")]
fn an_illegal_election_aborts_the_arm_rather_than_being_substituted() {
    let mut s = seat(&["--illegal"]);
    let (obs, features) = a_real_percept();
    let p = Percept {
        obs: &obs,
        features: &features,
    };
    let _ = s.decide(p, &[1]);
}

/// A contestant that dies mid-arm is an abort too, not a zero.
#[test]
#[should_panic(expected = "violated the protocol")]
fn a_child_that_dies_aborts_rather_than_scoring_zero() {
    let mut s = seat(&["--die"]);
    let (obs, features) = a_real_percept();
    let p = Percept {
        obs: &obs,
        features: &features,
    };
    let _ = s.decide(p, &[0, 1]);
}

/// A command that cannot be spawned is refused at seat construction, with the
/// name of what could not be started — not at arm 61 of a campaign.
#[test]
fn an_unspawnable_submission_is_refused_before_any_arm_runs() {
    let err = SubmittedSeat::spawn(
        &["definitely-not-a-program-on-this-machine".to_string()],
        6,
        22,
    )
    .expect_err("spawning a non-existent program must fail");
    assert!(
        err.contains("definitely-not-a-program-on-this-machine"),
        "the refusal must name what could not be started, got: {err}"
    );
}

/// An empty command is a caller error, and says so rather than panicking.
#[test]
fn an_empty_command_is_refused() {
    let err = SubmittedSeat::spawn(&[], 6, 22).expect_err("an empty command must fail");
    assert!(err.contains("--agent"), "got: {err}");
}
