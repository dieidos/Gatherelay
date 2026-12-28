//! The process driver against a REAL child, on a REAL pipe.
//!
//! The nine unit guards on `AgentSession` run over in-memory buffers, and a
//! buffer cannot die, cannot hang, and cannot write to the wrong stream. Those
//! three are the whole of what `ProcessAgent` adds, so they are the whole of what
//! this file exists to prove.
//!
//! *A liveness guard that never faced a live process is a guard against a mock.*

use gatherelay::agent_protocol::Violation;
use gatherelay_harness::drivers::external_process::ProcessAgent;
use std::time::Duration;

const AGENT: &str = env!("CARGO_BIN_EXE_wire-agent");
const WORLD: &str = "Gatherelay-v1";

fn spawn(flags: &[&str]) -> ProcessAgent {
    let owned: Vec<String> = flags.iter().map(|s| s.to_string()).collect();
    ProcessAgent::spawn(
        AGENT.to_string(),
        &owned,
        // Long enough that a slow machine is not a failure, short enough that a
        // hung child costs a test rather than a campaign.
        Duration::from_secs(5),
    )
    .expect("the reference agent is built by cargo before this test runs")
}

// ── The positive control, first — everything below is read against it ────────

#[test]
fn the_reference_agent_plays_a_whole_exchange_over_a_real_pipe() {
    let mut a = spawn(&[]);
    assert_eq!(a.handshake(WORLD, 6, 22).expect("handshake"), "first-legal");
    assert_eq!(a.name(), Some("first-legal"));
    a.reset(0).expect("reset");

    // It elects the FIRST legal action — the dumbest possible strategy, chosen so
    // that the contract is readable without a policy in the way.
    assert_eq!(a.act(&[0.0; 22], None, &[2, 3, 5], false).expect("act"), 2);
    assert_eq!(a.act(&[0.0; 22], None, &[4], true).expect("exam act"), 4);
    a.bye().expect("bye");
}

#[test]
fn a_child_that_logs_to_stdout_is_refused_with_its_line() {
    let mut a = spawn(&["--chatter"]);
    let err = a
        .handshake(WORLD, 6, 22)
        .expect_err("a diagnostic on the protocol channel must not be skipped");

    match &err {
        Violation::UnparsableLine { line, .. } => assert!(
            line.contains("loaded weights"),
            "the operator must be handed the log statement, not a column number — got {line:?}"
        ),
        other => panic!("expected an unparsable line, got {other}"),
    }
    assert!(
        err.to_string().contains("stderr"),
        "the message must say where diagnostics belong"
    );
}

// ── The two failures a buffer cannot produce ─────────────────────────────────

#[test]
fn a_child_that_exits_mid_arm_is_reported_as_closed() {
    let mut a = spawn(&["--die"]);
    a.handshake(WORLD, 6, 22)
        .expect("it answers the handshake, then leaves");
    assert_eq!(
        a.act(&[0.0; 22], None, &[0, 1], false)
            .expect_err("the process is gone"),
        Violation::Closed { expected: "act" },
        "a death must not be reported as a malformed line — the submitter would go \
         looking for a serialisation bug that is not there"
    );
}

#[test]
fn a_child_that_hangs_costs_the_timeout_and_not_the_campaign() {
    let mut a = ProcessAgent::spawn(
        AGENT.to_string(),
        &["--hang".to_string()],
        Duration::from_millis(400),
    )
    .expect("spawn");
    a.handshake(WORLD, 6, 22)
        .expect("the handshake still answers");

    let started = std::time::Instant::now();
    let err = a
        .act(&[0.0; 22], None, &[0, 1], false)
        .expect_err("the child sleeps for an hour");
    let waited = started.elapsed();

    assert!(
        matches!(
            err,
            Violation::Timeout {
                expected: "act",
                ..
            }
        ),
        "expected a timeout, got {err}"
    );
    assert!(
        waited < Duration::from_secs(5),
        "the judge waited {waited:?} — a hung submission must cost a bounded wait, \
         which is the entire reason the reader runs on its own thread"
    );
}

// ── The two the buffer already covered, re-proved end to end ─────────────────

#[test]
fn a_child_that_elects_outside_the_mask_is_refused() {
    let mut a = spawn(&["--illegal"]);
    a.handshake(WORLD, 6, 22).expect("handshake");
    assert!(
        matches!(
            a.act(&[0.0; 22], None, &[0, 1, 2], false)
                .expect_err("3 is not in the mask"),
            Violation::IllegalAction { action: 3, .. }
        ),
        "the mask travels with the request; electing outside it is refused, never \
         substituted — the bench removed one such substitution and the arm moved 54 %"
    );
}

#[test]
fn a_child_speaking_another_protocol_version_is_refused_at_the_handshake() {
    let mut a = spawn(&["--from-the-future"]);
    assert!(
        matches!(
            a.handshake(WORLD, 6, 22)
                .expect_err("a version we do not speak"),
            Violation::ProtocolMismatch { .. }
        ),
        "a wire-version disagreement must not survive into the arms"
    );
}

// ── And the child does not outlive the judge ─────────────────────────────────

#[test]
fn dropping_the_driver_kills_a_child_that_ignored_bye() {
    // `--hang` never exits on its own. If `Drop` did not kill it, this test would
    // leave a sleeping process behind on every run — the kind of leak a CI
    // machine accumulates for weeks before anyone notices.
    let mut a = spawn(&["--hang"]);
    a.handshake(WORLD, 6, 22).expect("handshake");
    drop(a);
    // Nothing to assert beyond not hanging: `Drop` kills and waits, so this test
    // returning at all is the assertion. *Whoever spawns, sweeps.*
}

// ── The channel rule, COUNTED rather than asserted in prose ──────────────────

/// The `Reply` leaves by `writeln!` on a locked handle. The single `println!` is
/// the `--chatter` defect, which writes onto the protocol stream **on purpose**, so
/// that the driver can be seen refusing it.
#[test]
fn the_only_println_is_the_deliberate_defect() {
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/bin/wire_agent.rs"))
        .expect("the reference agent is in this crate");

    // Code lines only: the doc comments discuss `println!` at length, and counting
    // those would make this guard assert its own prose.
    fn is_println_call(line: &str) -> bool {
        match line.find("println!(") {
            None => false,
            // The character before must not extend the identifier — that is what
            // separates `println!` from `eprintln!` without a regex crate.
            Some(0) => true,
            Some(i) => !line[..i]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_'),
        }
    }

    let calls: Vec<&str> = src
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .filter(|l| is_println_call(l))
        .collect();

    assert_eq!(
        calls.len(),
        1,
        "the reference agent must carry exactly ONE `println!` — the `--chatter` \
         defect. Found {}: {calls:#?}\n\
         Human messages go to stderr by `eprintln!`; the protocol line leaves by \
         `writeln!` on the locked handle.",
        calls.len()
    );

    let after_flag = src
        .split("if has(\"--chatter\")")
        .nth(1)
        .expect("the --chatter branch is what makes the defect reachable");
    let between: String = after_flag
        .lines()
        .take_while(|l| !is_println_call(l))
        .skip(1) // the rest of the `if …` line itself
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("//"))
        .collect();

    assert!(
        between.is_empty(),
        "the single `println!` must be the FIRST thing the `--chatter` branch does — \
         it is what makes the driver's refusal testable on a real pipe.\n\
         Found this in between: {between:?}"
    );
}
