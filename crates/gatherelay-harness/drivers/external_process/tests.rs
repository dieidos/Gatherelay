//! Six fabricated submissions, each seen REFUSED, plus the one that must pass.
//!
//! *A driver that refuses everything passes every negative test* — so the
//! well-behaved agent runs first, end to end, and the refusals are read against it.

use super::*;
use std::io::Cursor;

fn session(lines: &[&str]) -> AgentSession<Cursor<Vec<u8>>, Vec<u8>> {
    let mut s = String::new();
    for l in lines {
        s.push_str(l);
        s.push('\n');
    }
    AgentSession::new(Cursor::new(s.into_bytes()), Vec::new())
}

const HELLO_OK: &str = r#"{"t":"hello","protocol":1,"name":"control-agent"}"#;

// ── The positive control, first ───────────────────────────────────────────────

#[test]
fn a_well_behaved_agent_plays_a_whole_step() {
    let mut a = session(&[
        HELLO_OK,
        r#"{"t":"ack"}"#,
        r#"{"t":"act","action":2}"#,
        r#"{"t":"ack"}"#,
        r#"{"t":"ack"}"#,
    ]);
    assert_eq!(
        a.handshake("Gatherelay-v1", 6, 22).expect("handshake"),
        "control-agent"
    );
    assert_eq!(a.name(), Some("control-agent"));
    a.reset(0).expect("reset");
    assert_eq!(a.act(&[0.0; 22], None, &[0, 2, 4], false).expect("act"), 2);
    a.observe(2, 1.0, &[0.0; 22], false).expect("observe");
    a.bye().expect("bye");
}

#[test]
fn an_agent_that_logs_on_stdout_is_refused_with_the_line_in_hand() {
    let mut a = session(&[
        r#"2026-08-14T19:04:11Z INFO agent: loaded weights from ./model.pt"#,
        HELLO_OK,
    ]);
    let err = a
        .handshake("Gatherelay-v1", 6, 22)
        .expect_err("a diagnostic on the protocol channel must not be skipped");

    match &err {
        Violation::UnparsableLine { line, .. } => {
            assert!(
                line.contains("loaded weights"),
                "the violation must carry the offending line so the operator sees the log \
                 statement, not a column number — got {line:?}"
            );
        }
        other => panic!("expected an unparsable line, got {other:?}"),
    }
    assert!(
        err.to_string().contains("stderr"),
        "the message must say where diagnostics belong"
    );
}

#[test]
fn the_chatty_agent_is_refused_rather_than_resynchronised() {
    // The subtle half: the REAL reply is on the next line. A driver that skipped
    // the log line would hand back a perfectly good handshake and the arm would
    // run — one step out of phase for the rest of the episode, with nothing to
    // show for it. This asserts we do NOT recover.
    let mut a = session(&[r#"[warn] falling back to random"#, HELLO_OK]);
    assert!(
        a.handshake("Gatherelay-v1", 6, 22).is_err(),
        "resynchronising on the next line is what makes a chatty agent mysteriously wrong"
    );
}

// ── The mask, the version, the shape ─────────────────────────────────────────

#[test]
fn an_illegal_action_is_refused_and_no_action_is_returned() {
    let mut a = session(&[HELLO_OK, r#"{"t":"act","action":3}"#]);
    a.handshake("Gatherelay-v1", 6, 22).expect("handshake");
    let err = a
        .act(&[0.0; 22], None, &[0, 2, 4], false)
        .expect_err("3 is not legal");
    assert_eq!(
        err,
        Violation::IllegalAction {
            action: 3,
            legal: vec![0, 2, 4]
        }
    );
}

#[test]
fn a_protocol_mismatch_is_refused_at_the_handshake() {
    let mut a = session(&[r#"{"t":"hello","protocol":99,"name":"from-the-future"}"#]);
    assert_eq!(
        a.handshake("Gatherelay-v1", 6, 22).expect_err("v99"),
        Violation::ProtocolMismatch {
            ours: AGENT_PROTOCOL,
            theirs: 99
        }
    );
}

#[test]
fn an_ack_where_an_action_was_owed_is_refused() {
    let mut a = session(&[HELLO_OK, r#"{"t":"ack"}"#]);
    a.handshake("Gatherelay-v1", 6, 22).expect("handshake");
    assert!(matches!(
        a.act(&[0.0; 22], None, &[0, 1], false)
            .expect_err("wrong shape"),
        Violation::UnexpectedReply {
            expected: "act",
            ..
        }
    ));
}

#[test]
fn a_refusal_is_reported_as_a_refusal() {
    let mut a = session(&[r#"{"t":"refuse","reason":"I only play Gatherelay-v2"}"#]);
    assert_eq!(
        a.handshake("Gatherelay-v1", 6, 22).expect_err("refused"),
        Violation::Refused {
            reason: "I only play Gatherelay-v2".into()
        }
    );
}

// ── Death ────────────────────────────────────────────────────────────────────

#[test]
fn a_stream_that_ends_is_closed_not_unparsable() {
    // An agent that exits mid-arm must not be reported as having sent a malformed
    // line: the submitter would go looking for a serialisation bug that is not
    // there. The two failures have different fixes, so they have different names.
    let mut a = session(&[]);
    assert_eq!(
        a.handshake("Gatherelay-v1", 6, 22)
            .expect_err("nothing came back"),
        Violation::Closed { expected: "hello" }
    );
}

#[test]
fn the_judge_sends_exactly_one_line_per_request() {
    // The framing IS the newline. A request that emitted two lines, or none,
    // would desynchronise every agent written against this protocol.
    let mut a = session(&[HELLO_OK, r#"{"t":"ack"}"#]);
    a.handshake("Gatherelay-v1", 6, 22).expect("handshake");
    a.reset(4).expect("reset");
    let sent = String::from_utf8(a.writer.clone()).expect("utf8");
    assert_eq!(
        sent.lines().count(),
        2,
        "two requests must produce exactly two lines, got: {sent:?}"
    );
    assert!(sent.ends_with('\n'), "every request is newline-terminated");
    assert!(
        sent.contains(r#""t":"hello""#) && sent.contains(r#""t":"reset""#),
        "the conversation must carry both requests: {sent}"
    );
}

/// v2 — `obs` crosses to an agent that answered `protocol: 2`, never to a v1 agent.
#[test]
fn the_observation_crosses_to_a_v2_agent_only() {
    let obs = gatherelay::envs::gatherelay::observation::LocalObservation {
        position: 3,
        carrying: None,
        visible_trees: vec![(1, 0, 4)],
        visible_baskets: vec![],
        visible_teammates: vec![],
        visible_markers: vec![],
        camp_dir: (-1, 0),
        camp_dist: 3,
    };
    for (theirs, crosses) in [(1u32, false), (2, true)] {
        let replies = format!(
            "{{\"t\":\"hello\",\"protocol\":{theirs},\"name\":\"x\"}}
{{\"t\":\"act\",\"action\":0}}
"
        );
        let mut sent: Vec<u8> = Vec::new();
        let mut a = AgentSession::new(std::io::Cursor::new(replies.into_bytes()), &mut sent);
        a.handshake("Gatherelay-v1", 8, 22).expect("handshake");
        a.act(&[0.0; 22], Some(&obs), &[0, 4], true).expect("act");
        drop(a);
        let text = String::from_utf8(sent).unwrap();
        let act_line = text.lines().nth(1).unwrap();
        assert_eq!(
            act_line.contains(r#""obs":"#),
            crosses,
            "v{theirs}: {act_line}"
        );
        assert!(
            text.lines()
                .next()
                .unwrap()
                .contains(r#""actions":["up","down""#)
        );
    }
}
