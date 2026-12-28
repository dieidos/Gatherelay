//! Every refusal is paired with the case it must NOT refuse.

use super::*;

fn act_request(legal: &[usize]) -> Request {
    Request::Act {
        features: vec![0.0; 4],
        legal: legal.to_vec(),
        exam: false,
        obs: None,
    }
}

// ── The chatter case: the whole reason this protocol names its channel ────────

#[test]
fn a_log_line_on_stdout_is_not_a_reply() {
    // Verbatim shapes a logger emits. None may parse as a `Reply`; each must be
    // refusable with the offending text in hand, so an operator sees the log
    // statement rather than a column number.
    for line in [
        r#"2026-08-14T19:04:11Z INFO agent: loaded weights"#,
        r#"[warn] falling back to random"#,
        r#"{"level":"info","msg":"ready"}"#,
        r#""#,
    ] {
        let parsed = serde_json::from_str::<Reply>(line);
        assert!(
            parsed.is_err(),
            "a diagnostic line parsed as a protocol reply: {line:?} — the channel rule is \
             unenforceable if chatter is silently valid"
        );
        let v = Violation::UnparsableLine {
            line: line.to_string(),
            detail: parsed.unwrap_err().to_string(),
        };
        // The message renders the line with `{:?}` ON PURPOSE — a trailing `\r`, a
        // tab or a stray space is the whole cause in some of these cases, and a
        // raw echo would hide exactly the character that matters. So the
        // expectation is the ESCAPED form, which is what an operator actually sees.
        assert!(
            v.to_string().contains(&format!("{line:?}")),
            "the violation must carry the offending line, not only a parser message"
        );
        assert!(
            v.to_string().contains("stderr"),
            "the message must say where diagnostics belong, or it teaches nothing"
        );
    }
}

#[test]
fn a_real_reply_still_parses() {
    // The positive control for the clause above. Without it, a `Reply` that
    // parsed nothing at all would pass every case in that test.
    let r: Reply = serde_json::from_str(r#"{"t":"act","action":3}"#).expect("a well-formed reply");
    assert_eq!(r, Reply::Act { action: 3 });
}

// ── The mask ─────────────────────────────────────────────────────────────────

#[test]
fn an_action_outside_the_mask_is_refused() {
    let req = act_request(&[0, 2, 5]);
    let err = Reply::Act { action: 4 }
        .check(&req)
        .expect_err("4 is not in [0, 2, 5]");
    assert_eq!(
        err,
        Violation::IllegalAction {
            action: 4,
            legal: vec![0, 2, 5]
        }
    );
    assert!(
        err.to_string().contains("not inferred"),
        "the message must say the mask was SENT — otherwise a submitter reads it as our bug"
    );
}

#[test]
fn an_action_inside_the_mask_is_accepted() {
    for a in [0, 2, 5] {
        assert!(
            Reply::Act { action: a }
                .check(&act_request(&[0, 2, 5]))
                .is_ok()
        );
    }
}

// ── The handshake ────────────────────────────────────────────────────────────

fn hello() -> Request {
    Request::Hello {
        protocol: AGENT_PROTOCOL,
        world: "Gatherelay-v1".into(),
        n_actions: 6,
        obs_len: 22,
        actions: Vec::new(),
    }
}

#[test]
fn a_version_mismatch_is_refused_at_the_handshake() {
    let err = Reply::Hello {
        protocol: AGENT_PROTOCOL + 1,
        name: "from-the-future".into(),
    }
    .check(&hello())
    .expect_err("a different wire version must not survive into the arms");
    assert_eq!(
        err,
        Violation::ProtocolMismatch {
            ours: AGENT_PROTOCOL,
            theirs: AGENT_PROTOCOL + 1
        }
    );
}

#[test]
fn a_matching_version_is_accepted() {
    assert!(
        Reply::Hello {
            protocol: AGENT_PROTOCOL,
            name: "control".into()
        }
        .check(&hello())
        .is_ok()
    );
}

// ── Order, and the reply that answers the wrong question ─────────────────────

#[test]
fn an_ack_where_an_action_was_asked_for_is_refused() {
    let err = Reply::Ack
        .check(&act_request(&[0, 1]))
        .expect_err("a lost or reordered line must not read as a decision");
    assert!(matches!(
        err,
        Violation::UnexpectedReply {
            expected: "act",
            ..
        }
    ));
}

#[test]
fn an_ack_is_accepted_where_an_ack_is_owed() {
    for req in [
        Request::Reset { episode: 0 },
        Request::Observe {
            action: 1,
            reward: 0.5,
            next_features: vec![0.0; 4],
            done: false,
        },
        Request::Bye,
    ] {
        assert!(Reply::Ack.check(&req).is_ok(), "{req:?} is owed an ack");
    }
}

#[test]
fn the_expected_kind_is_derived_from_the_request() {
    assert_eq!(hello().expects(), "hello");
    assert_eq!(act_request(&[0]).expects(), "act");
    assert_eq!(Request::Bye.expects(), "ack");
    assert_eq!(Request::Reset { episode: 7 }.expects(), "ack");
}

// ── Refusal is an ANSWER, not a crash ────────────────────────────────────────

#[test]
fn a_refusal_is_reported_as_a_refusal_whatever_was_asked() {
    for req in [hello(), act_request(&[0, 1]), Request::Bye] {
        let err = Reply::Refuse {
            reason: "I only play Gatherelay-v2".into(),
        }
        .check(&req)
        .expect_err("a refusal is never a usable reply");
        assert_eq!(
            err,
            Violation::Refused {
                reason: "I only play Gatherelay-v2".into()
            },
            "a refusal must not be reported as a shape error — the submitter would \
             read it as our parser failing on their correct answer"
        );
    }
}

// ── The wire itself ──────────────────────────────────────────────────────────

#[test]
fn every_message_survives_a_round_trip_on_one_line() {
    let messages = vec![
        hello(),
        Request::Reset { episode: 3 },
        act_request(&[0, 1, 2]),
        Request::Observe {
            action: 2,
            reward: -1.0,
            next_features: vec![1.0, 0.5],
            done: true,
        },
        Request::Bye,
    ];
    for m in messages {
        let line = serde_json::to_string(&m).expect("serialisable");
        assert!(
            !line.contains('\n'),
            "a message must fit on ONE line — the framing IS the newline: {line}"
        );
        assert_eq!(m, serde_json::from_str::<Request>(&line).unwrap());
    }

    for r in [
        Reply::Hello {
            protocol: AGENT_PROTOCOL,
            name: "x".into(),
        },
        Reply::Act { action: 0 },
        Reply::Ack,
        Reply::Refuse {
            reason: "no".into(),
        },
    ] {
        let line = serde_json::to_string(&r).expect("serialisable");
        assert!(!line.contains('\n'), "one line: {line}");
        assert_eq!(r, serde_json::from_str::<Reply>(&line).unwrap());
    }
}

#[test]
fn the_tag_is_stable_because_an_agent_is_written_against_it() {
    assert_eq!(
        serde_json::to_string(&Request::Bye).unwrap(),
        r#"{"t":"bye"}"#
    );
    assert_eq!(
        serde_json::to_string(&Reply::Ack).unwrap(),
        r#"{"t":"ack"}"#
    );
    assert_eq!(
        serde_json::to_string(&Reply::Act { action: 2 }).unwrap(),
        r#"{"t":"act","action":2}"#
    );
}

// ── v2: the structured observation, to whoever asked for it ──────────────────

#[test]
fn a_v1_agent_keeps_its_seat_and_v0_does_not() {
    let v1 = Reply::Hello {
        protocol: 1,
        name: "old".into(),
    };
    assert!(
        v1.check(&hello()).is_ok(),
        "an agent written against v1 still plays"
    );
    let v0 = Reply::Hello {
        protocol: 0,
        name: "older".into(),
    };
    assert_eq!(
        v0.check(&hello()).unwrap_err(),
        Violation::ProtocolMismatch {
            ours: AGENT_PROTOCOL,
            theirs: 0
        }
    );
}

#[test]
fn a_v1_line_is_exactly_what_v1_sent() {
    // No `obs`, no `actions`: a v1 agent reading strictly sees nothing new.
    let act = serde_json::to_string(&act_request(&[0, 1])).unwrap();
    assert!(!act.contains("obs"), "{act}");
    let mut h = hello();
    if let Request::Hello { protocol, .. } = &mut h {
        *protocol = 1;
    }
    assert!(!serde_json::to_string(&h).unwrap().contains(r#""actions":"#));
    // And a v1 line still parses as a v2 request.
    let line = r#"{"t":"act","features":[0.0],"legal":[1],"exam":true}"#;
    assert!(matches!(
        serde_json::from_str::<Request>(line).unwrap(),
        Request::Act { obs: None, .. }
    ));
}

#[test]
fn the_wire_observation_is_a_public_schema_that_round_trips() {
    let obs = WireObs {
        cell: 7,
        carrying: Some(WireBasket {
            fruit: 9,
            carried: 3,
        }),
        trees: vec![WireTree {
            dx: 2,
            dy: 0,
            remaining: 4,
        }],
        baskets: vec![Rel { dx: -1, dy: 0 }],
        teammates: vec![Rel { dx: 1, dy: 1 }],
        markers: vec![],
        camp: Rel { dx: -1, dy: 0 },
        camp_dist: 5,
    };
    let req = Request::Act {
        features: vec![0.0],
        legal: vec![0, 4],
        exam: true,
        obs: Some(obs.clone()),
    };
    let line = serde_json::to_string(&req).unwrap();
    assert!(
        line.contains(r#""carrying":{"fruit":9,"carried":3}"#),
        "{line}"
    );
    assert!(line.contains(r#""camp":{"dx":-1,"dy":0}"#), "{line}");
    assert_eq!(serde_json::from_str::<Request>(&line).unwrap(), req);
    assert_eq!(ACTION_NAMES.len(), crate::envs::gatherelay::N_ACTIONS);
    assert_eq!(ACTION_NAMES[6], "pick_up");
}
