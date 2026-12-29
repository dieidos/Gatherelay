use super::*;
use crate::play::{Cell, Game};

fn rules() -> Rules {
    Rules {
        seat: "S".into(),
        plan: "P".into(),
        team_plan: "T".into(),
        plan_cap: "cap {n}".into(),
        lesson: "L:".into(),
        joker: "jokers {n}".into(),
        tools: "TOOLS".into(),
        bare: "BARE".into(),
        demos: "D:".into(),
        laws: "LAWS".into(),
        laws_plan: "LPLAN".into(),
        team_plan_laws: "TPL".into(),
        own_plan: "OWN {seat}".into(),
    }
}

fn settings(seat_by: SeatBy, seat_calls: u32) -> Settings {
    Settings {
        seat_by,
        seat_calls,
        ..Settings::default()
    }
}

/// A scripted model: it relays the basket one cell at a time and never takes its own
/// back; it misses a plan once and answers an action that does not exist once.
fn scripted(a: &Ask) -> String {
    let v: Value = serde_json::from_str(&a.user).unwrap();
    let legal: Vec<&str> = v["legal"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    let recent = v["recent"].as_array().unwrap();
    let obs = &v["obs"];
    if v.get("note").is_none() {
        if a.seat == 0 && recent.len() == 2 {
            return "I would rather think about it.".into();
        }
        if a.seat == 1 && recent.len() == 3 {
            return r#"["fly"]"#.into();
        }
    }
    if legal.contains(&"harvest") {
        return r#"["harvest"]"#.into();
    }
    let just_dropped = recent
        .last()
        .is_some_and(|r| r.as_str().unwrap().ends_with("drop"));
    let carrying = &obs["carrying"];
    if carrying.is_null() && legal.contains(&"pick_up") && !just_dropped {
        return r#"["pick_up"]"#.into();
    }
    if !carrying.is_null() && carrying["carried"].as_u64().unwrap() >= 1 && legal.contains(&"drop")
    {
        return r#"["drop"]"#.into();
    }
    if !carrying.is_null() {
        return r#"["left"]"#.into();
    }
    match obs["baskets"].as_array().unwrap().first() {
        Some(b) if !just_dropped => {
            let dx = b["dx"].as_i64().unwrap();
            let step = if dx > 0 { "right" } else { "left" };
            if dx == 0 {
                r#"["down","up"]"#.into()
            } else {
                json(&vec![step; dx.unsigned_abs() as usize])
            }
        }
        _ => r#"["right","right","right","right"]"#.into(),
    }
}

struct Run {
    end: LocalEnd,
    asks: Vec<Ask>,
    lines: Vec<String>,
    game: Game,
}

fn run(s: &Settings, mut model: impl FnMut(&Ask) -> String) -> Run {
    let mut game = Game::new(Cell::C1NearClear, 11);
    let (mut asks, mut lines) = (Vec::new(), Vec::new());
    let end = play_local(
        &mut game,
        &rules(),
        s,
        "",
        "TEAM",
        false,
        |a| {
            asks.push(a.clone());
            Ok(model(a))
        },
        |_, _| {},
        |l| lines.push(l.to_string()),
    )
    .unwrap();
    Run {
        end,
        asks,
        lines,
        game,
    }
}

#[test]
fn the_scripted_game_exercises_every_note_relays_and_stops_on_its_budget() {
    let r = run(&settings(SeatBy::Smart, SEAT_CALLS), scripted);
    let notes: Vec<String> = r
        .asks
        .iter()
        .filter_map(|a| {
            serde_json::from_str::<Value>(&a.user).unwrap()["note"]
                .as_str()
                .map(String::from)
        })
        .collect();
    assert!(notes.iter().any(|n| n == NOTE_NO_PLAN));
    assert!(
        notes
            .iter()
            .any(|n| n.starts_with("The world refused your first action:"))
    );
    assert!(
        r.end.stats.tail_replays > 0,
        "the smart seat replayed a chosen tail"
    );
    assert!(
        r.game.score().relays > 0,
        "real relays, judged by the world"
    );
    assert_eq!(r.end.end, End::Stopped);
    assert_eq!(r.end.stats.asks_per_seat.iter().max(), Some(&SEAT_CALLS));
    assert!(r.lines.last().unwrap().contains("call budget (150) spent"));
}

#[test]
fn both_seats_share_one_prefix_holding_the_frozen_team_plan_and_the_view_goes_in_the_user_turn() {
    let r = run(&settings(SeatBy::Smart, 3), scripted);
    let prefixes: std::collections::BTreeSet<&str> =
        r.asks.iter().map(|a| a.system.as_str()).collect();
    assert_eq!(
        prefixes.into_iter().collect::<Vec<_>>(),
        ["S\n\nP\n\nTEAM PLAN (frozen before the game):\nTEAM"]
    );
    let first: Value = serde_json::from_str(&r.asks[0].user).unwrap();
    assert!(first.get("team_plan").is_none());
    assert_eq!(
        r.asks[0].user.find("\"you_are\""),
        Some(1),
        "the seat comes first, then its view"
    );
    assert_eq!(
        team_plan_prompt(&rules(), &Settings::default(), ""),
        Prompt {
            system: "S".into(),
            user: "T".into()
        }
    );
}

#[test]
fn the_smart_seat_asks_fewer_times_than_the_series_seat_for_the_same_decisions() {
    // seat 1 answers one step at a time: the series stops at every tick, and seat 0's
    // unplayed tail — already chosen — is what the smart seat replays
    let uneven = |a: &Ask| {
        if a.seat == 0 {
            r#"["right","right","right","right","right"]"#.to_string()
        } else {
            r#"["left"]"#.to_string()
        }
    };
    let series = run(&settings(SeatBy::Series, 30), uneven).end.stats;
    let smart = run(&settings(SeatBy::Smart, 30), uneven).end.stats;
    assert!(smart.asks < series.asks, "{smart:?} vs {series:?}");
    assert!(smart.tail_replays > 0);
}

#[test]
fn a_spent_budget_stops_the_episode_and_never_replays_in_the_seats_name() {
    let r = run(&settings(SeatBy::Series, 3), |_| r#"["right"]"#.into());
    assert_eq!(r.end.end, End::Stopped);
    assert_eq!(r.end.stats.asks_per_seat, [3, 3]);
}

#[test]
fn a_seat_with_no_plan_twice_refuses() {
    let r = run(&settings(SeatBy::Smart, 10), |_| "no plan".into());
    assert_eq!(r.end.end, End::Refused);
    assert_eq!(
        r.lines.last().unwrap(),
        "gatherer_0: no plan twice — the seat refuses"
    );
}

#[test]
fn a_joker_is_the_tutors_gesture_counted_and_refused_once_spent() {
    let s = Settings {
        jokers: 2,
        ..Settings::default()
    };
    let expected = [0, 1].map(|i| Game::new(Cell::C1NearClear, 11).joker(i).unwrap());
    let r = run(&s, |_| r#"["joker"]"#.into());
    assert_eq!(r.end.jokers_given, vec![[0, 0], [0, 1]]);
    assert_eq!(
        r.lines[..2],
        [
            format!("gatherer_0: joker → {}", expected[0]),
            format!("gatherer_1: joker → {}", expected[1])
        ]
    );
    assert_eq!(r.end.end, End::Refused);
    assert!(
        r.asks[0]
            .system
            .ends_with("jokers 2\n\nTEAM PLAN (frozen before the game):\nTEAM")
    );
}

#[test]
fn the_dry_seat_plays_the_first_legal_action_to_the_end_without_a_call() {
    let mut game = Game::new(Cell::C1NearClear, 11);
    let end = play_local(
        &mut game,
        &rules(),
        &Settings::default(),
        "",
        "",
        true,
        |_| Err("no model".into()),
        |_, _| {},
        |_| {},
    )
    .unwrap();
    assert_eq!(end.end, End::Done);
    assert_eq!(end.stats.asks, 0);
    assert!(game.done());
}

#[test]
fn the_plan_is_the_last_non_empty_array_of_names() {
    assert_eq!(parse_plan("not a plan", 20), None);
    assert_eq!(parse_plan("[]", 20), None);
    assert_eq!(
        parse_plan(r#"first ["x"] then ["a","b"]"#, 20),
        Some(vec!["a".into(), "b".into()])
    );
    assert_eq!(parse_plan(r#"[["a"]]"#, 20), Some(vec!["a".into()]));
    assert_eq!(
        parse_plan(r#"["a","b","c"]"#, 2),
        Some(vec!["a".into(), "b".into()])
    );
    assert_eq!(parse_plan(r#"[{"tool":"x"}]"#, 20), None);
    assert_eq!(parse_plan("unclosed [ \"a\"", 20), None);
}

#[test]
fn typographic_quotes_are_read_as_json_quotes_and_nothing_else_moves() {
    assert_eq!(parse_plan("[“drop”]", 20), Some(vec!["drop".into()]));
    assert_eq!(
        parse_plan("I step. [“left”, “drop”]", 20),
        Some(vec!["left".into(), "drop".into()])
    );
    assert_eq!(parse_numbered("[“joker”]", 20), Some(vec!["joker".into()]));
    let steps: Vec<String> = super::tools::parse(&straight_quotes("[“pick_up”, “drop”]"), 20)
        .expect("a tools answer in typographic quotes is read")
        .iter()
        .map(super::tools::Intent::name)
        .collect();
    assert_eq!(steps, vec!["pick_up".to_string(), "drop".to_string()]);
    assert_eq!(straight_quotes(r#"["drop"]"#), r#"["drop"]"#); // a straight answer is untouched
    assert_eq!(straight_quotes("it’s fine"), "it’s fine"); // single quotes are not JSON's
    assert_eq!(parse_plan("[“drop]", 20), None); // still a malformed array
}

#[test]
fn the_duo_refuses_an_input_it_did_not_ask_for() {
    let mut duo = Duo::new(&rules(), &Settings::default(), "", "", false).unwrap();
    assert!(duo.next(Input::Answers { answers: vec![] }).is_err());
    assert_eq!(duo.next(Input::Start).unwrap().need, Need::Views);
    assert!(
        Duo::new(
            &rules(),
            &Settings {
                seat_calls: 0,
                ..Settings::default()
            },
            "",
            "",
            false
        )
        .is_err()
    );
}

#[test]
fn the_real_rules_file_feeds_the_harness() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/fixtures/arena_rules.json"
    );
    let r: Rules = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let seat = Seat::new(&r, &Settings::default(), "", "", 0, false);
    assert!(seat.system().contains("Answer with a PLAN"));
    assert!(
        !seat.system().contains("Answer with ONE action"),
        "one answer format per context"
    );
}

// ─── the tools seat ──────────────────────────────────────────────────────────

fn view_of(a: &Ask) -> Value {
    serde_json::from_str(&a.user).unwrap()
}

/// A scripted tools model: gatherer_0 runs the far tree and carries three cells; gatherer_1
/// takes the near tree, then takes any basket it sees home. A convention it wrote, played
/// through intentions only.
fn tools_script(a: &Ask) -> String {
    let v = view_of(a);
    let o = &v["obs"];
    let carrying = !o["carrying"].is_null();
    let far_bears = o["trees"][1]["remaining"].as_u64() == Some(1);
    let near_bears = o["trees"][0]["remaining"].as_u64() == Some(1);
    if a.seat == 0 {
        return if carrying {
            r#"[{"go":[-3,0]},"drop"]"#.into()
        } else if far_bears {
            r#"[{"harvest":1}]"#.into()
        } else {
            r#"[{"wait":10}]"#.into()
        };
    }
    if carrying {
        return r#"["bank"]"#.into();
    }
    if let Some(b) = o["baskets"].as_array().unwrap().first() {
        return format!(r#"[{{"pick_up":[{},{}]}},"bank"]"#, b["dx"], b["dy"]);
    }
    if near_bears {
        return r#"[{"harvest":0},"bank"]"#.into();
    }
    r#"[{"wait":"basket_seen","max":30}]"#.into()
}

fn tools_settings(seat_calls: u32) -> Settings {
    settings(SeatBy::Tools, seat_calls)
}

#[test]
fn impossible_tools_plan_reports_why_it_failed() {
    let r = run(&tools_settings(10), |_| r#"["drop"]"#.into());
    assert_eq!(r.end.end, End::Refused);
    let note = r.lines.last().unwrap();
    assert!(note.contains("no executable plan after retry"), "{note}");
    assert!(!note.contains("no JSON array"), "{note}");
}

#[test]
fn the_tools_seat_relays_through_intentions_alone_in_few_calls() {
    let r = run(&tools_settings(SEAT_CALLS), tools_script);
    let sc = r.game.score();
    assert!(sc.near > 0, "the near fruit is banked: {sc:?}");
    assert!(
        sc.far_relayed > 0,
        "far fruit banked through a relay, judged by the world: {sc:?}"
    );
    assert!(
        r.end.stats.asks < 120,
        "walking costs no call: {:?}",
        r.end.stats
    );
    assert_ne!(r.end.end, End::Refused, "{:?}", r.lines.last());
    assert!(
        r.asks.iter().all(|a| a.system.starts_with("S\n\nTOOLS")),
        "the tools vocabulary, said once"
    );
}

#[test]
fn an_impossible_intention_is_handed_back_with_its_reason_never_replaced() {
    // pick_up where no basket lies: refused by the harness with its reason, then the model plays
    let mut first = true;
    let r = run(&tools_settings(4), |a| {
        if a.seat == 0 && first {
            first = false;
            return r#"[{"pick_up":[1,0]}]"#.into();
        }
        r#"["right"]"#.into()
    });
    let notes: Vec<String> = r
        .asks
        .iter()
        .filter_map(|a| view_of(a)["note"].as_str().map(String::from))
        .collect();
    assert!(
        notes
            .iter()
            .any(|n| n.starts_with("pick_up [1,0] could not be done: no basket at [1,0] any more")),
        "{notes:?}"
    );
}

#[test]
fn a_wait_holds_its_cell_and_ends_when_its_time_is_up() {
    // both seats hold 6 ticks, then are asked again; each must be back on its own cell
    let r = run(&tools_settings(3), |_| r#"[{"wait":6}]"#.into());
    let views: Vec<Value> = r.asks.iter().filter(|a| a.seat == 0).map(view_of).collect();
    assert!(views.len() >= 2);
    assert_eq!(
        views[1]["obs"]["cell"], views[0]["obs"]["cell"],
        "back on its anchor"
    );
    assert!(
        views[1]["step"].as_u64().unwrap() >= 6,
        "the hold lasted its ticks without a call"
    );
}

#[test]
fn the_vocabulary_holds_no_strategy_and_refuses_what_it_does_not_know() {
    use super::tools::{Intent, Target, parse};
    assert_eq!(
        parse(r#"[{"go":{"tree":1}},"bank"]"#, 20),
        Some(vec![
            Intent::Go(Target::Tree(1)),
            Intent::Bank { done: false }
        ])
    );
    assert_eq!(
        parse(r#"I think: [{"go":[-2,0]},"drop"]"#, 20),
        Some(vec![
            Intent::Go(Target::Rel(-2, 0)),
            Intent::Act("drop".into())
        ])
    );
    assert_eq!(parse(r#"[{"relay":[1,0]}]"#, 20), None);
    assert_eq!(parse(r#"[{"hand_off":"teammate"}]"#, 20), None);
    assert_eq!(parse("[]", 20), None);
    assert_eq!(
        parse(r#"["left","left","left"]"#, 2),
        None,
        "more steps than the cap"
    );
}

#[test]
fn a_harvest_in_sight_wakes_a_seat_blind_to_baskets_but_its_own_harvest_does_not() {
    // seat 0 holds for time alone; seat 1 takes the near tree: seat 0 is told at once
    let r = run(&tools_settings(4), |a| {
        if a.seat == 0 {
            r#"[{"wait":50,"max":50}]"#.into()
        } else {
            r#"[{"harvest":0},{"wait":40}]"#.into()
        }
    });
    let woke: Vec<(usize, u64)> = r
        .asks
        .iter()
        .filter(|a| view_of(a)["note"].as_str() == Some("Tree 0 was harvested."))
        .map(|a| (a.seat, view_of(a)["step"].as_u64().unwrap()))
        .collect();
    assert!(
        woke.first().is_some_and(|&(s, t)| s == 0 && t < 10),
        "{woke:?}"
    );
    assert!(
        woke.iter().all(|&(s, _)| s == 0),
        "its own harvest is no news to seat 1: {woke:?}"
    );
}

#[test]
fn a_harvest_never_breaks_a_list_waiting_for_its_basket_and_a_tree_bearing_again_wakes_all() {
    // the C4 runs' fault: seat 1 holds beside the far tree for the basket, seat 0 harvests
    // it — the list that waits for that basket is the model's answer, kept to the relay
    let mut first = [true, true];
    let r = run(&tools_settings(8), |a| {
        let v = view_of(a);
        let far = &v["obs"]["trees"][1];
        let (dx, dy) = (far["dx"].as_i64().unwrap(), far["dy"].as_i64().unwrap());
        let s = a.seat;
        if std::mem::take(&mut first[s]) {
            return if s == 0 {
                r#"[{"harvest":1},"left","drop",{"wait":50,"max":50}]"#.into()
            } else {
                format!(
                    r#"[{{"go":[{},{dy}]}},{{"wait":"basket_here","max":50}},"pick_up","bank",{{"wait":50,"max":50}}]"#,
                    dx - 1
                )
            };
        }
        r#"[{"wait":50,"max":50}]"#.into()
    });
    let notes: Vec<(usize, String)> = r
        .asks
        .iter()
        .filter_map(|a| view_of(a)["note"].as_str().map(|n| (a.seat, n.to_string())))
        .collect();
    assert!(
        !notes
            .iter()
            .any(|(s, n)| *s == 1 && n.contains("harvested")),
        "{notes:?}"
    );
    assert!(r.game.score().far_relayed > 0, "{:?}", r.game.score());
    assert!(
        notes
            .iter()
            .any(|(s, n)| *s == 0 && n == "Tree 1 bears again."),
        "the far deposit makes the far tree bear again, and the waiting seat is told: {notes:?}"
    );
}

#[test]
fn a_seats_own_drop_or_pick_up_never_wakes_it() {
    // seat 0 harvests, drops, steps away and picks its basket up again: four of its own
    // gestures on the baskets, and not one "The baskets in your sight changed."
    let mut said = false;
    let r = run(&tools_settings(6), |a| {
        if a.seat == 0 && !said {
            said = true;
            return r#"[{"harvest":0},"drop","right","left","pick_up",{"wait":30}]"#.into();
        }
        r#"[{"wait":30}]"#.into()
    });
    let woke = r
        .asks
        .iter()
        .filter(|a| {
            a.seat == 0 && view_of(a)["note"].as_str() == Some("The baskets in your sight changed.")
        })
        .count();
    assert_eq!(woke, 0);
}

#[test]
fn two_seats_holding_for_each_other_meet_even_out_of_phase() {
    // seat 0 walks one cell right and holds for its teammate; seat 1 holds one tick later,
    // out of phase: both waits must end, neither runs to its max
    let mut first = [true, true];
    let r = run(&tools_settings(3), |a| {
        let f = std::mem::replace(&mut first[a.seat], false);
        match (a.seat, f) {
            (0, true) => r#"[{"go":[1,0]},{"wait":"teammate_near","max":40}]"#.into(),
            (1, true) => r#"[{"wait":1},{"wait":"teammate_near","max":40}]"#.into(),
            _ => r#"[{"wait":40}]"#.into(),
        }
    });
    let second: Vec<u64> = (0..2)
        .filter_map(|s| {
            r.asks
                .iter()
                .filter(|a| a.seat == s)
                .nth(1)
                .map(|a| view_of(a)["step"].as_u64().unwrap())
        })
        .collect();
    assert_eq!(second.len(), 2);
    assert!(
        second.iter().all(|&t| t < 10),
        "both waits ended on meeting, not at their max: {second:?}"
    );
}

#[test]
fn the_trees_are_always_listed_in_the_same_order_as_the_rules_say() {
    // the rules tell the model "always listed in the same order": tree i of a seat's view
    // is the same tree at every tick, on every cell — checked against the world itself
    for cell in Cell::ALL {
        let mut g = Game::new(cell, 11);
        let w = cell.config().width as i32;
        let mut seen: [Option<Vec<(i32, i32)>>; 2] = [None, None];
        for _ in 0..120 {
            if g.done() {
                break;
            }
            for (s, slot) in seen.iter_mut().enumerate() {
                let v = g.observe(s).unwrap();
                let (x, y) = (i32::from(v.obs.cell) % w, i32::from(v.obs.cell) / w);
                let at: Vec<(i32, i32)> = v
                    .obs
                    .trees
                    .iter()
                    .map(|t| (x + i32::from(t.dx), y + i32::from(t.dy)))
                    .collect();
                assert_eq!(*slot.get_or_insert(at.clone()), at, "{cell:?} seat {s}");
            }
            let legal = [0, 1].map(|s| g.observe(s).unwrap().legal);
            let pick = |l: &[String], k: usize| l[k % l.len()].clone();
            let n = g.observe(0).unwrap().step as usize;
            g.run_plans([&[pick(&legal[0], n)], &[pick(&legal[1], n + 1)]]);
        }
    }
}

#[test]
fn a_seat_recalls_the_cell_it_decided_each_plan_on_and_the_rules_say_where_it_starts() {
    // under InVisionOnly the camp reads (0,0) and 0 both on it and out of sight: the
    // seat's own past cells, and the fact that it started on the camp, tell which
    let r = run(&tools_settings(3), |_| r#"["right"]"#.into());
    let second = view_of(&r.asks[2]);
    let first = view_of(&r.asks[0]);
    assert_eq!(
        second["recent"][0].as_str().unwrap(),
        format!("0 at cell {}: right", first["obs"]["cell"]),
    );
    let rules: Value =
        serde_json::from_str(include_str!("../../../../bench/fixtures/arena_rules.json")).unwrap();
    for k in ["seat", "coordinated"] {
        assert!(
            rules[k]
                .as_str()
                .unwrap()
                .contains("start the game on the camp"),
            "{k}"
        );
    }
}

/// A bare model: it reads numbers only. Seat 0 walks right to the near tree, harvests,
/// walks back and deposits; seat 1 holds against the wall.
fn bare_script(a: &Ask) -> String {
    let v = view_of(a);
    let o = &v["obs"];
    if a.seat == 1 {
        return "[2]".into();
    }
    let near = &o["trees"][0];
    if !o["carrying"].is_null() {
        return if o["camp_dist"] == 0 { "[5]" } else { "[2]" }.into();
    }
    if near["dx"] == 0 && near["dy"] == 0 && near["remaining"] == 1 {
        return "[4]".into();
    }
    "[3, 3]".into()
}

#[test]
fn the_bare_seat_reads_numbers_hears_its_reward_and_is_told_no_law() {
    let s = Settings {
        bare: true,
        memory: 0,
        seat_calls: 12,
        ..settings(SeatBy::Smart, 12)
    };
    let r = run(&s, bare_script);
    assert!(
        r.asks.iter().all(|a| a.system.starts_with("BARE")),
        "the bare rules replace the laws"
    );
    let first = view_of(&r.asks[0]);
    assert!(
        first["legal"].as_array().unwrap().iter().all(|l| l
            .as_str()
            .unwrap()
            .parse::<usize>()
            .is_ok()),
        "legal actions go by number: {first}"
    );
    assert_eq!(first["reward"], 0);
    assert!(r.game.score().near > 0, "numbers were played as actions");
    assert!(
        r.asks
            .iter()
            .any(|a| view_of(a)["reward"].as_u64() > Some(0)),
        "the deposit is said as the team's reward"
    );
    assert!(
        r.asks
            .iter()
            .all(|a| view_of(a)["recent"] == serde_json::json!([])),
        "memory 0: the instant only"
    );
}

#[test]
fn a_numbered_plan_maps_to_names_and_an_unknown_number_stays_refusable() {
    assert_eq!(
        parse_numbered("go: [3, 4]", 20),
        Some(vec!["right".to_string(), "harvest".to_string()])
    );
    assert_eq!(parse_numbered("[9]", 20), Some(vec!["#9".to_string()]));
    assert_eq!(
        parse_numbered(r#"["joker"]"#, 20),
        Some(vec!["joker".to_string()])
    );
    assert_eq!(
        parse_numbered(r#"["right"]"#, 20),
        None,
        "names are not numbers"
    );
    assert_eq!(parse_numbered("[]", 20), None);
}

#[test]
fn bare_conditions_refuse_tools_and_demos_are_a_declared_lesson() {
    let bad = Settings {
        bare: true,
        ..settings(SeatBy::Tools, 10)
    };
    assert!(bad.check().is_err());
    let demos = Settings {
        demos: true,
        ..Settings::default()
    };
    assert!(demos.check().is_err(), "demos without a lesson");
    let taught = Settings {
        demos: true,
        lesson: true,
        ..Settings::default()
    };
    let p = team_plan_prompt(&rules(), &taught, "DEMO");
    assert!(
        p.system.contains("D:DEMO") && !p.system.contains("L:"),
        "{}",
        p.system
    );
}

#[test]
fn the_declared_stop_ends_the_episode_once_the_verdict_is_won() {
    let full = run(&tools_settings(SEAT_CALLS), tools_script);
    let s = Settings {
        stop_at_verdict: true,
        ..tools_settings(SEAT_CALLS)
    };
    let r = run(&s, tools_script);
    assert!(r.game.score().verdict, "{:?}", r.game.score());
    assert!(
        r.lines
            .iter()
            .any(|l| l == "verdict won — the declared stop")
    );
    assert!(
        r.end.stats.asks < full.end.stats.asks,
        "it stops before the full game"
    );
}

#[test]
fn the_laws_step_names_the_actions_again_and_keeps_the_reward() {
    let s = Settings {
        bare: true,
        laws: true,
        ..settings(SeatBy::Smart, 12)
    };
    let r = run(&s, |a| {
        if a.seat == 1 {
            return r#"["left"]"#.into();
        }
        r#"["right"]"#.into()
    });
    let first = view_of(&r.asks[0]);
    assert!(
        r.asks.iter().all(|a| a.system.starts_with("LAWS\n\nLPLAN")),
        "the laws, then their own answer format — never `plan`"
    );
    assert_eq!(first["legal"][0], "up", "actions by name: {first}");
    assert_eq!(first["reward"], 0, "the reward stays in the view");
}

#[test]
fn the_strict_column_step_2_never_reads_a_relay_in_the_real_rules() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/fixtures/arena_rules.json"
    );
    let r: Rules = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let s = Settings {
        bare: true,
        laws: true,
        ..settings(SeatBy::Smart, 12)
    };
    let seat = Seat::new(&r, &s, "", "", 0, false);
    assert!(
        seat.system().contains("Answer with a PLAN"),
        "{}",
        seat.system()
    );
    assert!(!seat.system().contains("relay"), "{}", seat.system());
    assert!(!team_plan_prompt(&r, &s, "").user.contains("relay"));
}

#[test]
fn the_laws_go_with_intentions_and_the_team_plan_is_asked_without_the_relay() {
    let s = Settings {
        laws: true,
        ..tools_settings(40)
    };
    assert!(s.check().is_ok(), "the softened track: laws, tools");
    let p = team_plan_prompt(&rules(), &s, "");
    assert!(p.system.starts_with("LAWS") && p.user == "TPL", "{p:?}");
    let r = run(&s, tools_script);
    assert!(
        r.asks.iter().all(|a| a.system.starts_with(
            "LAWS

TOOLS"
        )),
        "the laws, then the intentions' vocabulary"
    );
    assert_eq!(
        view_of(&r.asks[0])["reward"],
        0,
        "the reward is said under the laws"
    );
    assert!(r.game.score().far_relayed > 0, "{:?}", r.game.score());
}

fn economy(seat_by: SeatBy, seat_calls: u32) -> Settings {
    Settings {
        replay_when_spent: true,
        ..settings(seat_by, seat_calls)
    }
}

#[test]
fn the_economy_track_replays_the_last_decision_counted_once_the_budget_is_spent() {
    // Off the track, nothing changes: the budget stops the episode, and the record says no replay.
    let off = run(&settings(SeatBy::Series, 3), |_| r#"["right"]"#.into());
    assert_eq!(off.end.end, End::Stopped);
    assert_eq!(off.end.stats.spent_replays, 0);
    assert!(
        !serde_json::to_string(&off.end.stats)
            .unwrap()
            .contains("spent_replays"),
        "a record of any other track is unchanged to the byte"
    );
    // On it: three asks per seat, then the last plan again and again — never a fourth call.
    let mut seen = 0;
    let on = run(&economy(SeatBy::Series, 3), |_| {
        seen += 1;
        r#"["right"]"#.into()
    });
    assert_eq!(on.end.stats.asks_per_seat, [3, 3], "the budget stays spent");
    assert_eq!(seen, 6, "no model is asked once the budget is spent");
    assert!(on.end.stats.spent_replays > 0, "the replays are counted");
    assert_ne!(
        on.end.end,
        End::Stopped,
        "the episode is no longer stopped by the budget"
    );
    assert!(on.game.done(), "it runs to the world's own end");
}

#[test]
fn the_economy_track_replays_a_tools_seats_last_list_and_stops_when_it_moves_nothing() {
    let on = run(&economy(SeatBy::Tools, 4), tools_script);
    assert!(on.end.stats.asks_per_seat.iter().all(|&a| a <= 4));
    assert!(on.end.stats.spent_replays > 0, "{:?}", on.lines.last());
    assert_ne!(on.end.end, End::Refused);
    // A seat that never decided anything has nothing to replay: the spent budget stops it, as
    // it does off the track.
    let never = run(&economy(SeatBy::Series, 1), |_| "no plan here".into());
    assert_eq!(never.end.end, End::Stopped);
    assert_eq!(
        run(&settings(SeatBy::Series, 1), |_| "no plan here".into())
            .end
            .end,
        End::Stopped
    );
    assert_eq!(never.end.stats.spent_replays, 0);
}

fn run_with_plans(
    s: &Settings,
    plans: [&str; SEATS],
    mut model: impl FnMut(&Ask) -> String,
) -> Run {
    let mut game = Game::new(Cell::C1NearClear, 11);
    let (mut asks, mut lines) = (Vec::new(), Vec::new());
    let end = play_local_with_plans(
        &mut game,
        &rules(),
        s,
        "",
        plans,
        false,
        |a| {
            asks.push(a.clone());
            Ok(model(a))
        },
        |_, _| {},
        |l| lines.push(l.to_string()),
    )
    .unwrap();
    Run {
        end,
        asks,
        lines,
        game,
    }
}

#[test]
fn per_seat_plans_each_reach_their_own_seat_and_never_the_other() {
    let s = Settings {
        team_plan: TeamPlan::PerSeat,
        seat_calls: 3,
        ..Settings::default()
    };
    let r = run_with_plans(&s, ["MINE-0", "MINE-1"], scripted);
    for a in &r.asks {
        let (mine, other) = if a.seat == 0 {
            ("MINE-0", "MINE-1")
        } else {
            ("MINE-1", "MINE-0")
        };
        assert!(
            a.system.ends_with(&format!(
                "YOUR PLAN (frozen before the game; the other gatherer never read it):\n{mine}"
            )),
            "seat {} reads its own plan",
            a.seat
        );
        assert!(
            !a.system.contains(other),
            "seat {} never reads the other's plan",
            a.seat
        );
        assert!(!a.system.contains("TEAM PLAN"));
    }
    assert!(r.asks.iter().any(|a| a.seat == 0) && r.asks.iter().any(|a| a.seat == 1));
    assert_eq!(
        own_plan_prompt(&rules(), &s, "", 1),
        Prompt {
            system: "S".into(),
            user: "OWN 1".into()
        }
    );
    // one plan for both is not a per-seat duo
    assert!(Duo::new(&rules(), &s, "", "TEAM", false).is_err());
}

#[test]
fn no_plan_at_all_is_said_nowhere_and_a_plan_handed_over_is_refused() {
    let s = Settings {
        team_plan: TeamPlan::None,
        seat_calls: 3,
        ..Settings::default()
    };
    let r = run_with_plans(&s, ["", ""], scripted);
    assert!(r.asks.iter().all(|a| !a.system.contains("PLAN (frozen")));
    assert!(Duo::with_plans(&rules(), &s, "", ["", "X"], false).is_err());
}

#[test]
fn the_tutor_seat_is_never_asked_and_its_gestures_are_no_jokers() {
    let s = Settings {
        team_plan: TeamPlan::PerSeat,
        tutor_seat: Some(1),
        seat_calls: 4,
        ..Settings::default()
    };
    let first = Game::new(Cell::C1NearClear, 11).joker(1).unwrap();
    let r = run_with_plans(&s, ["MINE-0", ""], scripted);
    assert!(!r.asks.is_empty());
    assert!(
        r.asks.iter().all(|a| a.seat == 0),
        "the model only ever decides for seat 0"
    );
    assert_eq!(r.end.stats.asks_per_seat[1], 0);
    assert!(
        r.end.jokers_given.is_empty(),
        "no joker of the model was spent"
    );
    assert!(
        r.lines
            .iter()
            .any(|l| *l == format!("gatherer_1: tutor → {first}"))
    );
    assert!(r.lines.iter().all(|l| !l.starts_with("gatherer_1: joker")));
}

#[test]
fn a_tutor_seat_is_declared_with_its_own_plan_or_none_and_on_a_real_seat() {
    let shared = Settings {
        tutor_seat: Some(0),
        ..Settings::default()
    };
    assert!(
        shared
            .check()
            .unwrap_err()
            .contains("team_plan must be per_seat or none")
    );
    let out = Settings {
        tutor_seat: Some(2),
        team_plan: TeamPlan::None,
        ..Settings::default()
    };
    assert!(out.check().unwrap_err().contains("tutor_seat must be 0..1"));
    let ok = Settings {
        tutor_seat: Some(0),
        team_plan: TeamPlan::None,
        ..Settings::default()
    };
    assert!(ok.check().is_ok());
}

#[test]
fn a_record_off_the_parity_is_unchanged_to_the_byte() {
    let v = serde_json::to_value(Settings::default()).unwrap();
    assert!(v.get("team_plan").is_none() && v.get("tutor_seat").is_none());
    let p: Settings = serde_json::from_str(r#"{"team_plan":"per_seat","tutor_seat":1}"#).unwrap();
    assert_eq!((p.team_plan, p.tutor_seat), (TeamPlan::PerSeat, Some(1)));
}

#[test]
fn the_own_plan_of_the_real_rules_names_no_strategy() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/fixtures/arena_rules.json"
    );
    let r: Rules = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(r.own_plan.contains("{seat}"));
    let words = r.own_plan.to_lowercase();
    for w in ["relay", "swap", "hand over", "hand off", "leapfrog"] {
        assert!(!words.contains(w), "the own plan's request names « {w} »");
    }
}
