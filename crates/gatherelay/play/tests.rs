//! The guards of `play`. Each one was written against a defect it names.

use std::collections::HashMap;

use super::*;
use crate::envs::gatherelay::Gatherelay;
use crate::multi_agent::MultiAgentEnv;

/// A fixed, legal-by-construction walk: at each tick each seat plays the first
/// legal action whose index is `(t + seat) % n_legal`. It exercises moves,
/// harvests and drops without any strategy.
fn walk(game: &Game, t: usize) -> [String; SEATS] {
    let both = game.observe_both();
    [0, 1].map(|s| {
        let legal = &both[s].legal;
        legal[(t + s) % legal.len()].clone()
    })
}

#[test]
fn a_game_is_the_world_frame_for_frame_on_every_cell() {
    for cell in Cell::ALL {
        let mut game = Game::new(cell, 11);
        let mut env = Gatherelay::new(cell.config());
        env.reset(Some(11));
        assert_eq!(game.frame(), &record::frame(&env), "{cell:?}: first frame");
        for t in 0..120 {
            if game.done() {
                break;
            }
            let joint = walk(&game, t);
            let idx = joint
                .clone()
                .map(|n| ACTION_NAMES.iter().position(|a| *a == n).unwrap());
            game.step([joint[0].as_str(), joint[1].as_str()]).unwrap();
            let actions: HashMap<usize, usize> = [(0, idx[0]), (1, idx[1])].into_iter().collect();
            env.step(&actions);
            assert_eq!(game.frame(), &record::frame(&env), "{cell:?}: tick {t}");
        }
    }
}

#[test]
fn one_shifted_action_makes_the_golden_diverge() {
    let cell = Cell::C1NearClear;
    let mut game = Game::new(cell, 11);
    let mut env = Gatherelay::new(cell.config());
    env.reset(Some(11));
    let mut diverged = false;
    for t in 0..40 {
        let joint = walk(&game, t);
        game.step([joint[0].as_str(), joint[1].as_str()]).unwrap();
        let mut idx = joint.map(|n| ACTION_NAMES.iter().position(|a| *a == n).unwrap());
        if t == 3 {
            idx[0] = if idx[0] == 0 { 1 } else { 0 }; // up ↔ down: the shift
        }
        env.step(&[(0, idx[0]), (1, idx[1])].into_iter().collect());
        diverged |= game.frame() != &record::frame(&env);
    }
    assert!(diverged, "a shifted action must be visible in the frames");
}

#[test]
fn an_illegal_action_is_refused_and_the_world_does_not_move() {
    let mut game = Game::new(Cell::C1NearClear, 11);
    let before = game.frame().clone();
    // At the camp, hands free, nothing to pick up: `pick_up` is not legal.
    let legal = game.observe(0).unwrap().legal;
    assert!(
        !legal.contains(&"pick_up".to_string()),
        "precondition: {legal:?}"
    );
    let refused = game.step(["pick_up", "up"]).unwrap_err();
    assert!(
        matches!(refused, Refusal::Illegal { seat: 0, .. }),
        "{refused:?}"
    );
    assert_eq!(
        game.frame(),
        &before,
        "a refusal must leave the world where it was"
    );
    assert!(matches!(
        game.step(["dance", "up"]).unwrap_err(),
        Refusal::UnknownAction { .. }
    ));
}

#[test]
fn a_seat_sees_its_own_view_only() {
    let mut game = Game::new(Cell::C2FarClear, 11);
    for t in 0..6 {
        let _ = game.step(["right", if t % 2 == 0 { "up" } else { "down" }]);
    }
    let [a, b] = game.observe_both();
    assert_eq!((a.seat, b.seat), (0, 1));
    assert_ne!(
        a.obs.cell, b.obs.cell,
        "the two seats stand on different cells"
    );
    let json = serde_json::to_value(&a).unwrap();
    for global in ["ground_baskets", "trees", "banked", "agents"] {
        assert!(
            json.get(global).is_none(),
            "`{global}` belongs to the viewer's frame, not to a seat"
        );
    }
    assert!(matches!(
        game.observe(2),
        Err(Refusal::NoSuchSeat { seat: 2 })
    ));
}

#[test]
fn a_plan_stops_at_the_first_event_and_refuses_a_bad_length() {
    let mut game = Game::new(Cell::C1NearClear, 11);
    let too_long: Vec<String> = vec!["up".into(); PLAN_MAX + 1];
    let out = game.run_plans([&too_long, &too_long]);
    assert!(matches!(out.refusal, Some(Refusal::PlanLength { .. })));
    assert_eq!(out.ticks, 0);
    let empty: Vec<String> = Vec::new();
    assert!(game.run_plans([&empty, &too_long]).refusal.is_some());

    // Walk seat 0 to the near tree and harvest: the plan must stop on the harvest.
    let mut plan0 = Vec::new();
    let mut probe = Game::new(Cell::C1NearClear, 11);
    for _ in 0..PLAN_MAX {
        let v = probe.observe(0).unwrap();
        if v.legal.contains(&"harvest".to_string()) {
            plan0.push("harvest".to_string());
            break;
        }
        plan0.push("right".to_string());
        probe.step(["right", "left"]).unwrap();
    }
    let plan1 = vec!["left".to_string(); plan0.len() + 3];
    plan0.extend(["left".to_string(), "left".to_string(), "left".to_string()]);
    let out = game.run_plans([&plan0, &plan1]);
    assert_eq!(out.refusal, None);
    assert!(out.events.contains(&Event::Harvest), "{out:?}");
    assert!(
        out.ticks < plan0.len(),
        "the plan must stop at the harvest, not run on"
    );
}

#[test]
fn the_verdict_is_the_dual_boolean() {
    assert!(verdict(1, 1));
    assert!(!verdict(0, 7700));
    assert!(!verdict(50, 0));
}

#[test]
fn the_score_is_raw_and_the_oracle_is_read_at_the_start() {
    let game = Game::new(Cell::C1NearClear, 11);
    let s = game.score();
    assert!(s.oracle_far > 0, "C1 has something to bank: {s:?}");
    assert_eq!((s.near, s.far, s.far_relayed), (0, 0, 0));
    assert_eq!(s.relayed_rate(), (0, s.oracle_far));
    assert!(!s.verdict);
}

/// The seed reaches the world on C3–C5 only — DERIVED from the configuration.
#[test]
fn the_seed_reaches_the_world_only_where_the_config_draws() {
    assert!(!Cell::C1NearClear.seed_draws_world());
    assert!(!Cell::C2FarClear.seed_draws_world());
    assert!(Cell::C3NearForest.seed_draws_world());
    assert!(Cell::C4FarForest.seed_draws_world());
    assert!(Cell::C5Composition.seed_draws_world());
    // And the derivation is TRUE of the world: two seeds, one Classic header.
    assert_eq!(
        Game::new(Cell::C1NearClear, 11).replay()[0]["far_tree"],
        Game::new(Cell::C1NearClear, 42).replay()[0]["far_tree"]
    );
}

#[test]
fn a_nonce_is_reproducible_fresh_and_bankable() {
    for cell in Cell::ALL {
        let a = draw_nonce(0xDEAD_BEEF, cell).unwrap();
        assert_eq!(
            a,
            draw_nonce(0xDEAD_BEEF, cell).unwrap(),
            "same entropy, same nonce"
        );
        assert_ne!(
            a,
            draw_nonce(0xDEAD_BEF0, cell).unwrap(),
            "other entropy, other nonce"
        );
        assert!(!CANONICAL_SEEDS.contains(&a));
        assert!(
            Game::new(cell, a).score().oracle_far > 0,
            "{cell:?}: nonce {a} banks nothing"
        );
    }
}

#[test]
fn a_replay_is_what_cargo_viz_reads() {
    let mut game = Game::new(Cell::C1NearClear, 11);
    game.step(["right", "left"]).unwrap();
    let r = game.replay();
    let arr = r.as_array().unwrap();
    assert_eq!(arr.len(), 3, "header + initial frame + one tick");
    assert_eq!(arr[0]["cell"], "C1");
    assert_eq!(arr[0]["seed"], 11);
    assert!(arr[0].get("width").is_some() && arr[1].get("agents").is_some());
}

#[test]
fn profiles_cross_and_dominate() {
    use profiles::{dominates, profile};
    let steady = profile(&[0.5; 5]);
    let spiky = profile(&[0.0, 0.0, 1.0, 1.0, 1.0]);
    assert_eq!(dominates(&steady, &spiky), None);
    let good = profile(&[0.6, 0.7, 0.8, 0.9, 1.0]);
    let poor = profile(&[0.1, 0.2, 0.3, 0.4, 0.5]);
    assert_eq!(dominates(&good, &poor), Some(std::cmp::Ordering::Greater));
}

#[test]
fn the_rates_are_never_clamped_and_say_nothing_where_nothing_is_reachable() {
    let s = Score {
        near: 1,
        far: 300,
        far_relayed: 200,
        relays: 3,
        oracle_far: 154,
        oracle_total: 155,
        verdict: true,
    };
    let (r, t) = s.rates();
    assert!(
        r.unwrap() > 1.0,
        "a rate above 1 is SHOWN, not clamped (rule 16)"
    );
    assert!(t.unwrap() > 1.0);
    let empty = Score {
        oracle_far: 0,
        oracle_total: 0,
        ..s
    };
    assert_eq!(
        empty.rates(),
        (None, None),
        "nothing reachable measures nothing — never a 0"
    );
}

#[test]
fn a_lesson_helps_only_where_the_witness_lost() {
    assert_eq!(teaching_reading(false, true), Reading::Helped);
    assert_eq!(teaching_reading(true, false), Reading::Hurt);
    assert_eq!(teaching_reading(true, true), Reading::Unchanged);
    assert_eq!(teaching_reading(false, false), Reading::Unchanged);
}

/// 🃏 **A JOKER IS THE BENCH'S TUTOR, ON THE SEAT'S VIEW ONLY.** Two seats that play
/// nothing but jokers play exactly what a `RelayTutor` driven straight on the world's
/// local observations plays, tick after tick — live against live, on every cell. And
/// asking for a joker moves nothing: the same question twice gets the same answer.
#[test]
fn a_joker_is_the_tutor_on_the_seat_view_and_moves_nothing() {
    for cell in Cell::ALL {
        let mut game = Game::new(cell, 7);
        let mut env = Gatherelay::new(cell.config());
        let mut obs = env.reset(Some(7));
        let mut tutor = crate::tutor::RelayTutor::new();
        for _ in 0..60 {
            if game.done() {
                break;
            }
            let expected = [0, 1].map(|s| tutor.action(s, &obs[&s], 0));
            let jokers = [0, 1].map(|s| game.joker(s).expect("a joker is legal"));
            assert_eq!(
                jokers,
                [0, 1].map(|s| game.joker(s).unwrap()),
                "{cell:?}: asking moved the tutor"
            );
            assert_eq!(
                jokers,
                expected.map(|a| ACTION_NAMES[a].to_string()),
                "{cell:?}: the joker is not the tutor"
            );
            game.step([jokers[0].as_str(), jokers[1].as_str()]).unwrap();
            let actions: HashMap<usize, usize> =
                [(0, expected[0]), (1, expected[1])].into_iter().collect();
            obs = env.step(&actions).obs;
        }
    }
}

/// 🃏 A joker is refused where a move would be: on a seat that does not exist, and
/// once the game is over.
#[test]
fn a_joker_is_refused_where_a_move_would_be() {
    let mut game = Game::new(Cell::C1NearClear, 3);
    assert_eq!(game.joker(SEATS), Err(Refusal::NoSuchSeat { seat: SEATS }));
    while !game.done() {
        let j = [game.joker(0).unwrap(), game.joker(1).unwrap()];
        game.step([j[0].as_str(), j[1].as_str()]).unwrap();
    }
    assert_eq!(game.joker(0), Err(Refusal::Over));
}

#[test]
fn a_variant_is_its_twin_under_the_two_overrides_of_rire_classic_and_nothing_else() {
    assert_eq!(
        Cell::VARIANTS.map(Cell::id),
        ["C1R", "C2R"],
        "the declared variants"
    );
    for variant in Cell::VARIANTS {
        assert!(
            !Cell::ALL.contains(&variant),
            "{}: a variant, never a column",
            variant.id()
        );
        let twin = Cell::parse(variant.id().trim_end_matches('R')).expect("a twin in the matrix");
        assert!(Cell::ALL.contains(&twin));
        assert_eq!(
            Cell::parse(&variant.id().to_ascii_lowercase()),
            Some(variant)
        );
        assert_eq!(
            (variant.preset(), variant.scenario()),
            (twin.preset(), twin.scenario())
        );
        let mut expected = twin.config();
        assert_ne!(
            expected.camp_knowledge,
            CampKnowledge::InVisionOnly,
            "{}",
            twin.id()
        );
        expected.camp_knowledge = CampKnowledge::InVisionOnly;
        expected.conflict_order = ConflictOrder::RandomSeeded;
        assert_eq!(
            variant.config(),
            expected,
            "{} is the restricted-visibility variant of {}",
            variant.id(),
            twin.id()
        );
        assert!(
            !variant.config().randomize_layout,
            "{}: the layout stays fixed",
            variant.id()
        );
        assert!(
            variant.seed_draws_world(),
            "{}: the tick order is drawn",
            variant.id()
        );
        let back: Cell = serde_json::from_str(&format!("\"{}\"", variant.id())).unwrap();
        assert_eq!(back, variant);
    }
}

/// 2026-11-11: a game runs to `max_steps`, even once the world is empty. Three guards: it ends at that tick and no
/// earlier; once the world has terminated, walking on changes nothing in the score; and the far fruit never exceeds
/// its oracle. Played by the tutor, and by the legal walk that loses its baskets.
#[test]
fn a_game_runs_to_max_steps_and_an_empty_world_changes_nothing() {
    for cell in Cell::ALL.into_iter().chain(Cell::VARIANTS) {
        for seed in [11, 42, 97] {
            for tutor in [true, false] {
                let mut game = Game::new(cell, seed);
                let (mut ticks, mut at_end) = (0usize, None);
                while !game.done() {
                    let joint = if tutor {
                        [game.joker(0).unwrap(), game.joker(1).unwrap()]
                    } else {
                        walk(&game, ticks)
                    };
                    game.step([joint[0].as_str(), joint[1].as_str()]).unwrap();
                    ticks += 1;
                    if at_end.is_none() && game.env.terminated() {
                        at_end = Some((ticks, game.score()));
                    }
                }
                let what = format!("{cell:?} seed {seed} tutor {tutor}");
                assert_eq!(ticks, usize::from(cell.config().max_steps), "{what}");
                let s = game.score();
                if let Some((t, before)) = at_end {
                    assert_eq!(
                        s, before,
                        "{what}: the world ended at tick {t}, yet the score moved after it"
                    );
                }
                assert!(
                    s.far <= s.oracle_far,
                    "{what}: far {} > oracle {}",
                    s.far,
                    s.oracle_far
                );
            }
        }
    }
}
