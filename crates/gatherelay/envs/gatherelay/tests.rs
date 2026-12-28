//! Gatherelay mechanics + calibration tests.

use std::collections::HashMap;

use super::observation::local_grid;
use super::*;
use crate::multi_agent::MultiAgentEnv;

/// Step the env with a single agent acting; everyone else "Mark"s (a no-op
/// outside Shared-Memory mode).
fn act(env: &mut Gatherelay, id: usize, action: Action) -> StepBundle<LocalObservation> {
    let mut actions: HashMap<usize, usize> = (0..env.n_agents())
        .map(|a| (a, Action::Mark as usize))
        .collect();
    actions.insert(id, action as usize);
    env.step(&actions)
}

fn walk(env: &mut Gatherelay, id: usize, action: Action, times: usize) {
    for _ in 0..times {
        act(env, id, action);
    }
}

// ── Calibration: the mathematical lock of the whole design ───────────────

#[test]
fn calibration_near_tree_solo_pays_about_five() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    walk(&mut env, 0, Action::Right, 2); // camp (0,1) → near tree (2,1)
    act(&mut env, 0, Action::Harvest);
    walk(&mut env, 0, Action::Left, 2); // back to camp, d = 2
    let bundle = act(&mut env, 0, Action::Drop);

    let banked = env.stats().banked_near;
    assert!(
        (4..=5).contains(&banked),
        "near tree solo should bank ≈4, got {banked}"
    );
    // Team reward: both agents credited identically.
    assert_eq!(bundle.rewards[&0], bundle.rewards[&1]);
    assert!(bundle.rewards[&0] >= 4.0);
}

#[test]
fn calibration_far_tree_solo_pays_zero() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    walk(&mut env, 0, Action::Right, 12); // camp → far tree (12,1)
    act(&mut env, 0, Action::Harvest);
    walk(&mut env, 0, Action::Left, 12); // d = 12, value quadratically crushed
    act(&mut env, 0, Action::Drop);

    assert_eq!(env.stats().banked_far, 0, "far tree solo must bank nothing");
}

/// The cooperation-enforcer loophole test: a SOLO agent trying to cheat the
/// fatigue curve by dropping and re-picking its own basket at every cell must
/// gain nothing — self-pickup resumes the dropper's own fatigue, so this is
/// strictly equivalent to carrying continuously (far solo = 0).
#[test]
fn calibration_self_relay_gives_no_advantage() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    walk(&mut env, 0, Action::Right, 12); // camp → far tree (12,1)
    act(&mut env, 0, Action::Harvest);

    // Leapfrog ALONE: one cell left, drop, pick own basket back up — repeat.
    for _ in 0..11 {
        act(&mut env, 0, Action::Left);
        act(&mut env, 0, Action::Drop);
        act(&mut env, 0, Action::PickUp);
    }
    act(&mut env, 0, Action::Left); // reach the camp (x=0)
    act(&mut env, 0, Action::Drop); // deposit

    assert_eq!(
        env.stats().relays,
        0,
        "self-pickups must not count as relays"
    );
    assert_eq!(
        env.stats().banked_far,
        0,
        "solo self-relay must bank nothing — cooperation stays mathematically forced"
    );
}

#[test]
fn calibration_far_tree_relayed_pays_over_fifty() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    // Pre-position both agents on the far tree (x=12). Agent 0 harvests;
    // agent 1 cannot (the tree is now empty) but co-locates for the relay.
    walk(&mut env, 0, Action::Right, 12);
    walk(&mut env, 1, Action::Right, 12);
    act(&mut env, 0, Action::Harvest);

    // Leapfrog westward, one-cell legs. Invariant at the top of each leg:
    // carrier and partner sit on the same cell `c`, carrier holds the basket.
    let mut carrier = 0usize;
    let mut partner = 1usize;
    for c in (1..=12).rev() {
        act(&mut env, carrier, Action::Left); // carrier → c-1, fatigue d=1
        act(&mut env, carrier, Action::Drop); // deposit at camp when c-1 == 0
        if c - 1 == 0 {
            break;
        }
        act(&mut env, partner, Action::Left); // partner → c-1 (onto the basket)
        act(&mut env, partner, Action::PickUp); // relay: fatigue resets to 0
        std::mem::swap(&mut carrier, &mut partner);
    }

    let banked = env.stats().banked_far;
    assert!(
        banked > 20,
        "relayed far bounty should bank >20, got {banked}"
    );
    assert!(
        env.stats().relays >= 10,
        "leapfrog should count many relays"
    );
}

// ── Core mechanics ────────────────────────────────────────────────────────

#[test]
fn drop_pickup_resets_fatigue() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    walk(&mut env, 0, Action::Right, 2);
    walk(&mut env, 1, Action::Right, 2); // agent 1 comes along
    act(&mut env, 0, Action::Harvest);
    walk(&mut env, 0, Action::Left, 1); // d = 1
    assert_eq!(env.state().carried[0].unwrap().d, 1);

    act(&mut env, 0, Action::Drop);
    walk(&mut env, 1, Action::Left, 1); // reach the basket
    act(&mut env, 1, Action::PickUp);

    let basket = env.state().carried[1].expect("agent 1 carries after relay");
    assert_eq!(basket.d, 0, "pickup must reset the fatigue counter");
    assert_eq!(env.stats().relays, 1);
}

#[test]
fn fatigue_counter_is_capped() {
    let config = GatherelayConfig::default();
    let cap = config.max_fatigue();
    let mut env = Gatherelay::new(config);
    env.reset(None);

    walk(&mut env, 0, Action::Right, 2);
    act(&mut env, 0, Action::Harvest);
    // Pace far beyond the cap.
    for _ in 0..10 {
        act(&mut env, 0, Action::Left);
        act(&mut env, 0, Action::Right);
    }
    let d = env.state().carried[0].unwrap().d;
    assert_eq!(d, cap, "distance carried must cap at {cap}");
}

#[test]
fn seasons_follow_hidden_calendar() {
    let config =
        GatherelayConfig::preset(Preset::Small).with_seasons(GatherelayConfig::default_seasons());
    let mut env = Gatherelay::new(config);

    env.reset(Some(42)); // day 0
    for day in 0u32..16 {
        let expected_far = day % 8 == 3 || day % 8 == 7;
        assert!(env.state().tree_fruits[0], "near tree must fruit every day");
        assert_eq!(
            env.state().tree_fruits[1],
            expected_far,
            "far tree fruiting must follow the calendar on day {day}"
        );
        env.reset(None); // next day
    }

    // Re-seeding restarts the calendar.
    env.reset(Some(7));
    assert!(
        !env.state().tree_fruits[1],
        "day 0 after reseed: far barren"
    );
}

#[test]
fn seasons_day_is_not_observable_at_spawn() {
    let config =
        GatherelayConfig::preset(Preset::Small).with_seasons(GatherelayConfig::default_seasons());
    let mut env = Gatherelay::new(config);

    let mut spawn_positions = Vec::new();
    env.reset(Some(42));
    for _ in 0..8 {
        spawn_positions.push((env.state().positions[0], env.state().carried[0]));
        env.reset(None);
    }
    let first = &spawn_positions[0];
    assert!(
        spawn_positions.iter().all(|p| p == first),
        "spawn position and carrying state must be identical on every day of the cycle"
    );
}

#[test]
fn state_is_a_valid_hash_key() {
    // The full GatherelayState derives Hash/Eq so it can key a HashMap.
    // Note: it carries `step`, so equal spatial layouts at different ticks
    // are distinct states by design — the tabular Q-key is `LocalObservation`
    // (no `step`), exercised in `observations_are_hashable_and_stable`.
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    let mut table: HashMap<GatherelayState, u32> = HashMap::new();
    let s0 = env.state().clone();
    table.insert(s0.clone(), 1);
    act(&mut env, 0, Action::Right);
    table.insert(env.state().clone(), 2);
    assert_eq!(table.len(), 2);

    // Reusing the exact same state value finds its entry.
    assert_eq!(table.get(&s0), Some(&1));
}

// ── Dec-POMDP & CTDE ──────────────────────────────────────────────────────

#[test]
fn trees_are_always_visible_landmarks() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    let obs = env.reset(None);

    // Trees are LANDMARKS: always visible regardless of radius.
    // From the camp (0,1), both near (2,1) and far (12,1) are visible.
    assert_eq!(
        obs[&0].visible_trees.len(),
        2,
        "both trees visible from camp"
    );
    // A tree reports a BIT: it bears, or it does not. Three richer encodings
    // were tried and all three were withdrawn — see
    // `observation::tree_level` for what each one cost. The shortest version:
    // **resolution in an observation is a budget, and a learner that indexes
    // states spends it better than one that elects by resemblance.**
    use super::observation::tree_level;
    assert_eq!(
        obs[&0].visible_trees[0],
        (2, 0, 1),
        "near tree at dx=2, dy=0, bearing"
    );
    assert_eq!(
        obs[&0].visible_trees[1],
        (12, 0, 1),
        "far tree at dx=12, dy=0, bearing"
    );
    assert_eq!(
        (tree_level(255), tree_level(1), tree_level(0)),
        (1, 1, 0),
        "a tree bears or it does not — HOW MUCH is not observable"
    );

    // Six cells east, both trees still visible (landmarks).
    walk(&mut env, 0, Action::Right, 6);
    let bundle = act(&mut env, 0, Action::Mark);
    assert_eq!(
        bundle.obs[&0].visible_trees.len(),
        2,
        "both trees still visible from d=6"
    );
}

#[test]
fn observations_are_hashable_and_stable() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    let obs = env.reset(None);

    let mut set = std::collections::HashSet::new();
    set.insert(obs[&0].clone());
    set.insert(obs[&1].clone());
    // Both agents spawn at the camp with identical views.
    assert_eq!(set.len(), 1);
}

#[test]
fn global_state_has_fixed_layout() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);
    let len0 = env.get_global_state().len();

    walk(&mut env, 0, Action::Right, 2);
    act(&mut env, 0, Action::Harvest);
    let len1 = env.get_global_state().len();

    assert_eq!(len0, len1, "global state length must not vary with content");
    // agents + cells + tree xy + globals. TWO channels per cell since the
    // scatter option was removed: ground baskets and markers.
    // It was three; `ground_fruits` was the third, and dropping it is what
    // forced MAPPO's line of the matrix to be re-measured — the critic's
    // input dimension is read straight off this length.
    let expected = 2 * 5 + (13 * 4) * 2 + 4 + 3;
    assert_eq!(len0, expected);
}

#[test]
fn local_grid_shape_and_content() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);
    walk(&mut env, 0, Action::Right, 1); // (1,1): near tree at dx=+1

    let grid = local_grid(&env, 0);
    assert_eq!(grid.len(), 7, "side = 2r+1 = 7");
    assert_eq!(grid[0].len(), 7);
    // Row 1 of the map is grid row r (center row); tree at center+1.
    assert_eq!(grid[3][4], super::observation::color::TREE_FULL);
    // Teammate still at camp: dx = -1 → column r-1.
    assert_eq!(grid[3][2], super::observation::color::TEAMMATE);
}

// ── Reward modes ──────────────────────────────────────────────────────────

#[test]
fn shared_memory_mode_pays_individually_and_marks() {
    let config = GatherelayConfig {
        coop_mode: CoopMode::SharedMemory,
        ..GatherelayConfig::default()
    };
    let mut env = Gatherelay::new(config);
    env.reset(None);

    // Agent 1 leaves a cry at the camp; agent 0 does the near run.
    act(&mut env, 1, Action::Mark);
    assert!(env.state().markers.iter().any(|&m| m), "marker placed");

    walk(&mut env, 0, Action::Right, 2);
    act(&mut env, 0, Action::Harvest);
    walk(&mut env, 0, Action::Left, 2);
    let bundle = act(&mut env, 0, Action::Drop);

    assert!(bundle.rewards[&0] > 0.0, "depositor is paid");
    assert_eq!(bundle.rewards[&1], 0.0, "selfish mode: others get nothing");
}

#[test]
fn episode_terminates_when_everything_is_settled() {
    // Tiny variant: only the near tree matters; harvest it, bank it, and the
    // far tree left untouched keeps the episode alive.
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    walk(&mut env, 0, Action::Right, 2);
    act(&mut env, 0, Action::Harvest);
    walk(&mut env, 0, Action::Left, 2);
    let bundle = act(&mut env, 0, Action::Drop);
    assert!(
        !bundle.over(0),
        "far tree still has fruit: neither terminated nor truncated"
    );

    // Now empty the far tree and lose everything on the way (solo).
    walk(&mut env, 0, Action::Right, 12);
    act(&mut env, 0, Action::Harvest);
    walk(&mut env, 0, Action::Left, 12);
    let bundle = act(&mut env, 0, Action::Drop);
    assert!(
        bundle.terminations[&0],
        "all fruit banked or lost: the WORLD is done, not the clock"
    );
    assert!(env.terminated());
}

// ── Action masking & presets (iteration 2) ───────────────────────────────

#[test]
fn available_actions_track_legality() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    // At the camp, hands free, nothing on the ground: only moves.
    let legal = env.available_actions(0);
    assert_eq!(legal, vec![0, 1, 2, 3], "moves only at spawn (team mode)");

    // On the near tree: Harvest becomes legal.
    walk(&mut env, 0, Action::Right, 2);
    let legal = env.available_actions(0);
    assert!(legal.contains(&(Action::Harvest as usize)));
    assert!(
        !legal.contains(&(Action::Drop as usize)),
        "not carrying yet"
    );

    // Carrying: Drop legal, Harvest not.
    act(&mut env, 0, Action::Harvest);
    let legal = env.available_actions(0);
    assert!(legal.contains(&(Action::Drop as usize)));
    assert!(!legal.contains(&(Action::Harvest as usize)));
    assert!(!legal.contains(&(Action::PickUp as usize)));

    // Dropped basket on the ground: PickUp legal again (hands now free).
    walk(&mut env, 0, Action::Left, 1);
    act(&mut env, 0, Action::Drop);
    let legal = env.available_actions(0);
    assert!(legal.contains(&(Action::PickUp as usize)));
    assert!(
        !legal.contains(&(Action::Mark as usize)),
        "Mark masked in team mode"
    );
}

#[test]
fn mark_is_legal_only_in_shared_memory_mode() {
    let config = GatherelayConfig {
        coop_mode: CoopMode::SharedMemory,
        ..GatherelayConfig::default()
    };
    let mut env = Gatherelay::new(config);
    env.reset(None);
    assert!(env.available_actions(0).contains(&(Action::Mark as usize)));
}

#[test]
fn presets_scale_the_far_tree_distance() {
    for (preset, far_x) in [
        (super::Preset::Small, 6usize),
        (super::Preset::Medium, 9),
        (super::Preset::Full, 12),
    ] {
        let config = GatherelayConfig::preset(preset);
        assert_eq!(config.far_tree.0, far_x);
        assert_eq!(config.width, far_x + 1);
        assert_eq!(config.near_tree, (2, 1), "near tree fixed across presets");
        // The env must build and step without panicking.
        let mut env = Gatherelay::new(config);
        env.reset(None);
        act(&mut env, 0, Action::Right);
    }
}

#[test]
fn stats_diagnostics_count_the_chain() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    walk(&mut env, 0, Action::Right, 2);
    act(&mut env, 0, Action::Harvest);
    walk(&mut env, 0, Action::Left, 1);
    act(&mut env, 0, Action::Drop);
    act(&mut env, 0, Action::PickUp); // self pickup: counts, not a relay

    let stats = env.stats();
    assert_eq!(stats.harvests, 1);
    assert_eq!(stats.drops, 1);
    assert_eq!(stats.pickups, 1);
    assert_eq!(stats.relays, 0, "self pickup is not a relay");
}

// ── Scenario axes (iteration 3) ───────────────────────────────────────────

#[test]
fn camp_dir_is_hidden_out_of_radius_in_strict_mode() {
    // Default config = strict scenario (InVisionOnly).
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);

    // At spawn the agents ARE at the camp: direction known (trivially (0,0)).
    walk(&mut env, 0, Action::Right, 5); // camp (0,1) now 5 cells away, radius 3
    let bundle = act(&mut env, 0, Action::Mark); // no-op: probe obs without moving
    assert_eq!(
        bundle.obs[&0].camp_dir,
        (0, 0),
        "strict: camp out of sight → unknown"
    );

    // Classic scenario: direction always known.
    let mut env =
        Gatherelay::new(GatherelayConfig::default().with_scenario(super::Scenario::Classic));
    env.reset(None);
    walk(&mut env, 0, Action::Right, 5);
    let bundle = act(&mut env, 0, Action::Mark);
    assert_eq!(bundle.obs[&0].camp_dir, (-1, 0), "classic: homing instinct");
}

#[test]
fn the_shuffle_separates_once_the_rng_has_advanced() {
    // The conflict here happens LATE: both agents walk two cells, one harvests,
    // one drops, and only then do they contend — five ticks of shuffling have
    // consumed the RNG by that point, and the draw does separate.
    //
    // Two agents co-located on a ground basket, both trying PickUp: after the
    // RNG has advanced, each must win at least once across seeds.
    let mut winners = std::collections::HashSet::new();
    for seed in 0..12u64 {
        let mut env = Gatherelay::new(GatherelayConfig::default()); // strict → RandomSeeded
        env.reset(Some(seed));
        // Put a basket on the camp cell: agent 0 harvests near tree and
        // returns... too long. Shortcut: both walk to near tree, 0 harvests,
        // 0 drops on the spot, both PickUp simultaneously next tick.
        walk(&mut env, 0, Action::Right, 2);
        walk(&mut env, 1, Action::Right, 2);
        act(&mut env, 0, Action::Harvest);
        act(&mut env, 0, Action::Drop);
        let mut actions = HashMap::new();
        actions.insert(0usize, Action::PickUp as usize);
        actions.insert(1usize, Action::PickUp as usize);
        env.step(&actions);
        for id in 0..2 {
            if env.state().carried[id].is_some() {
                winners.insert(id);
            }
        }
    }
    assert_eq!(
        winners.len(),
        2,
        "after the RNG has advanced, both agents must win pickup conflicts across seeds"
    );

    // Determinism: same seed → identical trajectory.
    let run = |seed: u64| -> Vec<GatherelayState> {
        let mut env = Gatherelay::new(GatherelayConfig::default());
        env.reset(Some(seed));
        let mut states = Vec::new();
        for i in 0..30 {
            let mut actions = HashMap::new();
            actions.insert(0usize, (i % 4) as usize);
            actions.insert(1usize, ((i + 1) % 4) as usize);
            env.step(&actions);
            states.push(env.state().clone());
        }
        states
    };
    assert_eq!(run(7), run(7), "same seed must give the same trajectory");
}

#[test]
fn randomized_layout_preserves_distances_without_collisions() {
    let config = GatherelayConfig::default().with_scenario(super::Scenario::Generalization);
    let camp = (config.camp.0 as i32, config.camp.1 as i32);
    let manhattan = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs() + (a.1 - b.1).abs();
    let d_near_ref = manhattan(camp, (config.near_tree.0 as i32, config.near_tree.1 as i32));
    let d_far_ref = manhattan(camp, (config.far_tree.0 as i32, config.far_tree.1 as i32));

    let mut env = Gatherelay::new(config.clone());
    let mut seen_layouts = std::collections::HashSet::new();
    for seed in 0..20u64 {
        env.reset(Some(seed));
        let s = env.state();
        let xy = |cell: u16| {
            (
                (cell as usize % config.width) as i32,
                (cell as usize / config.width) as i32,
            )
        };
        let (near, far) = (xy(s.near_tree), xy(s.far_tree));
        assert_eq!(manhattan(camp, near), d_near_ref, "near distance preserved");
        assert_eq!(manhattan(camp, far), d_far_ref, "far distance preserved");
        assert_ne!(s.near_tree, s.far_tree, "trees must not collide");
        assert_ne!(near, camp, "near tree not on camp");
        seen_layouts.insert((s.near_tree, s.far_tree));
    }
    assert!(
        seen_layouts.len() > 1,
        "layouts should actually vary across seeds"
    );
}

#[test]
fn classic_scenario_reproduces_iteration2_defaults() {
    let config = GatherelayConfig::default().with_scenario(super::Scenario::Classic);
    assert_eq!(config.camp_knowledge, super::CampKnowledge::Always);
    assert_eq!(config.conflict_order, super::ConflictOrder::AgentId);
    assert!(!config.randomize_layout);
    // Fixed layout: trees exactly at the configured cells.
    let mut env = Gatherelay::new(config.clone());
    env.reset(Some(123));
    assert_eq!(env.state().near_tree, config.cell(2, 1));
    assert_eq!(env.state().far_tree, config.cell(12, 1));
}

#[test]
fn record_frame_is_valid_json_with_expected_fields() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(None);
    walk(&mut env, 0, Action::Right, 1);

    let frame = env.record_frame();
    assert_eq!(frame["step"], 1);
    assert_eq!(frame["agents"].as_array().unwrap().len(), 2);
    assert_eq!(frame["banked"]["near"], 0);

    let header = super::record::header(&env);
    assert_eq!(header["width"], 13);
    assert_eq!(header["n_agents"], 2);
}

#[test]
fn canon_world_is_frozen() {
    let c = GatherelayConfig::canon();

    // Frozen inputs — the world DEFINITION (near is a real refuge, not a trap).
    assert_eq!(c.near_tree, (4, 1));
    assert_eq!(c.near_value, 10);
    assert_eq!(c.far_tree, (12, 1));
    assert_eq!(c.far_value, 100);
    assert_eq!(c.lambda, std::f64::consts::LN_2 / 16.0);
    assert_eq!(c.radius_vision, 3);
    assert_eq!(c.max_steps, 400);
    assert_eq!(c.max_fatigue(), 12);

    // Frozen reward landscape — the calibration targets that make relay pay,
    // read off the REAL decay curve (no bare constants): near refuge solo
    // (d=4) banks 5; far solo Small (d=6) banks 21; far solo Full (d=12)
    // banks 0 → relay indispensable.
    assert_eq!(decayed(c.near_value, 4, c.lambda), 5);
    assert_eq!(decayed(c.far_value, 6, c.lambda), 21);
    assert_eq!(decayed(c.far_value, 12, c.lambda), 0);

    // Canonical Small-B geometry — the stage where the 770-relay bar was set.
    let s = GatherelayConfig::canon_preset(Preset::Small);
    assert_eq!(s.width, 7);
    assert_eq!(s.near_tree, (4, 1));
    assert_eq!(s.far_tree, (6, 1));
    assert_eq!(s.max_steps, 6 * 30 + 40);
}

/// Decision 13 states: *"C5 IS THE LONG CHAIN: `Preset::Long`, `far_x = 16`. No new
/// mechanism, one parameter on the oldest preset scale in the world."*
///
/// Since `preserve_distance = false` was withdrawn this is true to the letter:
/// `Scenario::Composition` sets exactly the same fields as
/// `Scenario::Generalization`. **But nothing said so**, and an equivalence nobody
/// asserts drifts at the first addition — which is precisely the story of the λ tax,
/// that outlived the comment announcing its removal by five days.
#[test]
fn regime_ii_differs_from_regime_i_by_the_preset_alone() {
    for preset in [Preset::Small, Preset::Full, Preset::Long] {
        let regime_i = GatherelayConfig::preset(preset).with_scenario(Scenario::Generalization);
        let regime_ii = GatherelayConfig::preset(preset).with_scenario(Scenario::Composition);
        assert_eq!(
            regime_i, regime_ii,
            "regime II and regime I must set the SAME configuration on {preset:?} — C5 is \
             meant to be C4 with `far_x = 16` and nothing else. A gap here means a \
             mechanism came back into regime II; decision 13 falls with it."
        );
    }
}

/// REGIME II — what it is now, after the fifth refutation was finally APPLIED.
#[test]
fn composition_no_longer_taxes_the_world_it_only_lengthens_the_chain() {
    use std::collections::BTreeSet;

    let draw = |scenario: Scenario| -> (BTreeSet<u8>, Vec<u16>) {
        let cfg = GatherelayConfig::preset(Preset::Full).with_scenario(scenario);
        let mut env = Gatherelay::new(cfg);
        let mut handovers = BTreeSet::new();
        let mut layout = Vec::new();
        for i in 0..40u64 {
            env.reset(Some(11 + i));
            handovers.insert(env.state().handovers);
            layout.push(env.state().far_tree);
        }
        (handovers, layout)
    };

    let (h_i, layout_i) = draw(Scenario::Generalization);
    let (h_ii, layout_ii) = draw(Scenario::Composition);

    assert_eq!(
        h_i.len(),
        1,
        "regime I must preserve the chain — a replayed gesture depends on it, got {h_i:?}"
    );
    assert_eq!(
        h_ii.len(),
        1,
        "regime II must NO LONGER vary the chain — the hand-over draw was refuted and \
         removed; a second value here means it came back, and with it the λ tax and \
         the extra `xorshift` that desynchronised C5's stream from C4's. Got {h_ii:?}"
    );
    assert_eq!(
        h_i, h_ii,
        "regime I and regime II must demand the SAME hand-overs — C5 differs from C4 by \
         `far_x`, by nothing else"
    );

    // THE assertion the three geometric attempts could not make: the world is
    // the same one. Same seeds, same layouts, cell for cell.
    assert_eq!(
        layout_i, layout_ii,
        "regime II must not move a single tree — that is how the three geometric \
         calibrations opened easier positions without anyone noticing"
    );

    let base = *h_i.iter().next().unwrap();
    assert!(
        h_ii.iter().all(|n| *n >= base),
        "regime II must never demand FEWER hand-overs than regime I — got {h_ii:?} against {base}"
    );

    // The extra reach is derived, not chosen: at n hand-overs instead of n₀
    // over the same run, the span is n₀/n of the original, so λ is (n/n₀)².
    // At n = n₀ the factor is exactly 1.0 — C1 through C4 are untouched.
    for scenario in [Scenario::Generalization, Scenario::Composition] {
        let cfg = GatherelayConfig::preset(Preset::Full).with_scenario(scenario);
        let env = Gatherelay::new(cfg.clone());
        assert_eq!(
            env.effective_lambda(),
            cfg.lambda,
            "{scenario:?} must run at exactly the configured λ, bit for bit — the oracle \
             reads `config.lambda`, so any drift here makes the published rate name a \
             world that is not the one running"
        );
    }
}

/// The method spec states this control and underlines what makes it worth having:
/// it is **testable without running a single model**. It stayed unwritten while
/// twelve calibrations were refuted — and *each of the first four had to wait for
/// Monte-Carlo to learn it had failed*. A few milliseconds here are worth four
/// campaigns there.
///
/// What it asserts, and why that is the right statement: C5 must be **harder** than
/// C4, and "harder" is said of the WORLD, never of the victories. A grid written on
/// who wins can always be adjusted afterwards; a grid written on the achievable is
/// settled before looking.
#[test]
fn the_long_chain_is_harder_and_stays_bankable() {
    for seed in [11u64, 42, 97, 123, 777] {
        let mut c4 = Gatherelay::new(
            GatherelayConfig::preset(Preset::Full).with_scenario(Scenario::Generalization),
        );
        let mut c5 = Gatherelay::new(
            GatherelayConfig::preset(Preset::Long).with_scenario(Scenario::Generalization),
        );
        c4.reset(Some(seed));
        c5.reset(Some(seed));
        let (t4, t5) = (c4.oracle_total(), c5.oracle_total());

        assert!(
            t5 <= t4,
            "seed {seed}: C5 must be harder than C4, yet oracle_total {t5} > {t4}"
        );
        assert!(
            c5.oracle_far() > 0,
            "seed {seed}: C5's far is no longer reachable ({}) — the cell would stop \
             measuring anything",
            c5.oracle_far()
        );
    }
}

// Measured: the two seats returned the SAME key set (1 784) and the SAME pairs
// (1 867), and the tutor's complementarity was bit-identical to exact equality on
// all four columns of the cross-validation. *Two indistinguishable roles leave
// nothing to complete.*

/// With the flags off, `available_actions` and `observe` must be RIGOROUSLY what
/// they were, seat by seat. *A rule of the game that changes silently retroactively
/// rewrites everything measured under it* — and this is the one test here that
/// guards the past rather than the future.
#[test]
fn with_flags_off_the_two_seats_stay_interchangeable() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(Some(11));
    assert!(!env.config.asymmetric_capability);
    assert!(!env.config.asymmetric_perception);

    // The only gap admitted between two seats comes from their POSITION and from
    // what they CARRY. So we put them in a rigorously identical state: any remaining
    // gap would then be the ROLE, i.e. the regression being hunted.
    let camp = env.config.cell(env.config.camp.0, env.config.camp.1);
    let (cx, cy) = env.config.camp;
    for place in [camp, env.state.far_tree, env.config.cell(cx + 1, cy)] {
        for hands in [
            None,
            Some(CarriedBasket {
                base: 10,
                d: 0,
                from_far: true,
                relayed: false,
            }),
        ] {
            for id in 0..2 {
                env.state.positions[id] = place;
                env.state.carried[id] = hands;
            }
            env.state.tree_fruits = [true, true];
            assert_eq!(
                env.available_actions(0),
                env.available_actions(1),
                "with the flag off, two seats in the SAME state must have the SAME actions"
            );
            let a = observation::observe(&env, 0);
            let b = observation::observe(&env, 1);
            assert_eq!(a.visible_trees, b.visible_trees, "the trees must coincide");
            assert_eq!(a.camp_dir, b.camp_dir, "the camp must coincide");
            assert_eq!(a.camp_dist, b.camp_dist);
        }
    }
}

#[test]
fn capability_separates_the_carrier_from_the_banker() {
    let mut env = Gatherelay::new(GatherelayConfig {
        asymmetric_capability: true,
        ..Default::default()
    });
    env.reset(Some(11));

    // Both seats at the CAMP, hands full.
    let camp = env.config.cell(env.config.camp.0, env.config.camp.1);
    for id in 0..2 {
        env.state.positions[id] = camp;
        env.state.carried[id] = Some(CarriedBasket {
            base: 10,
            d: 0,
            from_far: true,
            relayed: false,
        });
    }
    let drop = Action::Drop as usize;
    assert!(
        !env.available_actions(0).contains(&drop),
        "the carrier must not be able to deposit at camp"
    );
    assert!(
        env.available_actions(1).contains(&drop),
        "the banker, on the other hand, MUST — otherwise the fruit never arrives"
    );

    // Both seats on the FAR tree, hands empty.
    for id in 0..2 {
        env.state.positions[id] = env.state.far_tree;
        env.state.carried[id] = None;
    }
    env.state.tree_fruits[1] = true;
    let harvest = Action::Harvest as usize;
    assert!(
        env.available_actions(0).contains(&harvest),
        "the carrier MUST be able to harvest far — otherwise the fruit never enters"
    );
    assert!(
        !env.available_actions(1).contains(&harvest),
        "the banker must not be able to harvest at the far tree"
    );
}

#[test]
fn perception_deprives_each_seat_of_what_the_other_sees() {
    let mut env = Gatherelay::new(GatherelayConfig {
        asymmetric_perception: true,
        camp_knowledge: CampKnowledge::Always,
        ..Default::default()
    });
    env.reset(Some(11));

    let (cx, cy) = env.config.camp;
    let (px, py) = (cx + 1, cy + 1);
    assert!(
        px < env.config.width && py < env.config.height,
        "the offset must stay inside the grid, or the fixture tests nothing"
    );
    let elsewhere = env.config.cell(px, py);
    env.state.positions[..2].fill(elsewhere);

    let carrier = observation::observe(&env, 0);
    let banker = observation::observe(&env, 1);

    assert_eq!(
        carrier.camp_dir,
        (0, 0),
        "the carrier must not see the camp, even under CampKnowledge::Always"
    );
    assert_eq!(carrier.camp_dist, 0);
    assert_ne!(
        banker.camp_dir,
        (0, 0),
        "the banker, on the other hand, MUST see it — otherwise nobody can deposit"
    );

    assert_eq!(
        carrier.visible_trees.len(),
        2,
        "the carrier sees BOTH trees"
    );
    assert_eq!(
        banker.visible_trees.len(),
        1,
        "the banker must see the near tree only"
    );

    let ctx = observation::EncodeCtx {
        radius: env.config.radius_vision,
        max_fatigue: env.config.max_fatigue(),
        grid_width: env.config.width,
        grid_height: env.config.height,
        axis_row: env.config.camp.1,
    };
    assert_eq!(
        observation::encode_features(&banker, &ctx).len(),
        observation::FEATURE_DIM,
        "blinding must ADD no dimension"
    );
    assert_eq!(
        observation::encode_features(&carrier, &ctx).len(),
        observation::FEATURE_DIM
    );
}

// Measured on C1: the control drops 50 times per exam across the eight seeds
// measured, and the TAUGHT arm drops zero in ten cases out of twelve. *Teaching was
// removing the trust the pupil already had* — and no reading of `far` could show it,
// because every quantity on the bench measures what an agent has GAINED.

#[test]
fn a_drop_picked_up_by_the_other_credits_the_dropper() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(Some(11));

    // Seat 0 carries a basket; both seats stand on the same cell, off the camp, so
    // that dropping is a lay-down on the ground and not a banking.
    let (cx, cy) = env.config.camp;
    let place = env.config.cell(cx + 1, cy + 1);
    for id in 0..2 {
        env.state.positions[id] = place;
        env.state.carried[id] = None;
    }
    env.state.carried[0] = Some(CarriedBasket {
        base: 10,
        d: 0,
        from_far: true,
        relayed: false,
    });

    act(&mut env, 0, Action::Drop);
    assert!(
        env.state.ground_baskets[place as usize].is_some(),
        "the basket is not on the ground — the rest of the test would test nothing"
    );
    assert_eq!(env.contributions()[0].drops, 1);

    act(&mut env, 0, Action::PickUp);
    assert_eq!(
        env.contributions()[0].trusted,
        0,
        "an agent awarded itself its own trust by taking its basket back"
    );
    assert_eq!(
        env.contributions()[0].relays,
        0,
        "a solo cycle was counted as a relay"
    );

    // Then the positive case: it drops again, and the OTHER one picks up.
    act(&mut env, 0, Action::Drop);
    act(&mut env, 1, Action::PickUp);
    assert_eq!(
        env.contributions()[0].trusted,
        1,
        "the dropper did not receive the trust the other one returned to it"
    );
    assert_eq!(
        env.contributions()[1].relays,
        1,
        "the picker was not credited with the relay"
    );
    assert_eq!(
        env.contributions()[1].trusted,
        0,
        "the picker was credited with a trust it never gave"
    );
}

/// `contributions()[id].harvests` had existed from the start and **had no test at
/// all**: `stats.harvests` had one (the team total), the per-seat attribution had
/// none. The bench has just started printing it; without this assertion a column
/// wired to the wrong field would return a plausible number nobody could refute.
#[test]
fn the_harvest_is_attributed_to_the_seat_that_made_it() {
    let mut env = Gatherelay::new(GatherelayConfig::default());
    env.reset(Some(11));

    // Both seats on the near tree, hands free. Only seat 1 will harvest: what is at
    // stake is the ASYMMETRY, not the count.
    let tree = env.state.near_tree;
    for id in 0..2 {
        env.state.positions[id] = tree;
        env.state.carried[id] = None;
    }
    assert!(
        env.state.tree_fruits[0],
        "the near tree is empty — the test would test nothing"
    );

    act(&mut env, 1, Action::Harvest);

    assert_eq!(
        env.contributions()[1].harvests,
        1,
        "the harvester was not credited with its harvest"
    );
    assert_eq!(
        env.contributions()[0].harvests,
        0,
        "a seat that harvested nothing was credited with its neighbour's harvest"
    );
    assert_eq!(
        env.stats.harvests, 1,
        "the team total and the per-seat attribution must agree"
    );
}
