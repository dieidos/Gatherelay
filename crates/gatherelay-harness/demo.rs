//! Scripted relay demonstration (learning-from-demonstration kickstart).
//!
//! Builds a joint action plan that performs the full far-tree leapfrog relay
//! with two agents. Fed through [`crate::iql::IqlTeam::run_scripted`], the
//! trajectory lands in the learners' episode buffers exactly as if they had
//! discovered it themselves — no reward shaping, no env change; the sparse
//! deposit reward stays the only signal. This is the state-of-the-art
//! "demonstration bootstrap" answer to the first-success problem: on `full`,
//! the probability of stumbling on a multi-handoff chain under ε-greedy is
//! essentially zero, so we seed ONE success and let the learner replay it.
//!
//! The plan is conflict-free within every tick (drop and pickup never share a
//! tick), so it works under both `AgentId` and `RandomSeeded` conflict order.
//! It assumes the fixed layout (camp `(0,1)`, far tree `(far_x, 1)`) — with
//! `randomize_layout` (generalization) a single demonstration cannot cover
//! the layout distribution.
use std::collections::HashMap;

use gatherelay::envs::gatherelay::Action;

/// Per-tick joint actions for the two-agent leapfrog relay.
///
/// Invariant maintained leg after leg: the carrier walks row 1, the partner
/// shadows on row 0, and every handoff takes one 1-cell leg (`d = 1`), which
/// keeps `e^(-λ)` of the value per leg — the mathematically optimal relay.
#[allow(clippy::vec_init_then_push)]
pub fn leapfrog_plan(far_x: usize) -> Vec<HashMap<usize, usize>> {
    let tick =
        |a0: Action, a1: Action| HashMap::from([(0usize, a0 as usize), (1usize, a1 as usize)]);

    let mut plan = Vec::new();

    // idles at camp. Agent 1 does Left (x=0, clamped by wall = no-op).

    // 6 ticks: Right, Right, Harvest, Left, Left, Drop (deposit at camp).

    plan.push(tick(Action::Right, Action::Left));

    plan.push(tick(Action::Right, Action::Left));

    plan.push(tick(Action::Harvest, Action::Left));

    plan.push(tick(Action::Left, Action::Left));

    plan.push(tick(Action::Left, Action::Left));

    plan.push(tick(Action::Drop, Action::Left));

    for _ in 0..far_x {
        plan.push(tick(Action::Right, Action::Right));
    }

    plan.push(tick(Action::Harvest, Action::Up));

    // Per leg: [both Left] [carrier Drop, partner Down] [carrier Up, partner PickUp].

    // On the last leg the Drop lands on the camp cell = deposit, plan ends.

    let mut carrier = 0usize; // agent id currently holding the basket

    for x in (0..far_x).rev() {
        let (c, p) = (carrier, 1 - carrier);

        let leg = |ca: Action, pa: Action| {
            let mut m = HashMap::new();

            m.insert(c, ca as usize);

            m.insert(p, pa as usize);

            m
        };

        plan.push(leg(Action::Left, Action::Left));

        if x == 0 {
            plan.push(leg(Action::Drop, Action::Down)); // deposit at camp

            break;
        }

        plan.push(leg(Action::Drop, Action::Down));

        plan.push(leg(Action::Up, Action::PickUp)); // relay: fresh carrier

        carrier = p;
    }

    plan
}

pub fn leapfrog_plan_multi(far_x: usize, n_cycles: usize) -> Vec<HashMap<usize, usize>> {
    let one = leapfrog_plan(far_x);

    if n_cycles <= 1 {
        return one;
    }

    let phase_0_len = 6;

    let far_only: Vec<HashMap<usize, usize>> = one[phase_0_len..].to_vec();

    let mut plan = one;

    for _ in 1..n_cycles {
        plan.extend(far_only.iter().cloned());
    }

    plan
}

/// This variant makes the scripted plan observable at `t=5`: agent 1 goes `Right`
/// while agent 0 drops, walks one cell ahead, climbs to the shadow row on arrival
/// (`t=11`, teammate one cell behind), waits one tick while agent 0 harvests
/// (`t=12`: teammate below, tree still full — a state seen nowhere else), and the
/// legs start at `t=13` exactly as before. **Same length, same relays, same
/// deposits**. B leaves at tick 5 and shifts its approach to the far tree.
/// The original D1 script remains unchanged. See docs/RESEARCH.md#two-ticks-at-camp.
#[allow(clippy::vec_init_then_push)]
pub fn leapfrog_plan_observable(far_x: usize) -> Vec<HashMap<usize, usize>> {
    let tick =
        |a0: Action, a1: Action| HashMap::from([(0usize, a0 as usize), (1usize, a1 as usize)]);
    let mut plan = Vec::new();

    plan.push(tick(Action::Right, Action::Left));
    plan.push(tick(Action::Right, Action::Left));
    plan.push(tick(Action::Harvest, Action::Left));
    plan.push(tick(Action::Left, Action::Left));
    plan.push(tick(Action::Left, Action::Left));
    plan.push(tick(Action::Drop, Action::Right));

    for _ in 1..far_x {
        plan.push(tick(Action::Right, Action::Right));
    }
    plan.push(tick(Action::Right, Action::Up));

    plan.push(tick(Action::Harvest, Action::Up));

    let mut carrier = 0usize;
    for x in (0..far_x).rev() {
        let (c, p) = (carrier, 1 - carrier);
        let leg = |ca: Action, pa: Action| {
            let mut m = HashMap::new();
            m.insert(c, ca as usize);
            m.insert(p, pa as usize);
            m
        };
        plan.push(leg(Action::Left, Action::Left));
        if x == 0 {
            plan.push(leg(Action::Drop, Action::Down));
            break;
        }
        plan.push(leg(Action::Drop, Action::Down));
        plan.push(leg(Action::Up, Action::PickUp));
        carrier = p;
    }
    plan
}

/// The observable first cycle, then the ordinary far-only cycles: after the
/// deposit both seats stand at camp, and from there the original walk (together)
/// is itself observable — every state it visits is one the corpus shows once per
/// cycle. See [`leapfrog_plan_multi`] for the far-only slice.
pub fn leapfrog_plan_multi_observable(far_x: usize, n_cycles: usize) -> Vec<HashMap<usize, usize>> {
    let mut plan = leapfrog_plan_observable(far_x);
    if n_cycles <= 1 {
        return plan;
    }
    let one = leapfrog_plan(far_x);
    let far_only: Vec<HashMap<usize, usize>> = one[6..].to_vec();
    for _ in 1..n_cycles {
        plan.extend(far_only.iter().cloned());
    }
    plan
}

// ── The walker tutor (discrete BipedalWalker) ───────────────────────────

/// The biped tutor's state between two steps (the gait is a state machine,
/// not a fixed plan: it switches on CONTACTS).
#[derive(Debug, Default, Clone, Copy)]

pub struct BipedTutor {
    swing: usize,

    phase_t: usize,

    tick: usize,
}

/// THE WINNING WALKER-TUTOR (probe #15, return +4.7 — the sacred criterion:
/// return > 0 — 1600 steps without falling, vel +0.105). Natively bang-bang: the
/// demonstration is REPLAYABLE through the canon's 81 actions (a quantised PD
/// degenerates into standing still — measured on the 3- and 5-level grids).
pub fn biped_tutor_action(obs: &[f32], st: &mut BipedTutor) -> usize {
    biped_tutor_action_with(BipedGait::WINNER, obs, st)
}

/// THE GAIT'S FIVE SETTINGS — the very axes the gait probe sweeps.
///
/// The frozen tutor is that sweep's best cell. Exposing the settings turns
/// the sweep's OTHER cells into tutors of their own, at other levels: that is
/// what a ladder of masters is made of, and it needs no new gait to be
/// invented — only the ones already measured to be reachable.
#[derive(Debug, Clone, Copy)]

pub struct BipedGait {
    pub lift: usize,

    pub max_swing: usize,

    pub duty_stance_hip: usize,

    pub duty_swing_hip: usize,

    pub knee_relax: bool,
}

impl BipedGait {
    /// Sweep cell n°15 — the frozen winner (+4.7, 1600 steps, vel +0.105).
    pub const WINNER: Self = Self {
        lift: 6,

        max_swing: 32,

        duty_stance_hip: 3,

        duty_swing_hip: 2,

        knee_relax: true,
    };
}

/// The gait, parameterized. `biped_tutor_action` is this one at [`BipedGait::WINNER`],
/// so the canonical tutor's behaviour is unchanged to the bit.
pub fn biped_tutor_action_with(g: BipedGait, obs: &[f32], st: &mut BipedTutor) -> usize {
    let (lift, max_swing) = (g.lift, g.max_swing);

    let (duty_stance_hip, duty_swing_hip) = (g.duty_stance_hip, g.duty_swing_hip);

    let contact_swing = obs.get(4 + 5 * st.swing + 4).copied().unwrap_or(0.0) > 0.5;

    if (st.phase_t > lift && contact_swing) || st.phase_t > max_swing {
        st.swing = 1 - st.swing;

        st.phase_t = 0;
    }

    let (sw, stance) = (st.swing, 1 - st.swing);

    let mut t = [0i8; 4];

    if st.tick.is_multiple_of(duty_stance_hip) {
        t[2 * stance] = -1;
    }

    t[2 * stance + 1] = 1; // stance knee: straight, it carries the body

    if st.tick.is_multiple_of(duty_swing_hip) {
        t[2 * sw] = 1;
    }

    t[2 * sw + 1] = if st.phase_t <= lift {
        -1 // lift the foot
    } else if g.knee_relax && st.phase_t > 2 * lift {
        0 // the leg hangs: gravity extends it
    } else {
        1
    };

    st.phase_t += 1;

    st.tick += 1;

    t.iter()
        .enumerate()
        .map(|(i, &v)| ((v + 1) as usize) * 3usize.pow(i as u32))
        .sum()
}

// ── Stateful relay tutor (Generalization) ──────────────────────────────
pub use gatherelay::tutor::RelayTutor;

// `RelayTutor` supplies the demonstrations of C3, C4 and C5: everything measured
// there is built on it. For a long while **no compiled test named it** — the only
// probe exercising it lived in `tests/archive/`, which Cargo does not discover, and
// it asserted nothing: it printed six lines.
#[cfg(test)]
mod controle_positif_du_tuteur {
    use super::{RelayTutor, leapfrog_plan};
    use crate::bench::Cell;
    use crate::drivers::iql::IqlTeam;
    use crate::learners::learner::LearnerKind;
    use gatherelay::envs::gatherelay::Gatherelay;
    use gatherelay::multi_agent::MultiAgentEnv;

    /// The three cells the reactive tutor feeds — read from the bench, never
    /// written here.
    fn reactive_cells() -> Vec<Cell> {
        crate::bench::cells::ALL_CELLS
            .into_iter()
            .filter(|c| c.uses_reactive_tutor())
            .collect()
    }

    /// Far fruit brought home **through a relay** over `episodes` demonstrations.
    fn tutor_relays(cell: Cell, seed: u64, episodes: usize) -> u32 {
        let config = cell.config();
        let mut team = IqlTeam::new(&config, LearnerKind::Mc, seed, None);
        let mut env = Gatherelay::new(config.clone());
        env.reset(Some(seed));
        (0..episodes)
            .map(|_| {
                let mut t = RelayTutor::for_world(config.near_value, config.far_value);
                team.run_imposed(&mut env, |s| t.action(s.id, s.tutor_obs, s.max_fatigue))
                    .banked_far_relayed
            })
            .sum()
    }

    /// The same world, driven by the FROZEN plan — the one built once for a distance.
    fn frozen_plan_relays(cell: Cell, seed: u64, episodes: usize) -> u32 {
        let config = cell.config();
        let plan = leapfrog_plan(config.far_tree.0);
        let mut team = IqlTeam::new(&config, LearnerKind::Mc, seed, None);
        let mut env = Gatherelay::new(config.clone());
        env.reset(Some(seed));
        (0..episodes)
            .map(|_| team.run_scripted(&mut env, &plan).banked_far_relayed)
            .sum()
    }

    #[test]
    fn the_tutor_relays_on_every_reactive_cell() {
        for cell in reactive_cells() {
            for seed in [11u64, 42, 97, 123, 777] {
                let relayed = tutor_relays(cell, seed, 3);
                assert!(
                    relayed > 0,
                    "{} / seed {seed}: the reactive tutor relayed NO far fruit at \
                     all over 3 demonstrations. This cell is built on those \
                     demonstrations — without that relay, what it measures is not a \
                     model.",
                    cell.name()
                );
            }
        }
    }

    /// ```text
    /// C3 · Small + Generalization    frozen 539    ⟵ "the layout moves" is not enough
    /// C4 · Full  + Generalization    frozen  72    ⟵ nor is "the chain is long"
    /// ```
    ///
    /// ```text
    /// Near+Forest  small    frozen  539   reactive 2310   ×4.3
    /// Far+Forest   full     frozen   72   reactive  645   ×9.0
    /// Far+Long     custom   frozen   66   reactive  270   ×4.1
    /// ```
    #[test]
    fn the_reactive_tutor_dominates_the_frozen_plan_wherever_it_is_declared() {
        for cell in reactive_cells() {
            let seeds = [11u64, 42, 97, 123, 777];
            let frozen: u32 = seeds
                .into_iter()
                .map(|s| frozen_plan_relays(cell, s, 3))
                .sum();
            let reactive: u32 = seeds.into_iter().map(|s| tutor_relays(cell, s, 3)).sum();
            assert!(
                reactive > frozen,
                "{}: the reactive tutor ({reactive}) no longer dominates the frozen \
                 plan ({frozen}). So switching `bench/arms.rs` over to `RelayTutor` \
                 brought nothing on this cell — or the tutor has regressed, and this \
                 cell's arms are measuring a degraded demonstration.",
                cell.name()
            );
        }
    }
}

pub fn risen_learning_lesson_c1(demos: usize) -> String {
    use gatherelay::play::{Cell, Game};
    let cell = Cell::C1NearClear;
    let config = cell.config();
    let plan = leapfrog_plan_multi(config.far_tree.0, (config.max_cycles / 2) as usize);
    let name = |a: usize| gatherelay::agent_protocol::ACTION_NAMES[a];
    let mut out = String::new();
    for d in 1..=demos {
        out += &format!("Demonstration {d} of {demos}:\n");
        let mut game = Game::new(cell, 11);
        for (t, tick) in plan.iter().enumerate() {
            if game.done() {
                break;
            }
            let before = game.score();
            let (a0, a1) = (tick[&0], tick[&1]);
            game.step([name(a0), name(a1)])
                .expect("the bench's demonstration is legal on the arena's C1");
            let after = game.score();
            let reward = (after.near + after.far) - (before.near + before.far);
            out += &if reward > 0 {
                format!("{t}: {a0} {a1} reward {reward}\n")
            } else {
                format!("{t}: {a0} {a1}\n")
            };
        }
    }
    out
}

/// The maps a resampled cell's lesson is played on (`bench/fixtures/demos/C3.txt`, `C4.txt`): three,
/// DECLARED — the first three seeds from 101 that draw three DIFFERENT maps on C3 and on C4
/// (the layouts come in pairs of seeds: 103 draws 102's map) — and none of them a seed the bench
/// or the arena examines on (11, 42, 97, 123, 777): a demonstration on the exam's own map would
/// hand over its answer.
pub const LESSON_SEEDS: [u64; 3] = [101, 102, 104];

pub const WIDE_LESSON_N: usize = 12;

/// The exam's seeds, the bench's and the arena's: a demonstration on one of them would hand over its answer.
const EXAM_SEEDS: [u64; 5] = [11, 42, 97, 123, 777];

/// The first `n` seeds from 101 whose maps are all different on C3 AND on C4, none an exam seed, and on which the
/// tutor relays far fruit without a refused gesture — derived, never typed, so the file says how it was drawn.
pub fn wide_lesson_seeds(n: usize) -> Vec<u64> {
    use gatherelay::play::Cell;
    let cells = [Cell::C3NearForest, Cell::C4FarForest];
    let mut seen: [Vec<String>; 2] = [Vec::new(), Vec::new()];
    let mut out = Vec::new();
    let mut seed = 101u64;
    while out.len() < n {
        assert!(
            seed < 101 + 10_000,
            "no {n} distinct relaying lesson maps from seed 101"
        );
        if !EXAM_SEEDS.contains(&seed) {
            let eps = cells.map(|c| tutor_episode(c, seed));
            let maps = eps
                .each_ref()
                .map(|e| serde_json::to_string(&e.start).expect("a view serialises"));
            let fresh = (0..2).all(|i| !seen[i].contains(&maps[i]));
            if fresh && eps.iter().all(|e| e.far_relayed > 0 && e.refused == 0) {
                for (i, m) in maps.into_iter().enumerate() {
                    seen[i].push(m);
                }
                out.push(seed);
            }
        }
        seed += 1;
    }
    out
}

pub fn risen_learning_lesson_classic(cell: gatherelay::play::Cell, demos: usize) -> String {
    use gatherelay::play::Game;
    let config = cell.config();
    assert!(
        !config.randomize_layout,
        "{}: a classic lesson needs a fixed map",
        cell.id()
    );
    let plan = if config.max_cycles > 0 {
        leapfrog_plan_multi(config.far_tree.0, (config.max_cycles / 2) as usize)
    } else {
        leapfrog_plan(config.far_tree.0)
    };
    let name = |a: usize| gatherelay::agent_protocol::ACTION_NAMES[a];
    let mut out = String::new();
    for d in 1..=demos {
        out += &format!("Demonstration {d} of {demos}:\n");
        let mut game = Game::new(cell, 11);
        for (t, tick) in plan.iter().enumerate() {
            if game.done() {
                break;
            }
            let before = game.score();
            let (a0, a1) = (tick[&0], tick[&1]);
            game.step([name(a0), name(a1)])
                .expect("the bench's demonstration is legal on the arena's cell");
            let after = game.score();
            let reward = (after.near + after.far) - (before.near + before.far);
            out += &if reward > 0 {
                format!("{t}: {a0} {a1} reward {reward}\n")
            } else {
                format!("{t}: {a0} {a1}\n")
            };
        }
    }
    out
}

pub(crate) struct TutorEpisode {
    pub start: [gatherelay::agent_protocol::WireObs; 2],
    /// `(gatherer_0's action, gatherer_1's action, the team's reward)`, one per tick.
    pub steps: Vec<(usize, usize, u32)>,
    /// Read by the lesson's guard (the positive arm): far fruit relayed, gestures refused.
    #[cfg_attr(not(test), allow(dead_code))]
    pub far_relayed: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub refused: usize,
}

pub(crate) fn tutor_episode(cell: gatherelay::play::Cell, seed: u64) -> TutorEpisode {
    use gatherelay::agent_protocol::WireObs;
    use gatherelay::envs::gatherelay::Gatherelay;
    use gatherelay::multi_agent::MultiAgentEnv;
    let config = cell.config();
    let max_fatigue = config.far_tree.0 as u8;
    let mut env = Gatherelay::new(config.clone());
    let mut obs = env.reset(Some(seed));
    let start = [WireObs::from(&obs[&0]), WireObs::from(&obs[&1])];
    let mut tutor = RelayTutor::for_world(config.near_value, config.far_value);
    let (mut steps, mut refused) = (Vec::new(), 0usize);
    while !env.terminated() && !env.truncated() {
        let mut actions: HashMap<usize, usize> = HashMap::with_capacity(2);
        for id in 0..2 {
            let view = crate::drivers::iql::tutor_view(&env, &obs[&id], id);
            let proposed = tutor.action(id, &view, max_fatigue);
            let legal = env.available_actions(id);
            let action = if legal.contains(&proposed) {
                proposed
            } else {
                refused += 1;
                legal[0]
            };
            actions.insert(id, action);
        }
        let before = env.stats();
        let bundle = env.step(&actions);
        let after = env.stats();
        let reward =
            (after.banked_near + after.banked_far) - (before.banked_near + before.banked_far);
        steps.push((actions[&0], actions[&1], reward));
        obs = bundle.obs;
    }
    TutorEpisode {
        start,
        steps,
        far_relayed: env.stats().banked_far_relayed,
        refused,
    }
}

pub fn risen_learning_lesson_reactive(cell: gatherelay::play::Cell, seeds: &[u64]) -> String {
    assert!(
        cell.config().randomize_layout,
        "{}: a reactive lesson is for a drawn map",
        cell.id()
    );
    let mut out = String::new();
    for (d, &seed) in seeds.iter().enumerate() {
        let TutorEpisode { start, steps, .. } = tutor_episode(cell, seed);
        out += &format!(
            "Demonstration {} of {} (a map of its own):
",
            d + 1,
            seeds.len()
        );
        for (seat, view) in start.iter().enumerate() {
            out += &format!(
                "start gatherer_{seat} sees: {}
",
                serde_json::to_string(view).expect("a view serialises")
            );
        }
        for (t, (a0, a1, reward)) in steps.iter().enumerate() {
            out += &if *reward > 0 {
                format!(
                    "{t}: {a0} {a1} reward {reward}
"
                )
            } else {
                format!(
                    "{t}: {a0} {a1}
"
                )
            };
        }
    }
    out
}

#[cfg(test)]
mod lesson_tests {
    #[test]
    fn the_c2_c3_c4_lessons_are_the_bench_demonstrations_replayed_and_they_relay() {
        use gatherelay::play::Cell;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/fixtures/demos/");
        for (cell, built) in [
            (
                Cell::C2FarClear,
                super::risen_learning_lesson_classic(Cell::C2FarClear, 3),
            ),
            (
                Cell::C3NearForest,
                super::risen_learning_lesson_reactive(Cell::C3NearForest, &super::LESSON_SEEDS),
            ),
            (
                Cell::C4FarForest,
                super::risen_learning_lesson_reactive(Cell::C4FarForest, &super::LESSON_SEEDS),
            ),
        ] {
            let path = format!("{dir}{}.txt", cell.id());
            if std::env::var_os("GATHERELAY_UPDATE_DEMOS").is_some() {
                std::fs::write(&path, &built).unwrap();
            }
            let file = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{path}"));
            assert_eq!(
                file.replace("\r\n", "\n"),
                built,
                "{path} drifted from its code"
            );
            assert!(
                built.contains("reward"),
                "{}: the demonstrations bank fruit",
                cell.id()
            );
        }
        // The positive arm, read on the quantity that decides: the sampled demonstrations
        // RELAY far fruit on every resampled map they were drawn on — a lesson that never
        // relays would teach nothing, and nothing would say so.
        for cell in [Cell::C3NearForest, Cell::C4FarForest] {
            for &seed in &super::LESSON_SEEDS {
                let super::TutorEpisode {
                    far_relayed,
                    refused,
                    ..
                } = super::tutor_episode(cell, seed);
                assert!(
                    far_relayed > 0,
                    "{} / seed {seed}: the tutor relayed nothing",
                    cell.id()
                );
                assert_eq!(
                    refused,
                    0,
                    "{} / seed {seed}: the world refused a tutor's gesture",
                    cell.id()
                );
            }
            let maps: Vec<String> = super::LESSON_SEEDS
                .iter()
                .map(|&s| serde_json::to_string(&super::tutor_episode(cell, s).start).unwrap())
                .collect();
            assert!(
                maps[0] != maps[1] && maps[1] != maps[2] && maps[0] != maps[2],
                "{}: two lesson seeds draw the same map — a demonstration wasted",
                cell.id()
            );
        }
        assert!(
            super::LESSON_SEEDS
                .iter()
                .all(|s| ![11, 42, 97, 123, 777].contains(s)),
            "a lesson seed is an exam seed"
        );
    }

    #[test]
    fn the_wide_lessons_of_c3_and_c4_are_twelve_distinct_relaying_maps_and_no_exam_seed() {
        use gatherelay::play::Cell;
        let seeds = super::wide_lesson_seeds(super::WIDE_LESSON_N);
        assert_eq!(seeds.len(), super::WIDE_LESSON_N);
        assert!(
            seeds.iter().all(|s| !super::EXAM_SEEDS.contains(s)),
            "a lesson seed is an exam seed"
        );
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/fixtures/demos/");
        for cell in [Cell::C3NearForest, Cell::C4FarForest] {
            let built = super::risen_learning_lesson_reactive(cell, &seeds);
            let path = format!("{dir}{}-{}.txt", cell.id(), super::WIDE_LESSON_N);
            if std::env::var_os("GATHERELAY_UPDATE_DEMOS").is_some() {
                std::fs::write(&path, &built).unwrap();
            }
            let file = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{path}"));
            assert_eq!(
                file.replace("\r\n", "\n"),
                built,
                "{path} drifted from its code"
            );
            assert_eq!(
                built.matches("Demonstration ").count(),
                super::WIDE_LESSON_N
            );
            let maps: std::collections::HashSet<String> = seeds
                .iter()
                .map(|&s| serde_json::to_string(&super::tutor_episode(cell, s).start).unwrap())
                .collect();
            assert_eq!(
                maps.len(),
                super::WIDE_LESSON_N,
                "{}: two wide lesson seeds draw the same map",
                cell.id()
            );
        }
    }

    #[test]
    fn the_c1_lesson_file_is_the_bench_demonstrations_replayed() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../bench/fixtures/demos/C1.txt"
        );
        let built = super::risen_learning_lesson_c1(3);
        if std::env::var_os("GATHERELAY_UPDATE_DEMOS").is_some() {
            std::fs::create_dir_all(std::path::Path::new(path).parent().unwrap()).unwrap();
            std::fs::write(path, &built).unwrap();
        }
        let file = std::fs::read_to_string(path).expect("bench/fixtures/demos/C1.txt");
        assert_eq!(file.replace("\r\n", "\n"), built);
        assert!(built.contains("reward"), "the demonstrations bank fruit");
    }

    #[test]
    fn c1r_retains_the_c1_layout_and_the_demonstrations_still_bank_there() {
        use gatherelay::envs::gatherelay::{CampKnowledge, ConflictOrder};
        use gatherelay::play::{Cell, Game};
        let (c1, c1r) = (Cell::C1NearClear.config(), Cell::C1RisenLearning.config());
        assert_eq!(
            (c1.camp, c1.far_tree, c1.near_tree),
            (c1r.camp, c1r.far_tree, c1r.near_tree)
        );
        assert_eq!(c1r.camp_knowledge, CampKnowledge::InVisionOnly);
        assert_eq!(c1r.conflict_order, ConflictOrder::RandomSeeded);
        assert!(
            !Cell::ALL.contains(&Cell::C1RisenLearning),
            "a variant, never a column"
        );
        assert_eq!(Cell::parse("c1r"), Some(Cell::C1RisenLearning));
        assert!(Cell::C1RisenLearning.seed_draws_world());
        let plan = super::leapfrog_plan_multi(c1.far_tree.0, (c1.max_cycles / 2) as usize);
        let name = |a: usize| gatherelay::agent_protocol::ACTION_NAMES[a];
        let banked = |cell| {
            let mut g = Game::new(cell, 11);
            for tick in &plan {
                if g.done() {
                    break;
                }
                g.step([name(tick[&0]), name(tick[&1])]).unwrap();
            }
            g.score()
        };
        let (a, b) = (banked(Cell::C1NearClear), banked(Cell::C1RisenLearning));
        assert_eq!((a.near, a.far_relayed), (b.near, b.far_relayed));
    }

    #[test]
    fn c2r_is_c2_as_rire_saw_it_and_the_c2_lesson_relays_there_tick_for_tick() {
        use gatherelay::play::{Cell, Game};
        assert!(
            Cell::VARIANTS.contains(&Cell::C2RisenLearning)
                && !Cell::ALL.contains(&Cell::C2RisenLearning)
        );
        assert_eq!(Cell::parse("c2r"), Some(Cell::C2RisenLearning));
        assert_eq!(
            super::risen_learning_lesson_classic(Cell::C2RisenLearning, 1),
            super::risen_learning_lesson_classic(Cell::C2FarClear, 1),
            "the C2 demonstration reads the same on C2R"
        );
        let c2 = Cell::C2FarClear.config();
        let plan = super::leapfrog_plan_multi(c2.far_tree.0, (c2.max_cycles / 2) as usize);
        let name = |a: usize| gatherelay::agent_protocol::ACTION_NAMES[a];
        let banked = |cell, seed| {
            let mut g = Game::new(cell, seed);
            for tick in &plan {
                if g.done() {
                    break;
                }
                g.step([name(tick[&0]), name(tick[&1])]).unwrap();
            }
            g.score()
        };
        let a = banked(Cell::C2FarClear, 11);
        assert!(
            a.near > 0 && a.far_relayed > 0,
            "the C2 lesson relays on C2"
        );
        for seed in [11, 42, 97, 123, 777] {
            let b = banked(Cell::C2RisenLearning, seed);
            assert_eq!(
                (a.near, a.far_relayed),
                (b.near, b.far_relayed),
                "seed {seed}"
            );
        }
    }
}
