//! The arms — one function per model family, each running a full protocol.

use std::collections::{HashMap, HashSet};

use gatherelay::envs::gatherelay::{CampKnowledge, ConflictOrder, Gatherelay};
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay_learners::policies::mappo::MappoStrongTeam;

use super::taught::teacher_seed;
use super::*;
use crate::bench::Reach;
use crate::bench::exam::{exam_iql, exam_mappo};
use crate::bench::replay::{record_greedy_iql, record_greedy_mappo, save_replay};
use crate::demo::{RelayTutor, leapfrog_plan, leapfrog_plan_multi};
use crate::iql::IqlTeam;
use crate::learners::learner::LearnerKind;

// ── Arms ───────────────────────────────────────────────────────────────────

/// Returns how many acts were sealed. The directory is created if absent and
/// is the caller's to name; nothing else is touched.
///
/// 1. Sealing inside the measured arm would add a disk write to the measured
///    path, and every bit-identical reference would have to be re-proven.
/// 2. Worse: the lesson and the control would then come from the SAME run. A
///    taught line would be compared against an arm that produced its own
///    lesson — a circularity no later control can undo.
pub fn seal_village(cell: Cell, seed: u64, dir: &str) -> usize {
    seal_village_with(cell, seed, dir, None)
}

pub fn seal_village_with(
    cell: Cell,
    seed: u64,
    dir: &str,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> usize {
    let (_, sealed) = build_village_with(cell, seed, dir, external);
    sealed
}

pub(crate) fn village_teacher_with(
    cell: Cell,
    seed: u64,
    dir: &str,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> IqlTeam {
    let (team, _) = build_village_with(cell, seed, dir, external);
    team
}

/// `create_dir_all(dir).ok()` was all that guarded this path, and it guarded
/// nothing. Two consequences, both silent:
fn refuse_an_inhabited_village(dir: &str) {
    let inhabitants = match std::fs::read_dir(dir) {
        Ok(entries) => entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "aimer"))
            .count(),
        // No directory: nothing to protect, that is the normal case.
        Err(_) => return,
    };
    assert!(
        inhabitants == 0,
        "village `{dir}` already carries {inhabitants} sealed act(s).\n   \
         Sealing on top would make it a MIXTURE OF RUNS — the previous run's \
         acts survive,\n   and the teacher recalls them before starting.\n   \
         => name a FRESH directory, or empty this one deliberately."
    );
}

/// The shared body: the schedule runs once, and its two products — the teacher
/// and the count of sealed acts — go to whoever asked.
fn build_village_with(
    cell: Cell,
    seed: u64,
    dir: &str,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> (IqlTeam, usize) {
    let config = cell.config();
    let far_x = config.far_tree.0;
    refuse_an_inhabited_village(dir);
    std::fs::create_dir_all(dir).ok();

    let mut team = IqlTeam::for_village_with(&config, seed, dir, external);
    if super::config::relative_keys(cell.uses_reactive_tutor()) {
        team = team.with_relative_keys();
    }
    let mut env = Gatherelay::new(config.clone());
    env.reset(Some(seed));

    let demos = cell.demos();

    if cell.uses_reactive_tutor() {
        for _ in 0..demos {
            let mut tutor = RelayTutor::for_world(config.near_value, config.far_value);
            let _ = team.run_imposed(&mut env, |s| tutor.action(s.id, s.tutor_obs, s.max_fatigue));
        }
        village_diag(&team, dir, "post-demos", config.n_agents);
        // Reactive cells DO run RL after their demos, unlike Classic ones.
        let mut eps = RISEN_LEARNING_EPS;
        team.set_epsilon(eps);
        let n_rl = risen_learning_episodes_gen();
        for ep in 0..n_rl {
            let _ = team.run_episode(&mut env, false);
            eps = (eps * 0.97).max(0.05);
            team.set_epsilon(eps);
            if (ep + 1) % 10 == 0 || ep + 1 == n_rl {
                village_diag(
                    &team,
                    dir,
                    &format!("RL {}/{n_rl}", ep + 1),
                    config.n_agents,
                );
            }
        }
    } else {
        let plan = if config.max_cycles > 0 {
            leapfrog_plan_multi(far_x, (config.max_cycles / 2) as usize)
        } else {
            leapfrog_plan(far_x)
        };
        for _ in 0..demos {
            let _ = team.run_scripted(&mut env, &plan);
        }
        village_diag(&team, dir, "post-demos", config.n_agents);

        // ```text
        // post-demos: capacities=6 · porrected=66.7 %
        // 60 demos · 36,000 gestures · spread [33434, 1054, 402, 984, 63, 63, 0, 0]
        // what the demos DID: near=3 · far=0 · relayed 0
        // ```
        //
        // **92.9 % of the teacher's gestures are ONE SINGLE action, and the last
        // two columns — `PickUp` among them — are ZERO.** It never picks up. The
        // student therefore faithfully copies noise, and the taught arm returns
        // `far = 0` with nothing accusing the teaching channel.
        //
        // *The `[what the demos DID]` line was already asking the question —
        // "does the teacher still relay when SHOWING?" — and nobody had gone
        // down to read the answer.*
        let n_rl = gatherelay::hatch::number::<usize>("GATHER_RISEN_EPISODES", 0);
        if n_rl > 0 {
            let mut eps = RISEN_LEARNING_EPS;
            team.set_epsilon(eps);
            for ep in 0..n_rl {
                let _ = team.run_episode(&mut env, false);
                eps = (eps * 0.97).max(0.05);
                team.set_epsilon(eps);
                // Report DURING — same rule as the reactive branch: a mute
                // sealing leaves its final zero to be read without knowing which
                // of the two opposite causes played.
                if (ep + 1) % 10 == 0 || ep + 1 == n_rl {
                    village_diag(
                        &team,
                        dir,
                        &format!("RL {}/{n_rl} (classic, on request)", ep + 1),
                        config.n_agents,
                    );
                }
            }
        }
    }

    let exam = gatherelay::hatch::number::<usize>("GATHER_SEAL_EXAM", 20);
    if exam > 0 {
        team.set_epsilon(0.0);
        // What that cost: on C3 the teacher was handed over, ran 200
        // demonstrations, and banked `demo_far = 0`. The number that says so was
        // already being computed here, 200 demonstrations earlier, and dropped.
        // *An instrument that is present, correct, and read by nobody costs more
        // than an absent one, because its absence from a report reads as "there
        // was nothing to record."*
        let mut proof = (0u32, 0u32, 0u32);
        for _ in 0..exam {
            let s = team.run_episode(&mut env, true);
            proof.0 += s.banked_near;
            proof.1 += s.banked_far;
            proof.2 += s.relays;
        }
        eprintln!(
            "  [village exam×{exam}] the teacher ALONE, greedy: near={} far={} relays={} \
             — this is what it can show, before it shows anything",
            proof.0, proof.1, proof.2
        );
        village_diag(&team, dir, &format!("post-exam×{exam}"), config.n_agents);
    }

    village_diag(&team, dir, "final", config.n_agents);

    let sealed = std::fs::read_dir(dir)
        .map(|d| {
            d.filter_map(Result::ok)
                .filter(|e| e.path().extension().is_some_and(|x| x == "aimer"))
                .count()
        })
        .unwrap_or(0);
    let victorious: usize = (0..config.n_agents)
        .map(|id| team.victorious_count(id))
        .sum();
    eprintln!(
        "[village] cell={} seed={seed} · {demos} demonstrations · {sealed} acts ·          {victorious} VICTORIOUS",
        cell.name()
    );
    if victorious == 0 {
        eprintln!(
            "  NO lesson. This is not a technical failure — the crown requires              `won AND understood AND governed`. Read the porrected rate of the RL phase:              > 0 => it governs without winning · ≈ 0 => rapprochement eroded it."
        );
    }
    (team, sealed)
}

fn village_diag(team: &IqlTeam, dir: &str, moment: &str, n_agents: usize) {
    let caps: usize = (0..n_agents).map(|id| team.capacity_count(id)).sum();
    let (por, tot) = (0..n_agents)
        .map(|id| team.porrected_rate(id))
        .fold((0u64, 0u64), |(a, b), (c, d)| (a + c, b + d));
    let acts = std::fs::read_dir(dir)
        .map(|d| {
            d.filter_map(Result::ok)
                .filter(|e| e.path().extension().is_some_and(|x| x == "aimer"))
                .count()
        })
        .unwrap_or(0);
    eprintln!(
        "  [village diag] {moment}: capacities={caps} porrected={:.1}% ({por}/{tot}) acts={acts}",
        if tot == 0 {
            0.0
        } else {
            por as f32 * 100.0 / tot as f32
        }
    );
}

pub(crate) fn run_iql(
    model: Model,
    cell: Cell,
    seed: u64,
    record_replay: bool,
    trace: bool,
) -> (Score, Reach) {
    let (s, r, _) = run_iql_reported(model, cell, seed, record_replay, trace, None);
    (s, r)
}

#[allow(clippy::type_complexity)]
pub(crate) fn run_iql_reported(
    model: Model,
    cell: Cell,
    seed: u64,
    record_replay: bool,
    trace: bool,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> (Score, Reach, Vec<String>) {
    let config = cell.config();

    let far_x = config.far_tree.0;

    let kind = match external {
        Some(_) => LearnerKind::External,
        None => model.learner_kind().unwrap(),
    };

    let n_agents = config.n_agents;

    let mut team = match external {
        Some(f) => IqlTeam::with_external(&config, &vec![kind; n_agents], seed, None, f.clone()),
        None => IqlTeam::new(&config, kind, seed, None),
    };

    // A1: relative keys for Generalization cells (randomize_layout=true).

    // Classic cells keep absolute keys (layout is fixed, position matters).

    // C4 (Full+Gen) also uses relative keys: absolute keys can't generalize

    // across randomized layouts (greedy-connu=0% with absolute keys).

    if super::config::relative_keys(cell.uses_reactive_tutor()) {
        team = team.with_relative_keys();
    }

    // Q's psychology is OPTIMISM: unseen (state, action) pairs start at
    // `Q_OPTIMISTIC_INIT` instead of 0, so the greedy policy is drawn to what
    // it has never tried. SARSA keeps q0 = 0 and therefore replays what it was
    // shown — the audacious/faithful split the matrix rests on.
    //
    // The value is a CALIBRATION, and it cuts both ways: too high and the
    // optimism outranks the demonstrated action itself (an untried action
    // keeps q0 while the taught one relaxes toward `r + γ·max`), so even the
    // short chain is lost; too low and Q becomes a second SARSA. Swept with
    // `GATHER_Q0` on C1/C2, seed 11.
    if model == Model::Q {
        team = team.with_optimistic_init(q_optimistic_init());
    }

    team = team.with_tie_break(super::config::tie_break());

    let mut env = Gatherelay::new(config.clone());

    env.reset(Some(seed));

    // match Generalization (InVisionOnly + RandomSeeded) for observation

    // diversity. Small cells use leapfrog (deterministic, works great).

    // Full cells use RelayTutor + randomize_layout (leapfrog produces 0

    let risen_learning_classic = model == Model::RisenLearning && !cell.uses_reactive_tutor();

    let (demos, episodes, eps0) = match model {
        Model::Bc => {
            // BC learns ONLY from demonstrations: no credit, no exploration.
            // The CHANTIER says: "state→action table from the ONLY
            // demonstrations, no credit, no exploration — reuse run_scripted".
            let d = cell.tabular_demos();
            (d, 0, 0.0)
        }
        Model::RisenLearning => {
            let d = cell.demos();

            // RL episodes with ε=0.8 cause rapprochement which shifts

            // C3 (Small+Gen) is the exception: its 7×4 grid allows random

            // walk to reach the far tree at d=6, so RL exploration helps.

            let gen_episodes = cell.uses_reactive_tutor();

            let e = if gen_episodes {
                risen_learning_episodes_gen()
            } else {
                0
            };

            (d, e, RISEN_LEARNING_EPS)
        }

        _ => {
            // A2: Full cells (C2, C4) have long chains (48-200 ticks).

            // 300 demos let the TD front reach t=0 and consolidate.

            // C2 (Classic) keeps 20 episodes: demo-following is the goal,

            // more RL episodes erode the demo policy.

            // C4 (Generalization) gets 100 episodes: needs exploration to

            // cover the randomized layout state space.

            let d = cell.tabular_demos();

            let e = cell.tabular_episodes();

            (d, e, tabular_eps(TABULAR_EPS))
        }
    };

    if risen_learning_classic {
        env.config.camp_knowledge = CampKnowledge::InVisionOnly;

        env.config.conflict_order = ConflictOrder::RandomSeeded;

        // C2 Full+Classic: keep layout fixed (randomize_layout=false) so demo

        // layouts don't match the fixed exam layout.
    }

    // The GPU spec names seal I/O as suspect no. 2 for C3/C4's runtime, and says it
    // has to be MEASURED rather than guessed. Four phases, four numbers; it touches
    // neither the RNG nor a decision, and it does nothing at all when the variable
    // is absent.
    let timing = gatherelay::hatch::flag("GATHER_TIMING");
    let t_start = std::time::Instant::now();

    if cell.uses_reactive_tutor() {
        let n_demos = demos;

        for d in 0..n_demos {
            let mut tutor = RelayTutor::for_world(config.near_value, config.far_value);

            let s = team.run_imposed(&mut env, |s| tutor.action(s.id, s.tutor_obs, s.max_fatigue));

            if d < 5 && model == Model::RisenLearning {
                eprintln!(
                    "  [demo {d}] near={} far={} relayed={} harvests={} drops={} pickups={} relays={}",
                    s.banked_near,
                    s.banked_far,
                    s.banked_far_relayed,
                    s.harvests,
                    s.drops,
                    s.pickups,
                    s.relays
                );
            }
        }
    } else {
        let plan = if config.max_cycles > 0 {
            leapfrog_plan_multi(far_x, (config.max_cycles / 2) as usize)
        } else {
            leapfrog_plan(far_x)
        };

        for _ in 0..demos {
            let _ = team.run_scripted(&mut env, &plan);
        }
    }

    if model == Model::RisenLearning {
        let caps: usize = (0..n_agents).map(|id| team.capacity_count(id)).sum();

        let (por, tot) = (0..n_agents)
            .map(|id| team.porrected_rate(id))
            .fold((0u64, 0u64), |(a, b), (c, d)| (a + c, b + d));

        eprintln!(
            "  [Risen Learning diag] post-demos: capacities={caps} porrected={:.1}%",
            if tot == 0 {
                0.0
            } else {
                por as f32 * 100.0 / tot as f32
            }
        );
    }

    let t_demos = t_start.elapsed();

    let mut eps = eps0;

    team.set_epsilon(eps);

    for _ep in 0..episodes {
        let _ = team.run_episode(&mut env, false);

        eps = (eps * 0.97).max(0.05);

        team.set_epsilon(eps);
    }

    let t_train = t_start.elapsed() - t_demos;

    team.set_epsilon(0.0);

    if model == Model::RisenLearning {
        let caps: usize = (0..n_agents).map(|id| team.capacity_count(id)).sum();

        let (por, tot) = (0..n_agents)
            .map(|id| team.porrected_rate(id))
            .fold((0u64, 0u64), |(a, b), (c, d)| (a + c, b + d));

        let (hits, misses) = (0..n_agents)
            .map(|id| team.greedy_key_stats(id))
            .fold((0u64, 0u64), |(a, b), (c, d)| (a + c, b + d));

        // `hits + misses == 0` returned `0.0` — exactly what "no key was known"
        // prints. *Nothing recognised* and *nothing counted* came out under the
        // same figure, and the second is an arm that never took place.
        let seen = hits + misses;
        let known = if seen == 0 {
            f32::NAN
        } else {
            hits as f32 * 100.0 / seen as f32
        };
        let known_txt = if seen == 0 {
            "NO DECISION COUNTED".to_string()
        } else {
            format!("{known:.1}% ({hits}/{seen})")
        };

        eprintln!(
            "  [Risen Learning diag] post-train: capacities={caps} porrected={:.1}% greedy-known={known_txt}",
            if tot == 0 {
                0.0
            } else {
                por as f32 * 100.0 / tot as f32
            }
        );
    }

    let t_before_exam = t_start.elapsed();
    let (score, reach) = exam_iql(&mut team, &mut env, trace, &config);

    if record_replay {
        let mut frames = record_greedy_iql(&mut team, &mut env, seed);
        stamp_exam(&mut frames, score);
        save_replay(model, cell, seed, &frames, None);
    }

    if gatherelay::hatch::flag("GATHER_TRONCATURE") {
        let (truncated, total) = team.truncation();
        if total == 0 {
            eprintln!("  [truncation] NO EPISODE COUNTED — nothing to conclude");
        } else {
            eprintln!(
                "  [truncation] {truncated}/{total} ({:.1} %) — episodes ended on the CLOCK, not by the world",
                truncated as f64 * 100.0 / total as f64
            );
        }
    }
    if timing {
        let t_exam = t_start.elapsed() - t_before_exam;
        eprintln!(
            "  [timing] demos={:.2}s training={:.2}s exam={:.2}s total={:.2}s  ({demos} demos, {episodes} episodes)",
            t_demos.as_secs_f64(),
            t_train.as_secs_f64(),
            t_exam.as_secs_f64(),
            t_start.elapsed().as_secs_f64(),
        );
    }

    if model == Model::RisenLearning {
        let (subs, dec) = team.substitution_rate();
        eprintln!(
            "  [Risen Learning illegal elections] {subs}/{dec} ({:.2}%) — elected outside the legal set, let through: the world treats them as no-ops",
            if dec == 0 {
                0.0
            } else {
                subs as f32 * 100.0 / dec as f32
            }
        );
    }

    let reports: Vec<String> = (0..config.n_agents)
        .filter_map(|id| team.report_json(id))
        .collect();

    (score, reach, reports)
}

/// The suffix of the MAPPO arm's replay file: none for the native arm, the
/// `Shown(RisenLearning)` slug when a factory supplied the demonstrator.
pub(crate) fn mappo_replay_suffix(assisted: bool) -> Option<&'static str> {
    use super::taught::{Assist, Demonstrator};
    assisted.then(|| Assist::Shown(Demonstrator::RisenLearning).slug())
}

/// The number of episodes travels with the figures: *a figure without its
/// denominator is not published*, and a sum over fifty has one.
pub(crate) fn stamp_exam(frames: &mut [serde_json::Value], score: Score) {
    let (near, far, far_relayed) = score;
    if let Some(header) = frames.first_mut() {
        header["exam"] = serde_json::json!({
            "near": near, "far": far, "far_relayed": far_relayed,
            "episodes": crate::bench::exam_episodes(),
        });
    }
}

/// *A witness that does not play exactly the same preamble as the arm is not a
/// witness: the comparison then carries two terms of difference.*
pub(crate) struct E1 {
    pub(crate) cycles: Option<usize>,
    pub(crate) epochs_per_sample: bool,
    pub(crate) trace: bool,
    pub(crate) observable: bool,
}

impl E1 {
    /// The three switches, **read once**, all off by default — the published
    /// regime does not move by a figure without them.
    pub(crate) fn from_env() -> Self {
        Self {
            cycles: gatherelay::hatch::number_opt("GATHER_E1_CYCLES"),
            epochs_per_sample: gatherelay::hatch::flag("GATHER_E1_EPOCHS_PER_SAMPLE"),
            trace: gatherelay::hatch::flag("GATHER_E1_TRACE"),
            observable: !gatherelay::hatch::value("GATHER_E1_PLAN", &["observable"]).is_empty(),
        }
    }
}

/// What the demonstrations banked — three columns, never one (see the mute-master
/// note below: `demo_far` alone cannot tell "banked nothing" from "banked the near
/// refuge and never the far relay").
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct DemoTally {
    pub(crate) far: u32,
    pub(crate) near: u32,
    pub(crate) relays: u32,
}

/// The NATIVE demonstrations — the branch the witness and the taught arm share.
pub(crate) fn native_demos(
    cell: Cell,
    config: &gatherelay::envs::gatherelay::GatherelayConfig,
    e1: &E1,
    env: &mut Gatherelay,
    team: &MappoStrongTeam,
    bc_all: &mut Vec<(Vec<f32>, usize, f32, Vec<usize>)>,
) -> (DemoTally, Option<Vec<HashMap<usize, usize>>>) {
    let far_x = config.far_tree.0;
    let mut tally = DemoTally::default();

    if cell.uses_reactive_tutor() {
        // Every reset REDRAWS the trees: a frozen action sequence would be replayed
        // onto another world. The tutor answers on the tick being played.
        for _ in 0..MAPPO_DEMOS {
            let mut tutor = RelayTutor::for_world(config.near_value, config.far_value);
            let s = team.collect_imposed_stats(
                env,
                |id, omniscient, _honest, mf, _legal| tutor.action(id, omniscient, mf),
                bc_all,
                1.0,
            );
            tally.far += s.banked_far;
            tally.near += s.banked_near;
            tally.relays += s.relays;
        }
        return (tally, None);
    }

    let cycles = e1.cycles.unwrap_or((config.max_cycles / 2) as usize);
    let plan = match (config.max_cycles > 0, e1.observable) {
        (true, false) => leapfrog_plan_multi(far_x, cycles),
        (true, true) => crate::demo::leapfrog_plan_multi_observable(far_x, cycles),
        (false, false) => leapfrog_plan(far_x),
        (false, true) => crate::demo::leapfrog_plan_observable(far_x),
    };
    if e1.cycles.is_some() || e1.observable {
        eprintln!(
            "  [E1] leapfrog plan: {cycles} cycles, {} ticks{} (published regime: {} cycles, t=5 ambiguous)",
            plan.len(),
            if e1.observable {
                ", OBSERVABLE variant"
            } else {
                ""
            },
            config.max_cycles / 2
        );
    }
    for _ in 0..MAPPO_DEMOS {
        let s = team.collect_scripted_stats(env, &plan, bc_all, 1.0);
        tally.far += s.banked_far;
        tally.near += s.banked_near;
        tally.relays += s.relays;
    }
    (tally, Some(plan))
}

/// One site, because the arm that hard-coded `100` here is the defect D9 names.
pub(crate) fn bc_epochs_for(e1: &E1, samples: usize) -> usize {
    if e1.epochs_per_sample && samples > 0 {
        let e = (100usize * 120_000).div_ceil(samples).max(1);
        eprintln!(
            "  [E1] BC epochs {e} (published regime: 100) — {samples} samples, \
             gradient steps matched to a 120 000-sample corpus"
        );
        e
    } else {
        100
    }
}

fn mappo_teacher_scratch(cell: Cell, seed: u64) -> String {
    std::env::temp_dir()
        .join(format!(
            "gatherelay-mappo-teacher-{}-{}-{}-{}",
            cell.preset_slug(),
            cell.scenario_slug(),
            seed,
            std::process::id()
        ))
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn run_mappo(
    cell: Cell,
    seed: u64,
    record_replay: bool,
    trace: bool,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> (Score, Reach) {
    let config = cell.config();

    let mut env = Gatherelay::new(config.clone());

    env.reset(Some(seed));

    let mut team = MappoStrongTeam::new(&env, seed);

    let timing = gatherelay::hatch::flag("GATHER_TIMING");
    let t_start = std::time::Instant::now();

    let e1 = E1::from_env();
    let mut scripted_plan: Option<Vec<HashMap<usize, usize>>> = None;

    // BC: batch collect all demos, then train once to avoid catastrophic forgetting.

    let mut bc_all: Vec<(Vec<f32>, usize, f32, Vec<usize>)> = Vec::new();

    // `demo_far` alone cannot tell "banked nothing at all" from "banked the near
    // refuge and never the far relay", and those two call for opposite readings:
    // the first says the teacher is mute, the second says it is teaching the
    // WRONG gesture. the first reading was published for an hour
    // where the second was true.
    let mut demo_far = 0u32;
    let mut demo_near = 0u32;
    let mut demo_relays = 0u32;

    // The teacher runs GREEDY (ε=0): it shows what it DOES, not what it
    // explores. MAPPO explores on its own during PPO.
    //
    // ```text
    // C1, C2   fixed layout       a plan replays onto the geometry it was captured on
    // C3-C5    randomize_layout   every reset REDRAWS the trees
    // ```
    //
    // `capture_plan` opens with `env.reset(None)`: it plays ONE episode, records
    // the actions tick by tick, and that sequence is then replayed into a FRESH
    // episode. Under a resampled layout the plan is captured on one world and
    // replayed on ANOTHER — a frozen action sequence against redrawn trees is
    // not a demonstration, it is noise, and MAPPO cloned 300 episodes of it.
    //
    // A later seed-11 diagnostic (adab350) changed the scripted departure at
    // tick 5. The observable plan yielded far 7700 on C1 and 2350 on C2.
    // The lines below cannot isolate a learned teacher advantage. See
    // docs/RESEARCH.md#two-ticks-at-camp. D1 retains the original script.
    //
    // **Measured before the fix** (seed 11, one arm each, reproduced twice):
    //
    // ```text
    // C1 + Risen Learning   far 0 -> 7700   fixed layout, the plan lands
    // C2 + Risen Learning   far 0 -> 1200   fixed layout, the plan lands
    // C3 + Risen Learning   far 308 -> 0    resampled — and `near` fell to 0 as well
    // ```
    if let Some(f) = external {
        let village_dir = mappo_teacher_scratch(cell, seed);
        let _ = std::fs::remove_dir_all(&village_dir);
        let mut teacher = village_teacher_with(cell, teacher_seed(seed), &village_dir, Some(f));
        let reactive = cell.uses_reactive_tutor();
        eprintln!(
            "  [BC] Risen Learning teacher: demonstrations from a learned expert ({})",
            if reactive {
                "LIVE, per tick"
            } else {
                "captured plan"
            }
        );
        for _ in 0..MAPPO_DEMOS {
            let s = if reactive {
                // The teacher reads the observation of the tick being played.
                // `max_fatigue` is the scripted tutors' third argument and means
                // nothing to a learned one — it decides from what it sees.
                team.collect_imposed_stats(
                    &mut env,
                    |id, _omniscient, honest, _mf, legal| teacher.greedy_of_seat(id, honest, legal),
                    &mut bc_all,
                    1.0,
                )
            } else {
                let plan = teacher.capture_plan(&mut env);
                team.collect_scripted_stats(&mut env, &plan, &mut bc_all, 1.0)
            };
            demo_far += s.banked_far;
            demo_near += s.banked_near;
            demo_relays += s.relays;
        }
        let _ = std::fs::remove_dir_all(&village_dir);
    } else {
        let (tally, plan) = native_demos(cell, &config, &e1, &mut env, &team, &mut bc_all);
        demo_far += tally.far;
        demo_near += tally.near;
        demo_relays += tally.relays;
        scripted_plan = plan;
    }

    let t_demos = t_start.elapsed();

    eprintln!(
        "  [BC] collected {} samples from {} demos · demo_near={demo_near} \
         demo_far={demo_far} demo_relays={demo_relays}",
        bc_all.len(),
        MAPPO_DEMOS,
    );

    // A demonstrator that banks nothing has demonstrated nothing. Whatever the
    // student scores afterwards measures the teacher's silence, not teaching —
    // and a `far = 0` written that way is indistinguishable from "the channel
    // does not carry".
    if demo_far == 0 {
        let why = if demo_near == 0 {
            "banked NOTHING — it is mute"
        } else {
            "banked the NEAR refuge and never the far relay — it is showing the \
             wrong gesture, faithfully"
        };
        eprintln!(
            "  [BC] MUTE MASTER — over {} demos the demonstrator {why}. \
             Any far this arm reports measures what the teacher could show, not \
             teaching. This is not a result.",
            MAPPO_DEMOS
        );
    }

    // BC contradiction diagnostic: quantize actor inputs (round to 2 decimals),
    // group by quantized key, count how many keys map to >1 distinct action.
    // Under Brume + randomize_layout, the same relative observation can require
    // different actions across layouts — a feedforward network cannot learn this.
    {
        let mut bc_map: HashMap<String, HashSet<usize>> = HashMap::new();
        for (input, action, _, _) in &bc_all {
            let key: String = input
                .iter()
                .map(|v| format!("{:.2}", v))
                .collect::<Vec<_>>()
                .join(",");
            bc_map.entry(key).or_default().insert(*action);
        }
        let contradictory = bc_map.values().filter(|s| s.len() > 1).count();
        let total_keys = bc_map.len();
        eprintln!(
            "  [BC contradiction] {}/{} keys ({:.1}%) map to multiple actions",
            contradictory,
            total_keys,
            if total_keys > 0 {
                contradictory as f32 * 100.0 / total_keys as f32
            } else {
                0.0
            }
        );
    }

    let bc_epochs = bc_epochs_for(&e1, bc_all.len());
    let _ = super::device::train_bc(&mut team, &bc_all, bc_epochs);

    // Suspect n°1, isolated: 100 epochs over `bc_all`.
    let t_cloning = t_start.elapsed() - t_demos;

    if e1.trace {
        if let Some(plan) = &scripted_plan {
            use gatherelay::envs::gatherelay::Action;
            use gatherelay::envs::gatherelay::observation::observe;
            env.reset(None);
            let n = env.n_agents();
            let (mut total, mut differ, mut shown) = (0usize, 0usize, 0usize);
            for (t, actions) in plan.iter().enumerate() {
                if env.terminated() || env.truncated() {
                    break;
                }
                for id in 0..n {
                    let Some(&want) = actions.get(&id) else {
                        continue;
                    };
                    let got = team.greedy_action(&env, id);
                    total += 1;
                    if got != want {
                        differ += 1;
                        if shown < 16 {
                            shown += 1;
                            let o = observe(&env, id);
                            let w = env.config.width.max(1);
                            eprintln!(
                                "  [E1 trace] t={t:3} seat={id} plan={:?} clone={:?} · pos=({},{}) carrying={:?} baskets={:?} mates={:?}",
                                Action::from_index(want),
                                Action::from_index(got),
                                o.position as usize % w,
                                o.position as usize / w,
                                o.carrying,
                                o.visible_baskets,
                                o.visible_teammates
                            );
                        }
                    }
                }
                env.step(actions);
            }
            eprintln!(
                "  [E1 trace] {differ}/{total} decisions contradict the plan along its own trajectory ({shown} shown) — figures below are NOT the published regime's (one extra reset)"
            );
        } else {
            eprintln!(
                "  [E1 trace] no scripted plan on this arm (learned or reactive teacher) — nothing to replay"
            );
        }
    }

    // Post-BC diagnostic: check if BC produced relay before any PPO.

    {
        env.reset(None);

        let (mut near, mut far, mut farr, mut rel) = (0u32, 0u32, 0u32, 0u32);

        for _ in 0..3 {
            let s = team.run_episode(&mut env, true);

            near += s.banked_near;

            far += s.banked_far;

            farr += s.banked_far_relayed;

            rel += s.relays;
        }

        eprintln!(
            "  [MAPPO post-BC] near={} far={} relayed={} relays={} (3 exams)",
            near, far, farr, rel
        );
    }

    // PPO episodes: fewer on Classic (avoid eroding BC policy),
    // more on Generalization (explore randomized layout state space).
    let ppo_episodes = if cell.uses_reactive_tutor() {
        MAPPO_PPO_GEN
    } else {
        MAPPO_PPO_CLASSIC
    };

    // Erosion curve: greedy exam during training.

    for ep in 0..ppo_episodes {
        let _ = team.run_episode(&mut env, false);

        if (ep + 1) % 20 == 0 || ep + 1 == ppo_episodes {
            let (mut far, mut farr, mut rel) = (0u32, 0u32, 0u32);

            for _ in 0..3 {
                let s = team.run_episode(&mut env, true);

                far += s.banked_far;

                farr += s.banked_far_relayed;

                rel += s.relays;
            }

            eprintln!(
                "  [MAPPO erosion] ep {}: far={} relayed={} relays={}",
                ep + 1,
                far,
                farr,
                rel
            );
        }
    }

    let t_before_exam = t_start.elapsed();
    let result = exam_mappo(&mut team, &mut env, trace, &config);

    if record_replay {
        save_replay(
            Model::Mappo,
            cell,
            seed,
            &{
                let mut f = record_greedy_mappo(&mut team, &mut env, seed);
                stamp_exam(&mut f, result.0);
                f
            },
            mappo_replay_suffix(external.is_some()),
        );
    }

    if timing {
        let t_ppo = t_before_exam - t_demos - t_cloning;
        let t_exam = t_start.elapsed() - t_before_exam;
        let total = t_start.elapsed().as_secs_f64();
        // The SHARES are printed alongside the durations: the split is what we
        // came for, and a duration alone forces the reader to recompute it.
        let share = |d: f64| {
            if total > 0.0 { d * 100.0 / total } else { 0.0 }
        };
        let (d, c, p, e) = (
            t_demos.as_secs_f64(),
            t_cloning.as_secs_f64(),
            t_ppo.as_secs_f64(),
            t_exam.as_secs_f64(),
        );
        eprintln!(
            "  [timing] demos={:.2}s ({:.1} %) cloning={:.2}s ({:.1} %) ppo={:.2}s ({:.1} %) exam={:.2}s ({:.1} %) total={:.2}s  ({} demos, {} PPO episodes, {} BC samples)",
            d,
            share(d),
            c,
            share(c),
            p,
            share(p),
            e,
            share(e),
            total,
            MAPPO_DEMOS,
            ppo_episodes,
            bc_all.len(),
        );
    }

    result
}

pub(crate) fn run_model(
    model: Model,
    cell: Cell,
    seed: u64,
    record_replay: bool,
    trace: bool,
) -> (Score, Reach) {
    match model {
        Model::Mappo => run_mappo(cell, seed, record_replay, trace, None),

        // `Model::External` is only filled by an `ExternalFactory`. Without one,
        // `run_iql` would build `IqlTeam::new(.., LearnerKind::External, ..)` and
        // **would panic** — "seat asks for an external learner and none was
        // supplied". That is a panic inside a matrix loop: it would carry off the
        // thirty other arms with it.
        m if !m.has_an_occupant() => ((0, 0, 0), Reach::default()),

        _ => run_iql(model, cell, seed, record_replay, trace),
    }
}

pub(crate) fn run_model_reported_with(
    model: Model,
    cell: Cell,
    seed: u64,
    external: Option<&crate::drivers::iql::ExternalFactory>,
) -> (Score, Reach, Vec<String>) {
    match model {
        Model::Mappo => {
            let (s, r) = run_mappo(cell, seed, false, false, external);
            (s, r, Vec::new())
        }
        _ => run_iql_reported(model, cell, seed, false, false, external),
    }
}
