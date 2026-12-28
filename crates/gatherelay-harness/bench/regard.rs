//! This is `p06_mc_tutrice_distillation` transposed from CartPole to the
//! cooperative world, and it measures the ONE direction both repositories
//! demonstrate as functional.
//!
//! # The three arms, and why the third one exists
//!
//! ```text
//! ① SARSA seul     the master, alone          — its published reference is 2250 on C2
//! ② Risen Learning seul      the pupil, alone           — SAME demonstration count, scripted tutor
//! ③ Risen Learning ← SARSA   the pupil, having watched  — SAME count, SARSA's hand instead
//! ```
//!
//! # Reading grid — `p06`'s, fixed before the numbers, with one branch added
//!
//! ```text
//! ③ ≈ ①    the pupil absorbed a non-human master to its level
//! ③ >  ①    distillation / transfer — the strongest claim in the repo
//! ③ ≈ ②    IT LEARNT NOTHING BY WATCHING — the level was already its own
//! ③ << ①    the imposition did not transmit here
//! ```
//!
//! **The criterion is the MEDIAN, and it alone** (the form `p07` published:
//! *median 133 > 118*). `exceed` — how many seeds beat their master — is
//! reported beside it and never decides. `p08` warns why: *"exceeds the master
//! in median but with high variance — some seeds fall under their master"*.
//!
//! # The order of reading, and it does not reorder
//!
//! ```text
//! ① did the master SHOW?          what SARSA relays WHILE DEMONSTRATING
//! ② is the master IN FORM?        its median against its published 2250
//! ③ where does the pupil stand?   Risen Learning alone, same world, same demo count
//! ④ only then the result          the median of ③ against ① AND against ②
//! ```
//!
//! *A master at half its published form invalidates the claim whatever the
//! pupil scores — `p06` declared that control in its seed list ("so the MC arm
//! reproduces its 231 reference") and `p07` recorded a master at 118 without
//! reading it.*

use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig};
use gatherelay::multi_agent::MultiAgentEnv;

use super::cells::Cell;
use super::config::{TABULAR_EPISODES, TABULAR_EPS, tabular_episodes, tabular_eps};
use super::exam::exam_iql;
use crate::demo::{leapfrog_plan, leapfrog_plan_multi};
use crate::drivers::iql::{ExternalFactory, IqlTeam};
use crate::learners::learner::LearnerKind;

/// One arm's numbers: what it banked at the exam, and what it was allowed.
struct ArmResult {
    near: u32,
    far: u32,
    relayed: u32,
    reachable_far: u32,
}

fn median(mut v: Vec<u32>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_unstable();
    v[v.len() / 2] as f64
}

fn plan_for(config: &GatherelayConfig) -> Vec<std::collections::HashMap<usize, usize>> {
    let far_x = config.far_tree.0;
    if config.max_cycles > 0 {
        leapfrog_plan_multi(far_x, (config.max_cycles / 2) as usize)
    } else {
        leapfrog_plan(far_x)
    }
}

/// Returns the trained team; the caller examines it and then freezes it to
/// demonstrate. **No number is chosen here**: the demonstration count comes
/// from `Cell::tabular_demos`, the episodes from `tabular_episodes`.
fn raise_master(cell: Cell, config: &GatherelayConfig, seed: u64) -> IqlTeam {
    let mut team = IqlTeam::new(config, LearnerKind::Sarsa, seed, None);
    let mut env = Gatherelay::new(config.clone());
    env.reset(Some(seed));
    let plan = plan_for(config);
    for _ in 0..cell.tabular_demos() {
        let _ = team.run_scripted(&mut env, &plan);
    }
    team.set_epsilon(tabular_eps(TABULAR_EPS));
    for _ in 0..tabular_episodes(TABULAR_EPISODES) {
        let _ = team.run_episode(&mut env, false);
    }
    team
}

fn exam_of(team: &mut IqlTeam, config: &GatherelayConfig, seed: u64) -> ArmResult {
    let mut env = Gatherelay::new(config.clone());
    env.reset(Some(seed));
    team.set_epsilon(0.0);
    let ((near, far, relayed), reach) = exam_iql(team, &mut env, false, config);
    ArmResult {
        near,
        far,
        relayed,
        reachable_far: reach.far,
    }
}

/// Without a factory, this panics — the caller must supply one.
fn risen_learning_team(
    config: &GatherelayConfig,
    seed: u64,
    external: Option<&ExternalFactory>,
) -> IqlTeam {
    match external {
        Some(f) => IqlTeam::with_external(
            config,
            &vec![LearnerKind::External; config.n_agents],
            seed,
            None,
            f.clone(),
        ),
        None => panic!("run_regard needs an ExternalFactory"),
    }
}

/// It existed only to call `run_regard_with(cell, seed, **None**)` — and that
/// `None` is exactly the case that **panicked** in `risen_learning_team` above. Reproduced
/// from a bare clone: `cargo cooperation --regard --cell C1` returned
/// `EXIT=101`, `panicked at regard.rs:152`.
pub fn run_regard_with(cell: Cell, seed: Option<u64>, external: Option<&ExternalFactory>) {
    let owned: Vec<u64> = match seed {
        Some(s) => vec![s],
        None => super::config::BenchConfig::campaign().seeds,
    };
    let seeds: &[u64] = &owned;
    let config = cell.config();
    println!(
        "\n[REGARD] cell={} · DEFAULT world (no override) · {} demonstrations \
         · seeds {seeds:?}",
        cell.name(),
        cell.demos()
    );
    println!("  Risen Learning WATCHES in a world that is not its native arm's — it trains");
    println!("     no more there, and it is examined there. All three arms share it.");

    let (mut m_far, mut p_far, mut w_far) = (Vec::new(), Vec::new(), Vec::new());
    let mut exceed_master = 0usize;
    let mut exceed_self = 0usize;

    for &seed in seeds {
        let mut master = raise_master(cell, &config, seed);
        let m = exam_of(&mut master, &config, seed);

        let mut peer = IqlTeam::new(&config, LearnerKind::Sarsa, seed, None);
        {
            let mut env = Gatherelay::new(config.clone());
            env.reset(Some(seed));
            let plan = plan_for(&config);
            for _ in 0..cell.demos() {
                let _ = peer.run_scripted(&mut env, &plan);
            }
        }
        let pe = exam_of(&mut peer, &config, seed);

        let mut alone = risen_learning_team(&config, seed, external);
        let mut plan_far = 0u32;
        let mut plan_relayed = 0u32;
        let plan_steps = {
            let mut env = Gatherelay::new(config.clone());
            env.reset(Some(seed));
            let plan = plan_for(&config);
            for _ in 0..cell.demos() {
                let st = alone.run_scripted(&mut env, &plan);
                plan_far += st.banked_far;
                plan_relayed += st.banked_far_relayed;
            }
            plan.len() * cell.demos()
        };
        let p = exam_of(&mut alone, &config, seed);

        let mut rich = risen_learning_team(&config, seed, external);
        {
            let mut env = Gatherelay::new(config.clone());
            env.reset(Some(seed));
            let plan = plan_for(&config);
            for _ in 0..cell.tabular_demos() {
                let _ = rich.run_scripted(&mut env, &plan);
            }
        }
        let ri = exam_of(&mut rich, &config, seed);

        let mut watcher = risen_learning_team(&config, seed, external);
        let mut shown_relayed = 0u32;
        let mut shown_far = 0u32;
        let mut shown_steps = 0usize;
        let mut shown_illegal = 0usize;
        {
            let mut env = Gatherelay::new(config.clone());
            env.reset(Some(seed));
            master.set_epsilon(0.0);
            for _ in 0..cell.demos() {
                let st = watcher.run_imposed(&mut env, |s| {
                    let a = master.greedy_of_seat(s.id, s.obs, s.legal);
                    shown_steps += 1;
                    if !s.legal.is_empty() && !s.legal.contains(&a) {
                        shown_illegal += 1;
                    }
                    a
                });
                shown_relayed += st.banked_far_relayed;
                shown_far += st.banked_far;
            }
        }
        let w = exam_of(&mut watcher, &config, seed);

        let mut replayer = risen_learning_team(&config, seed, external);
        let rec_len;
        let mut rec_far = 0u32;
        let mut rec_relayed = 0u32;
        {
            let mut env = Gatherelay::new(config.clone());
            master.set_epsilon(0.0);
            env.reset(Some(seed));
            let mut recorded: Vec<std::collections::HashMap<usize, usize>> = Vec::new();
            while !env.terminated() && !env.truncated() {
                let mut step = std::collections::HashMap::new();
                for id in 0..config.n_agents {
                    let o = gatherelay::envs::gatherelay::observation::observe(&env, id);
                    let legal = env.available_actions(id);
                    step.insert(id, master.greedy_of_seat(id, &o, &legal));
                }
                let _ = env.step(&step);
                recorded.push(step);
            }
            rec_len = recorded.len();
            let mut env2 = Gatherelay::new(config.clone());
            env2.reset(Some(seed));
            for _ in 0..cell.demos() {
                let st = replayer.run_scripted(&mut env2, &recorded);
                rec_far += st.banked_far;
                rec_relayed += st.banked_far_relayed;
            }
        }
        let r = exam_of(&mut replayer, &config, seed);

        // What the student FORMED, beside what it scored: "it learnt nothing" and
        // "it learnt something that does not govern" return the same score.
        let cap = |t: &IqlTeam| -> String {
            let caps: usize = (0..2).map(|i| t.capacity_count(i)).sum();
            let (por, tot) = (0..2)
                .map(|i| t.porrected_rate(i))
                .fold((0u64, 0u64), |(a, b), (c, d)| (a + c, b + d));
            let pct = if tot == 0 {
                0.0
            } else {
                100.0 * por as f64 / tot as f64
            };
            format!("{caps} cap · porr {pct:.1}%")
        };

        let script_len = plan_for(&config).len();
        let curve = gatherelay::hatch::flag("GATHER_REGARD_COURBE");
        for horizon in [script_len, 260, 270, 280, 290, 300] {
            if !curve || horizon > 300 {
                continue;
            }
            let mut sw = risen_learning_team(&config, seed, external);
            let mut sw_far = 0u32;
            let mut env = Gatherelay::new(config.clone());
            master.set_epsilon(0.0);
            env.reset(Some(seed));
            let mut rec: Vec<std::collections::HashMap<usize, usize>> = Vec::new();
            while !env.terminated() && !env.truncated() && rec.len() < horizon {
                let mut step = std::collections::HashMap::new();
                for id in 0..config.n_agents {
                    let o = gatherelay::envs::gatherelay::observation::observe(&env, id);
                    let legal = env.available_actions(id);
                    step.insert(id, master.greedy_of_seat(id, &o, &legal));
                }
                let _ = env.step(&step);
                rec.push(step);
            }
            let got = rec.len();
            let mut env2 = Gatherelay::new(config.clone());
            env2.reset(Some(seed));
            for _ in 0..cell.demos() {
                let st = sw.run_scripted(&mut env2, &rec);
                sw_far += st.banked_far;
            }
            let e = exam_of(&mut sw, &config, seed);
            println!(
                "  [curve s{seed}] horizon {horizon:>3} (actual {got:>3}) · the plan shows \
                 far={sw_far:>5} => {} · far={}",
                cap(&sw),
                e.far
            );
        }

        let mut shortened = risen_learning_team(&config, seed, external);
        let mut cut_far = 0u32;
        let cut_len;
        {
            let horizon = script_len;
            let mut env = Gatherelay::new(config.clone());
            master.set_epsilon(0.0);
            env.reset(Some(seed));
            let mut recorded: Vec<std::collections::HashMap<usize, usize>> = Vec::new();
            while !env.terminated() && !env.truncated() && recorded.len() < horizon {
                let mut step = std::collections::HashMap::new();
                for id in 0..config.n_agents {
                    let o = gatherelay::envs::gatherelay::observation::observe(&env, id);
                    let legal = env.available_actions(id);
                    step.insert(id, master.greedy_of_seat(id, &o, &legal));
                }
                let _ = env.step(&step);
                recorded.push(step);
            }
            cut_len = recorded.len();
            let mut env2 = Gatherelay::new(config.clone());
            env2.reset(Some(seed));
            for _ in 0..cell.demos() {
                let st = shortened.run_scripted(&mut env2, &recorded);
                cut_far += st.banked_far;
            }
        }
        let c = exam_of(&mut shortened, &config, seed);

        if w.far > m.far {
            exceed_master += 1;
        }
        if w.far > p.far {
            exceed_self += 1;
        }
        m_far.push(m.far);
        p_far.push(p.far);
        w_far.push(w.far);

        let cap = |t: &IqlTeam| -> String {
            let caps: usize = (0..2).map(|i| t.capacity_count(i)).sum();
            let (por, tot) = (0..2)
                .map(|i| t.porrected_rate(i))
                .fold((0u64, 0u64), |(a, b), (c, d)| (a + c, b + d));
            let pct = if tot == 0 {
                0.0
            } else {
                100.0 * por as f64 / tot as f64
            };
            format!("{caps} cap · porr {pct:.1}%")
        };
        println!(
            "  [s{seed}] ① SARSA alone (300 demos+20 ep) near={} far={} (REL {}) · reach {} \
             | ⑥ SARSA at EQUAL BUDGET ({} demos) far={} \
             | ② Risen Learning alone far={} [{}] (the SCRIPT shows far={plan_far} REL {plan_relayed}) \
             | ⑦ Risen Learning at THE MASTER'S BUDGET ({} demos) far={} [{}] \
             | ③ Risen Learning←SARSA(live) far={} [{}] \
             | ④ Risen Learning←plan(SARSA) far={} [{}] (the RECORDED PLAN is {rec_len} ticks and \
             shows far={rec_far} REL {rec_relayed}) \
             | ⑤ Risen Learning←plan(SARSA) CUT at {cut_len} ticks far={} [{}] (shows far={cut_far}) \
             | the master SHOWS far={shown_far} (REL {shown_relayed}) · {} steps/demo \
             against {} for the script · {shown_illegal} illegal ({:.1}%)",
            m.near,
            m.far,
            m.relayed,
            m.reachable_far,
            cell.demos(),
            pe.far,
            p.far,
            cap(&alone),
            cell.tabular_demos(),
            ri.far,
            cap(&rich),
            w.far,
            cap(&watcher),
            r.far,
            cap(&replayer),
            c.far,
            cap(&shortened),
            shown_steps / cell.demos().max(1),
            plan_steps / cell.demos().max(1),
            if shown_steps == 0 {
                0.0
            } else {
                100.0 * shown_illegal as f64 / shown_steps as f64
            }
        );
    }

    let (mm, pm, wm) = (median(m_far), median(p_far), median(w_far));
    println!("\n  ① master alone           median far {mm}");
    println!("  ② student alone          median far {pm}");
    println!("  ③ student having watched median far {wm}");
    println!(
        "  exceed: {exceed_master}/{} seeds above the MASTER · {exceed_self}/{} \
         above THEMSELVES — reported, never decisive",
        seeds.len(),
        seeds.len()
    );
    println!(
        "  => {}",
        if wm > mm && wm > pm {
            "③ ABOVE THE MASTER AND ABOVE ITSELF — the strong claim"
        } else if wm > pm {
            "③ above itself but not the master: it learnt by watching, without reaching"
        } else if wm > mm {
            "③ exceeds the master WITHOUT exceeding what it was worth alone: the gain was its level"
        } else {
            "③ exceeds neither the master nor itself: the imposition did not transmit here"
        }
    );
}
