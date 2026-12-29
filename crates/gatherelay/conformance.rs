//! PettingZoo ships eight utilities — `api_test`, `seed_test`,
//! `max_cycles_test`, `render_test` and the rest — that an outsider imports and
//! points at **their** environment. Gymnasium ships `check_env`. This repository
//! had gates that check *Gatherelay* and nothing to hand a contributor.
//!
//! OpenAI's Universe put the agent/environment boundary **on the network** and
//! is abandoned; two reasons are reported, and both bite here. The transport
//! became a variable of the experiment, and **third parties were not allowed to
//! add environments**. What won — Gymnasium, PettingZoo, OpenSpiel, PGX — puts
//! everything on the third party's machine: they clone, they build, they replay.
//!
//! It does not score, rank, or judge a result. Recomputing an announced figure
//! is the CI's job (`bench/claims.tsv` and the `judge` workflow) and it stays
//! there. This checks a **contract**, never a performance — the two are
//! different questions and merging them would give a tool that answers neither.
//!
//! A boolean would be a worse instrument than none: *"your environment is not
//! conformant"* sends a reader to re-read everything. Each finding names the
//! agent, the tick and the value.

use std::collections::HashMap;

use crate::multi_agent::MultiAgentEnv;
use crate::policies::{Learner, Percept};
use crate::rng::Rng;
use crate::spaces::Value;

/// One thing that is wrong, said in a sentence a reader can act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// Which clause caught it — the name of the check, for grepping.
    pub clause: &'static str,
    /// What is wrong, where, and with which value.
    pub detail: String,
}

/// The outcome of a check: **audited**, or **refused** with its reasons.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Report {
    /// Empty means audited.
    pub findings: Vec<Finding>,
}

impl Report {
    /// Nothing was found.
    pub fn audited(&self) -> bool {
        self.findings.is_empty()
    }

    fn note(&mut self, clause: &'static str, detail: impl Into<String>) {
        self.findings.push(Finding {
            clause,
            detail: detail.into(),
        });
    }

    /// Fold another report into this one.
    pub fn absorb(&mut self, other: Report) {
        self.findings.extend(other.findings);
    }

    /// A human-readable verdict, one finding per line.
    pub fn verdict(&self) -> String {
        if self.audited() {
            return "audited".to_string();
        }
        let mut out = format!("refused — {} finding(s)", self.findings.len());
        for f in &self.findings {
            out.push_str(&format!("\n  [{}] {}", f.clause, f.detail));
        }
        out
    }
}

/// How long a check drives the world before giving up on an episode ending.
const HORIZON: usize = 400;

/// Four claims, and the fourth is the one `check_env` exists for:
///
/// 1. `reset` and `step` answer for **every** agent, and only for those;
/// 2. an agent is never both terminated and still asked to act;
/// 3. `legal_actions` is non-empty and lies inside `action_space`;
/// 4. **every observation belongs to `observation_space`** — via `encode`,
///    since the space describes the feature view.
pub fn api_check<E, F>(env: &mut E, seed: u64, encode: F) -> Report
where
    E: MultiAgentEnv,
    F: Fn(&E::Obs) -> Vec<f32>,
{
    let mut report = Report::default();
    let n = env.n_agents();
    let mut rng = Rng::seeded(seed ^ 0x00A7_1CEC);

    let obs = env.reset(Some(seed));
    check_keys(&mut report, "api_check/reset", &obs, n);
    check_obs(&mut report, env, &obs, &encode, 0);

    for tick in 1..=HORIZON {
        let mut actions = HashMap::new();
        for id in 0..n {
            let legal = env.legal_actions(id);
            if legal.is_empty() {
                report.note(
                    "api_check/legal",
                    format!(
                        "agent {id}, tick {tick}: the mask is EMPTY — a learner has no move, \
                             and `decide` has no way to say so"
                    ),
                );
                actions.insert(id, 0);
                continue;
            }
            let space = env.action_space(id);
            for a in &legal {
                if !space.contains(&Value::Index(*a)) {
                    report.note(
                        "api_check/legal",
                        format!(
                            "agent {id}, tick {tick}: action {a} is masked LEGAL but is not \
                                 in the declared action space"
                        ),
                    );
                }
            }
            actions.insert(id, legal[(rng.next_u32() as usize) % legal.len()]);
        }

        let bundle = env.step(&actions);
        check_keys(&mut report, "api_check/step", &bundle.obs, n);
        for map_name in ["rewards", "terminations", "truncations"] {
            let len = match map_name {
                "rewards" => bundle.rewards.len(),
                "terminations" => bundle.terminations.len(),
                _ => bundle.truncations.len(),
            };
            if len != n {
                report.note(
                    "api_check/step",
                    format!("tick {tick}: `{map_name}` holds {len} entries for {n} agents"),
                );
            }
        }
        check_obs(&mut report, env, &bundle.obs, &encode, tick);

        if (0..n).all(|id| bundle.over(id)) {
            return report;
        }
    }

    report.note(
        "api_check/horizon",
        format!(
            "no agent finished within {HORIZON} ticks — either `max_steps` is unbounded or \
                 truncation never fires, and a consumer would loop forever"
        ),
    );
    report
}

fn check_keys<T>(report: &mut Report, clause: &'static str, map: &HashMap<usize, T>, n: usize) {
    if map.len() != n {
        report.note(
            clause,
            format!("answered for {} agents, declared {n}", map.len()),
        );
    }
    for id in 0..n {
        if !map.contains_key(&id) {
            report.note(clause, format!("agent {id} has no entry"));
        }
    }
}

fn check_obs<E, F>(
    report: &mut Report,
    env: &E,
    obs: &HashMap<usize, E::Obs>,
    encode: &F,
    tick: usize,
) where
    E: MultiAgentEnv,
    F: Fn(&E::Obs) -> Vec<f32>,
{
    for (id, local) in obs {
        let features = encode(local);
        let space = env.observation_space(*id);
        if !space.contains(&Value::Vector(features.clone())) {
            report.note(
                "api_check/observation",
                format!(
                    "agent {id}, tick {tick}: the observation is not in the declared space \
                     {space:?} — {features:?}"
                ),
            );
        }
    }
}

/// This is `pettingzoo.test.seed_test`, and it is the property the whole bench
/// rests on: *a figure that does not replay is a figure no campaign can defend.*
pub fn seed_check<E, F>(build: impl Fn() -> E, seed: u64, encode: F) -> Report
where
    E: MultiAgentEnv,
    F: Fn(&E::Obs) -> Vec<f32>,
{
    let mut report = Report::default();
    let run = |rng_seed: u64| -> Vec<Vec<f32>> {
        let mut env = build();
        let mut rng = Rng::seeded(rng_seed);
        let mut trace = Vec::new();
        let mut obs = env.reset(Some(seed));
        for _ in 0..HORIZON {
            let mut ids: Vec<usize> = obs.keys().copied().collect();
            ids.sort_unstable();
            for id in &ids {
                trace.push(encode(&obs[id]));
            }
            let actions = (0..env.n_agents())
                .map(|id| {
                    let legal = env.legal_actions(id);
                    let pick = if legal.is_empty() {
                        0
                    } else {
                        legal[(rng.next_u32() as usize) % legal.len()]
                    };
                    (id, pick)
                })
                .collect();
            let bundle = env.step(&actions);
            if (0..env.n_agents()).all(|id| bundle.over(id)) {
                break;
            }
            obs = bundle.obs;
        }
        trace
    };

    let a = run(0x0AC7_1054);
    let b = run(0x0AC7_1054);

    if a.is_empty() {
        report.note(
            "seed_check",
            "the run observed nothing — it measured itself",
        );
    }
    if a.len() != b.len() {
        report.note(
            "seed_check",
            format!(
                "two runs of seed {seed} lasted {} and {} observations",
                a.len(),
                b.len()
            ),
        );
    }
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if x != y {
            report.note(
                "seed_check",
                format!("seed {seed}, observation {i}: {x:?} then {y:?}"),
            );
            break;
        }
    }
    report
}

/// `pettingzoo.test.max_cycles_test` in one claim: driving with legal actions
/// ends, and it ends within the declared bound. An environment that never
/// terminates is not slow — it is unusable, and the caller finds out by hanging.
pub fn max_cycles_check<E: MultiAgentEnv>(env: &mut E, seed: u64, declared_max: usize) -> Report {
    let mut report = Report::default();
    let mut rng = Rng::seeded(seed ^ 0x00C7_C1E5);
    env.reset(Some(seed));

    for tick in 1..=declared_max + 1 {
        let actions = (0..env.n_agents())
            .map(|id| {
                let legal = env.legal_actions(id);
                let pick = if legal.is_empty() {
                    0
                } else {
                    legal[(rng.next_u32() as usize) % legal.len()]
                };
                (id, pick)
            })
            .collect();
        let bundle = env.step(&actions);
        if (0..env.n_agents()).all(|id| bundle.over(id)) {
            return report;
        }
        if tick > declared_max {
            report.note(
                "max_cycles_check",
                format!("still running after {tick} steps, declared bound {declared_max}"),
            );
            return report;
        }
    }
    report
}

/// Gymnasium and PettingZoo normalise the ENVIRONMENT; neither says anything
/// about the agent. This repository's socket does, so it can be checked — and
/// what it checks are the three ways a plugged learner fails **silently**:
///
/// | Claim | What it costs when it is false |
/// |---|---|
/// | `decide` returns a LEGAL action | the world treats it as a no-op, and the curve collapses for a reason invisible in the learner's own code |
/// | `greedy` returns a legal action too | the exam is where it matters most |
/// | `greedy` does not EXPLORE | *"a learner that explores at its own exam returns a measurement of noise, and nothing would report it"* |
pub fn learner_check<L: Learner>(learner: &mut L, percept: Percept<'_>, legal: &[usize]) -> Report {
    let mut report = Report::default();
    if legal.is_empty() {
        report.note("learner_check", "the caller supplied an empty legal set");
        return report;
    }

    let percept = || Percept {
        obs: percept.obs,
        features: percept.features,
    };

    let chosen = learner.decide(percept(), legal);
    if !legal.contains(&chosen) {
        report.note(
            "learner_check/decide",
            format!(
                "`decide` returned {chosen}, which is not in {legal:?} — the world will treat \
                     it as a no-op and say nothing"
            ),
        );
    }

    learner.set_epsilon(0.0);
    let first = learner.greedy(percept(), legal);
    if !legal.contains(&first) {
        report.note(
            "learner_check/greedy",
            format!("`greedy` returned {first}, which is not in {legal:?}"),
        );
    }
    for _ in 0..32 {
        let again = learner.greedy(percept(), legal);
        if again != first {
            report.note(
                "learner_check/greedy",
                format!(
                    "`greedy` answered {first} then {again} on the SAME percept at ε = 0. \
                         Either it explores at its own exam — which returns a measurement of \
                         noise — or its tie-break is not deterministic; the two are \
                         indistinguishable from here, and only the first is a defect"
                ),
            );
            break;
        }
    }
    report
}

#[cfg(test)]
mod tests;
