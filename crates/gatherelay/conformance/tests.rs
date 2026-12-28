use super::*;
use crate::envs::gatherelay::observation::{LocalObservation, encode_features};
use crate::envs::gatherelay::{EncodeCtx, Gatherelay, GatherelayConfig, Preset};
use crate::multi_agent::{AgentId, StepBundle};
use crate::spaces::Space;

fn config() -> GatherelayConfig {
    GatherelayConfig::preset(Preset::Small)
}

// ── The real world: the positive control ────────────────────────────────────

#[test]
fn the_shipped_world_is_audited() {
    let cfg = config();
    let ctx = EncodeCtx::from_config(&cfg);
    let mut env = Gatherelay::new(cfg);
    let report = api_check(&mut env, 11, |o| encode_features(o, &ctx));
    assert!(report.audited(), "{}", report.verdict());
}

#[test]
fn the_shipped_world_replays_from_its_seed() {
    let ctx = EncodeCtx::from_config(&config());
    let report = seed_check(
        || Gatherelay::new(config()),
        11,
        |o| encode_features(o, &ctx),
    );
    assert!(report.audited(), "{}", report.verdict());
}

#[test]
fn the_shipped_world_ends_within_its_bound() {
    let mut env = Gatherelay::new(config());
    // `max_steps` is 300 in every preset; the check is given the declared bound
    // rather than reading it, because a third-party world declares its own.
    let report = max_cycles_check(&mut env, 11, 300);
    assert!(report.audited(), "{}", report.verdict());
}

// ── The fabricated offenders ────────────────────────────────────────────────

/// A world that wraps Gatherelay and breaks **one** claim on purpose.
struct Broken {
    inner: Gatherelay,
    fault: Fault,
}

#[derive(Clone, Copy)]
enum Fault {
    /// The mask offers an action the declared space refuses.
    MaskOutsideSpace,
    /// The mask is empty: a learner with no move.
    EmptyMask,
    /// The declared observation space no longer matches the encoder.
    ShapeLies,
    /// One agent is dropped from `step`'s answer.
    ForgetsAnAgent,
}

impl MultiAgentEnv for Broken {
    type Obs = LocalObservation;

    fn reset(&mut self, seed: Option<u64>) -> std::collections::HashMap<AgentId, Self::Obs> {
        self.inner.reset(seed)
    }

    fn step(
        &mut self,
        actions: &std::collections::HashMap<AgentId, usize>,
    ) -> StepBundle<Self::Obs> {
        let mut bundle = self.inner.step(actions);
        if matches!(self.fault, Fault::ForgetsAnAgent) {
            bundle.obs.remove(&1);
            bundle.rewards.remove(&1);
        }
        bundle
    }

    fn get_global_state(&self) -> Vec<f32> {
        self.inner.get_global_state()
    }

    fn n_agents(&self) -> usize {
        self.inner.n_agents()
    }

    fn n_actions(&self) -> usize {
        self.inner.n_actions()
    }

    fn observation_space(&self, agent: AgentId) -> Space {
        match self.fault {
            // One dimension short: exactly what happens when an encoder gains an
            // axis and its declaration does not.
            Fault::ShapeLies => Space::interval(-1.0, 32.0, 21),
            _ => self.inner.observation_space(agent),
        }
    }

    fn legal_actions(&self, agent: AgentId) -> Vec<usize> {
        match self.fault {
            Fault::MaskOutsideSpace => vec![self.inner.n_actions() + 3],
            Fault::EmptyMask => Vec::new(),
            _ => self.inner.legal_actions(agent),
        }
    }

    fn record_frame(&self) -> serde_json::Value {
        self.inner.record_frame()
    }
}

fn broken(fault: Fault) -> Broken {
    Broken {
        inner: Gatherelay::new(config()),
        fault,
    }
}

fn refuse(fault: Fault, clause: &str) {
    let ctx = EncodeCtx::from_config(&config());
    let mut env = broken(fault);
    let report = api_check(&mut env, 11, |o| encode_features(o, &ctx));
    assert!(
        !report.audited(),
        "the fabricated offender was AUDITED — the clause is wired to nothing"
    );
    assert!(
        report.findings.iter().any(|f| f.clause == clause),
        "expected a finding from `{clause}`, got:\n{}",
        report.verdict()
    );
}

#[test]
fn a_mask_offering_an_action_outside_the_space_is_refused() {
    refuse(Fault::MaskOutsideSpace, "api_check/legal");
}

#[test]
fn an_empty_mask_is_refused() {
    refuse(Fault::EmptyMask, "api_check/legal");
}

#[test]
fn an_observation_space_that_lies_about_its_shape_is_refused() {
    refuse(Fault::ShapeLies, "api_check/observation");
}

#[test]
fn a_step_that_forgets_an_agent_is_refused() {
    refuse(Fault::ForgetsAnAgent, "api_check/step");
}

// ── The learner side — the check nobody else ships ──────────────────────────

/// A learner that ignores the mask. It compiles, it runs, and the world turns
/// its choice into a no-op without a word — which is the whole point.
struct Illegal;

impl Learner for Illegal {
    fn decide(&mut self, _p: Percept<'_>, _legal: &[usize]) -> usize {
        999
    }
    fn greedy(&mut self, _p: Percept<'_>, _legal: &[usize]) -> usize {
        999
    }
    fn observe(
        &mut self,
        _p: Percept<'_>,
        _action: usize,
        _reward: f32,
        _next: Percept<'_>,
        _done: bool,
    ) {
    }
}

/// A learner that keeps exploring at its own exam — the defect `greedy` exists
/// to prevent, made visible.
struct ExploresAtTheExam {
    n: usize,
}

impl Learner for ExploresAtTheExam {
    fn decide(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
        legal[0]
    }
    fn greedy(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
        self.n += 1;
        legal[self.n % legal.len()]
    }
    fn observe(
        &mut self,
        _p: Percept<'_>,
        _action: usize,
        _reward: f32,
        _next: Percept<'_>,
        _done: bool,
    ) {
    }
}

/// A learner that is fine.
struct Honest;

impl Learner for Honest {
    fn decide(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
        legal[0]
    }
    fn greedy(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
        legal[0]
    }
    fn observe(
        &mut self,
        _p: Percept<'_>,
        _action: usize,
        _reward: f32,
        _next: Percept<'_>,
        _done: bool,
    ) {
    }
}

fn an_instant() -> (LocalObservation, Vec<f32>) {
    let cfg = config();
    let ctx = EncodeCtx::from_config(&cfg);
    let mut env = Gatherelay::new(cfg);
    let obs = env.reset(Some(11));
    let local = obs[&0].clone();
    let features = encode_features(&local, &ctx);
    (local, features)
}

#[test]
fn a_learner_that_ignores_the_mask_is_refused() {
    let (obs, features) = an_instant();
    let percept = Percept {
        obs: &obs,
        features: &features,
    };
    let report = learner_check(&mut Illegal, percept, &[0, 1, 2]);
    assert!(!report.audited());
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.clause == "learner_check/decide")
    );
}

#[test]
fn a_learner_that_explores_at_its_own_exam_is_refused() {
    let (obs, features) = an_instant();
    let percept = Percept {
        obs: &obs,
        features: &features,
    };
    let report = learner_check(&mut ExploresAtTheExam { n: 0 }, percept, &[0, 1, 2]);
    assert!(!report.audited());
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.clause == "learner_check/greedy")
    );
}

#[test]
fn an_honest_learner_is_audited() {
    let (obs, features) = an_instant();
    let percept = Percept {
        obs: &obs,
        features: &features,
    };
    let report = learner_check(&mut Honest, percept, &[0, 1, 2]);
    assert!(report.audited(), "{}", report.verdict());
}

#[test]
fn a_refusal_names_its_clause_and_its_value() {
    let (obs, features) = an_instant();
    let percept = Percept {
        obs: &obs,
        features: &features,
    };
    let report = learner_check(&mut Illegal, percept, &[0, 1, 2]);
    let verdict = report.verdict();
    assert!(verdict.starts_with("refused"));
    assert!(
        verdict.contains("999"),
        "the offending value is missing: {verdict}"
    );
    assert_eq!(Report::default().verdict(), "audited");
}
