//! Pluggable learners for the harness.

use gatherelay_learners::policies::baseline::{McAgent, QAgent};

// ── The two protocol dials, mirrored locally ──────────────────────────────

/// Q-key composition — which emergence the bucket key is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyMode {
    /// The composed Topos emergence alone: one context per rapprochement
    /// window — strategic, non-reactive.
    Topos,
    /// Topos emergence ⊕ current frame emergence: window context AND per-step
    /// situation. Restores reactivity, at the price of more buckets.
    Hybrid,
    /// The current frame emergence ALONE. Frame-only keys RECUR across
    /// episodes, where the explicit topos half makes them history-unique.
    Frame,
}

/// What the agent is told a transition was worth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RewardMode {
    /// The intrinsic delta-tension signal.
    Intrinsic,
    /// The environment's own reward.
    Extrinsic,
    /// `w · extrinsic + (1−w) · intrinsic`, w given.
    Blend(f32),
    Derived,
}

pub fn reward_mode_from_env() -> RewardMode {
    match std::env::var("GATHER_REWARD_MODE")
        .or_else(|_| std::env::var("RISEN_LEARNING_REWARD_MODE"))
        .as_deref()
    {
        Ok("intrinsic") => RewardMode::Intrinsic,
        Ok("derived") => RewardMode::Derived,
        Ok(v) if v.starts_with("blend:") => match v["blend:".len()..].parse() {
            Ok(w) => RewardMode::Blend(w),
            Err(_) => {
                eprintln!(
                    "GATHER_REWARD_MODE='{v}': 'blend:' must be followed by a number,                      e.g. blend:0.5 — falling back to the default would measure the                      witness under the name of the test"
                );
                std::process::exit(2);
            }
        },
        Err(_) | Ok("") | Ok("extrinsic") => RewardMode::Extrinsic,
        Ok(other) => {
            eprintln!(
                "GATHER_REWARD_MODE='{other}' unknown — expected: extrinsic (default)                  | intrinsic | derived | blend:<number>"
            );
            std::process::exit(2);
        }
    }
}

/// Which learner family to drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LearnerKind {
    /// Vanilla tabular one-step Q-learning baseline (extrinsic reward).
    Baseline,
    /// Monte-Carlo (episodic) tabular baseline — whole-trajectory credit.
    Mc,
    /// On-policy SARSA (one-step TD).
    Sarsa,
    /// Watkins Q(λ) — eligibility traces between one-step TD and MC.
    QLambda,
    SarsaLambda,
    /// The **S** of the DISC square: steady, patient, cooperative — where Q leaps
    /// to the `max`, SARSA protects itself, and Monte-Carlo embraces the whole
    /// episode. And **MAPPO's tabular ancestor**: it differs from it by ONE
    /// variable, a table instead of a network.
    ActorCritic,
    /// Behavioral Cloning — pure `state → action` lookup from demos.
    /// No credit, no exploration. The simplest possible learner.
    Bc,
    External,
}

impl LearnerKind {
    /// Parse a CLI value (`baseline` | `mc` | `sarsa` | `qlambda` | `sarsa-lambda`
    /// | `ac` | `bc` | `external`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "baseline" => Some(Self::Baseline),
            "mc" => Some(Self::Mc),
            "sarsa" => Some(Self::Sarsa),
            "qlambda" => Some(Self::QLambda),
            "sarsa-lambda" => Some(Self::SarsaLambda),
            "ac" | "actor-critic" => Some(Self::ActorCritic),
            "bc" => Some(Self::Bc),
            "external" => Some(Self::External),
            _ => None,
        }
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Mc => "mc",
            Self::Sarsa => "sarsa",
            Self::QLambda => "qlambda",
            Self::SarsaLambda => "sarsa-lambda",
            Self::ActorCritic => "actor-critic",
            Self::Bc => "bc",
            Self::External => "external",
        }
    }

    pub const SWEEP_ROSTER: [Self; 5] = [
        Self::Baseline,
        Self::Mc,
        Self::Sarsa,
        Self::QLambda,
        Self::ActorCritic,
    ];

    pub const ALL: [Self; 8] = [
        Self::Baseline,
        Self::Mc,
        Self::Sarsa,
        Self::QLambda,
        Self::SarsaLambda,
        Self::ActorCritic,
        Self::Bc,
        Self::External,
    ];
}

/// A single-agent learner over encoded `&[f32]` observations.
///
/// This is the single-agent analogue of `gatherelay::policies::Learner`
/// (which serves multi-agent `Percept`/`LocalObservation`). The harness adapter
/// (`adapter.rs`) accepts any `impl SingleAgentLearner`, so a third-party
/// single-agent learner plugs in without editing the enum.
pub trait SingleAgentLearner: Send {
    /// Choose an action, exploring as the learner sees fit.
    fn decide(&mut self, obs: &[f32]) -> usize;
    /// Choose the best known action (ε = 0).
    fn greedy(&mut self, obs: &[f32]) -> usize;
    /// Observe one transition.
    fn observe(&mut self, obs: &[f32], action: usize, reward: f32, next_obs: &[f32], done: bool);
    /// End of episode — flush episodic buffers if any.
    fn end_episode(&mut self) {}
    /// Set exploration rate.
    fn set_epsilon(&mut self, _epsilon: f32) {}
    /// Number of visited states, if that means anything.
    fn table_size(&self) -> usize {
        0
    }
}

/// A single-agent learner over encoded `Vec<f32>` observations.
///
/// The baseline keys on a quantized hash of the encoded observation (so it
/// works uniformly for CartPole and grid worlds).
pub enum Learner {
    /// One-step TD baseline keyed on a hashed observation.
    Baseline(QAgent<u64>),
    /// Monte-Carlo (episodic) baseline keyed on a hashed observation.
    Mc(McAgent<u64>),
}

impl Learner {
    /// Build a one-step TD baseline learner.
    pub fn baseline(n_actions: usize, seed: u64) -> Self {
        Self::Baseline(QAgent::new(n_actions, seed))
    }

    /// Build a Monte-Carlo (episodic) baseline learner.
    pub fn mc(n_actions: usize, seed: u64) -> Self {
        Self::Mc(McAgent::new(n_actions, seed))
    }

    pub fn decide(&mut self, obs: &[f32]) -> usize {
        match self {
            Self::Baseline(a) => a.decide(&hash_obs(obs)),
            Self::Mc(a) => {
                let all: Vec<usize> = (0..a.n_actions()).collect();
                a.decide_among(&hash_obs(obs), &all)
            }
        }
    }

    /// Greedy action (evaluation).
    pub fn greedy(&mut self, obs: &[f32]) -> usize {
        match self {
            Self::Baseline(a) => a.greedy(&hash_obs(obs)),
            Self::Mc(a) => {
                let all: Vec<usize> = (0..a.n_actions()).collect();
                a.greedy_among(&hash_obs(obs), &all)
            }
        }
    }

    /// Observe a transition.
    pub fn observe(
        &mut self,
        obs: &[f32],
        action: usize,
        extrinsic: f32,
        next_obs: &[f32],
        terminated: bool,
    ) {
        match self {
            Self::Baseline(a) => a.observe(
                &hash_obs(obs),
                action,
                extrinsic,
                &hash_obs(next_obs),
                terminated,
            ),
            Self::Mc(a) => a.record(hash_obs(obs), action, extrinsic),
        }
    }

    /// Signal the end of an episode (flushes MC buffers; no-op otherwise).
    pub fn end_episode(&mut self) {
        if let Self::Mc(a) = self {
            a.end_episode();
        }
    }

    /// Set exploration rate.
    pub fn set_epsilon(&mut self, eps: f32) {
        match self {
            Self::Baseline(a) => a.set_epsilon(eps),
            Self::Mc(a) => a.set_epsilon(eps),
        }
    }

    /// Q-table size (number of visited buckets).
    pub fn q_table_size(&self) -> usize {
        match self {
            Self::Baseline(a) => a.q_table_size(),
            Self::Mc(a) => a.q_table_size(),
        }
    }
}

impl SingleAgentLearner for Learner {
    fn decide(&mut self, obs: &[f32]) -> usize {
        Learner::decide(self, obs)
    }
    fn greedy(&mut self, obs: &[f32]) -> usize {
        Learner::greedy(self, obs)
    }
    fn observe(&mut self, obs: &[f32], action: usize, reward: f32, next_obs: &[f32], done: bool) {
        Learner::observe(self, obs, action, reward, next_obs, done);
    }
    fn end_episode(&mut self) {
        Learner::end_episode(self);
    }
    fn set_epsilon(&mut self, eps: f32) {
        Learner::set_epsilon(self, eps);
    }
    fn table_size(&self) -> usize {
        Learner::q_table_size(self)
    }
}

/// Quantize an encoded observation into a `u64` bucket for tabular keys.
fn hash_obs(obs: &[f32]) -> u64 {
    let mut hash: u64 = 0;
    for (i, &v) in obs.iter().enumerate() {
        // 10-level quantization keeps continuous observations (CartPole)
        // from producing an all-unique key space.
        let q = ((v.clamp(-3.0, 3.0) + 3.0) / 6.0 * 10.0) as u8;
        hash = hash.wrapping_mul(31).wrapping_add(u64::from(q));
        hash = hash.wrapping_add((i as u64).wrapping_mul(7919));
    }
    hash
}
