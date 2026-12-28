//! Multi-agent environment trait (Dec-POMDP style, CTDE-ready).
//!
//! Actors only ever see per-agent local observations (decentralized flow);
//! a centralized critic can additionally read [`MultiAgentEnv::get_global_state`].
//! Recording ([`MultiAgentEnv::record_frame`]) is opt-in and must never be
//! called on the training fast path.

use std::collections::HashMap;

use crate::spaces::Space;

/// Agent identifier (index in `0..n_agents`).
pub type AgentId = usize;

/// Result of one multi-agent step.
///
/// This doc-comment said *"one simultaneous multi-agent step"* previously.
/// It is not what [`Gatherelay::step`](crate::envs::gatherelay::Gatherelay::step) performs: the tick draws an order and
/// applies the actions **one at a time, mutating the state in between**, so the
/// second agent of the order sees the first's effect. Two agents harvesting the
/// same tree in the same tick — the first one wins. That is Mesa's
/// `RandomActivation`, not simultaneity.
#[derive(Debug, Clone)]
pub struct StepBundle<Obs> {
    /// Local observation per agent (never the global state).
    pub obs: HashMap<AgentId, Obs>,
    /// Reward per agent (individual or team-shared depending on mode).
    pub rewards: HashMap<AgentId, f64>,
    pub terminations: HashMap<AgentId, bool>,
    /// previously this bundle carried a single `dones`, equal to
    /// `terminated || truncated`. The world distinguished the two endings all
    /// along (`check_termination`), and still does. **The merge happened HERE,
    /// at the trait boundary.**
    ///
    /// That merged boolean then arrived in a parameter **named `terminated`**
    /// (`baseline.rs`, `QAgent::observe`, `SarsaAgent::record`,
    /// `QLambdaAgent::observe`), whose body reads `if terminated { 0.0 }`.
    /// *The name promised one rule, the wiring delivered another* — the exact
    /// shape of the tie-break bug of commit `5492ed9`.
    ///
    /// ## What it touched, measured before fixing
    ///
    /// 5 cells × 5 seeds × 2 learners: **58 % to 92 % of
    /// episodes** end on the clock. Not a corner case — the normal regime. And
    /// the spread between models reached **23 points on C4** (SARSA 81.1 % · MC
    /// 57.9 %) and **28 on C5** — the two hard cells. *A uniform bias would
    /// cancel in the comparison; this one bore exactly where the thesis is
    /// decided.*
    ///
    /// ## And what the fix changed: NOTHING — measured
    ///
    /// Q and SARSA over 5 cells × 5 seeds: identical everywhere. `init_q = 0.0`
    /// meant `max_a Q(s', a)` was **already** zero at the boundary under sparse
    /// reward. *The defect was real, pervasive, and null in effect — which is
    /// why one measures instead of generalising.*
    pub truncations: HashMap<AgentId, bool>,
}

impl<Obs> StepBundle<Obs> {
    /// Is the episode over for this agent, one way or another?
    pub fn over(&self, id: AgentId) -> bool {
        self.terminations.get(&id).copied().unwrap_or(false)
            || self.truncations.get(&id).copied().unwrap_or(false)
    }
}
/// A multi-agent environment with partial observability.
pub trait MultiAgentEnv {
    /// The per-agent local observation type.
    type Obs;

    /// Reset the environment; returns the initial local observation per agent.
    fn reset(&mut self, seed: Option<u64>) -> HashMap<AgentId, Self::Obs>;

    /// Advance one tick with one discrete action per agent.
    fn step(&mut self, actions: &HashMap<AgentId, usize>) -> StepBundle<Self::Obs>;

    /// Centralized-critic flow: the full state flattened to `Vec<f32>`.
    /// Actors must never be fed this.
    fn get_global_state(&self) -> Vec<f32>;

    /// Number of agents.
    fn n_agents(&self) -> usize;

    /// Number of discrete actions per agent.
    fn n_actions(&self) -> usize;

    fn action_space(&self, _agent: AgentId) -> Space {
        Space::discrete(self.n_actions())
    }

    fn observation_space(&self, agent: AgentId) -> Space;

    fn legal_actions(&self, agent: AgentId) -> Vec<usize>;

    /// Serialize the current state for post-mortem replay. Opt-in: callers
    /// must keep this OFF the training fast path.
    fn record_frame(&self) -> serde_json::Value;
}
