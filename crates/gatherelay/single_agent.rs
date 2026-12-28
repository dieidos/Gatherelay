//! Neutral single-agent environment abstraction.

/// What kind of actions an environment accepts.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionKind {
    /// `n` discrete actions, indexed `0..n`.
    Discrete(usize),
    /// Continuous action vector with per-dimension bounds.
    Continuous {
        /// Number of action dimensions.
        dims: usize,
        /// Lower bound per dimension.
        low: Vec<f32>,
        /// Upper bound per dimension.
        high: Vec<f32>,
    },
}

/// One environment transition, in neutral terms.
#[derive(Debug, Clone)]
pub struct Transition {
    /// Encoded observation after the action.
    pub obs: Vec<f32>,
    /// Scalar reward for the transition.
    pub reward: f64,
    /// MDP termination (goal reached / failure state).
    pub terminated: bool,
    /// External cutoff (time limit).
    pub truncated: bool,
}

/// A single-agent environment with encoded observations.
pub trait SingleAgentEnv {
    /// Reset the environment; returns the initial encoded observation.
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32>;

    /// Step with a discrete action (`0..n`). Panics if the environment is
    /// continuous-only.
    fn step_discrete(&mut self, action: usize) -> Transition;

    /// Step with a continuous action vector. Panics if the environment is
    /// discrete-only.
    fn step_continuous(&mut self, _action: &[f32]) -> Transition {
        unimplemented!("this environment does not accept continuous actions")
    }

    /// Render one frame (delegates to the backend; no-op when headless).
    fn render(&mut self);

    /// The action space kind of this environment.
    fn action_kind(&self) -> ActionKind;

    /// Dimension of the encoded observation vector.
    fn obs_dim(&self) -> usize;
}
