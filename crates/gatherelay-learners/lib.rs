//! The CONTESTANTS shipped with Gatherelay.
//!
//! - [`policies::baseline`] — the four tabular learners (Q, SARSA, Monte-Carlo,
//!   Q(λ)): the CREDIT-WIDTH axis, from one step to the whole trajectory.
//! - [`policies::mappo`] — the CTDE deep-MARL witness: shared actor,
//!   centralized critic.
//! - [`policies::nn`] — the small dependency-free MLPs the above are built on.
//! - [`policies::taught`] — the TEACHABLE learner, keyed on quantized features,
//!   able to receive a sealed lesson.

pub mod policies {
    pub mod baseline;
    pub mod mappo;
    pub mod nn;
    pub mod taught;

    pub use gatherelay::policies::plug;
    pub use gatherelay::policies::{
        DifferenceCounters, DifferenceSchedule, Instrumented, Learner, MarkAxis, Percept, Plugged,
        SpeedForm, TutorFn,
    };
}
