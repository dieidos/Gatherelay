//! **Gatherelay** — the MARL relay environment, and the socket that opens it.
//!
//! A grid world where cooperation is not rewarded: it is **arithmetically
//! necessary**. A basket's value decays as `V(d) = V₀·e^(−λd²)` on its
//! CARRIER's fatigue, so handing the basket to someone else resets `d` to zero.
//! The relay is not encouraged by a bonus — it is the only arithmetic that
//! works.
//!
//! # What this crate holds, and what it does not
//!
//! | Here | Elsewhere |
//! |---|---|
//! | the environment, its rules, its oracle | the learners → `gatherelay-learners` |
//! | [`multi_agent::MultiAgentEnv`], [`single_agent::SingleAgentEnv`] | the single-agent wrappers → `gatherelay-gym` |
//! | **the socket** [`policies::Learner`] | the bench and campaigns → `gatherelay-harness` |

pub mod agent_protocol;
pub mod conformance;
pub mod envs;
pub mod hatch;
pub mod multi_agent;
pub mod play;
pub mod rng;
pub mod semantics;
pub mod single_agent;
pub mod spaces;
pub mod tutor;

pub use semantics::SEMANTICS;
pub use spaces::{Dtype, Space, Value};

/// It lives in the ENVIRONMENT's crate, not with the learners, because it is the
/// boundary and not one of the two sides. *A contract filed with one of the
/// parties stops being a contract.*
pub mod policies {
    pub mod plug;
    pub use plug::{
        DifferenceCounters, DifferenceSchedule, Instrumented, Learner, MarkAxis, Percept, Plugged,
        SpeedForm, TutorFn,
    };
}
