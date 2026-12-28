//! **The taught arm — and the two arms it is only readable against.**
//!
//! ## The triptych — three modes per model, and the first is not a blank
//!
//! | | |
//! |---|---|
//! | [`Assist::None`] | **the control** — same learner, same key space, no lesson |
//! | [`Assist::Lesson`] | a sealed trajectory, re-quantized and credited |
//! | [`Assist::Shown`] | a demonstrator proposes the gesture — script, policy, or ARCHIVE |
//!
//! ## Equal budget — a sealed episode replaces a LIVED one
//!
//! Teaching a tabular learner means handing it more episodes; it will do better
//! either way. So the lesson **replaces** environment episodes, one for one: a
//! lesson IS a sealed episode, which makes the exchange exact instead of a
//! ratio someone would have to defend. The control runs the full count; the
//! taught arm runs `episodes - lessons` and replays the rest.

use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig};
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay::policies::Plugged as PluggedLearner;
use gatherelay_learners::policies::baseline::{
    ActorCriticAgent, BcAgent, McAgent, QAgent, QLambdaAgent, SarsaAgent, SarsaLambdaAgent,
};
use gatherelay_learners::policies::taught::{Key, ReplayOrder, Taught};

use super::cells::Cell;
use super::exam::exam_iql;
use super::{Reach, Score};
use crate::demo::{RelayTutor, leapfrog_plan, leapfrog_plan_multi};
use crate::drivers::iql::IqlTeam;
use crate::learners::learner::LearnerKind;

// ── the four faces of this module ───────────────────────────────────────
//
// It was ONE file of 3 407 lines. The `use` block above stays here and the children
// reach it through `use super::*`, so not one import was duplicated; and each theme is
// re-exported with a glob, so **every external path resolves exactly as before** — a
// glob re-export takes the minimum of the `use` visibility and the item's own, which is
// why the `pub(crate)` types stay `pub(crate)`.

/// The words the taught arm speaks — the domain, the three assists, who
/// demonstrates, when the lesson arrives, and what a refusal says. Nothing here runs anything.
mod vocabulary;
pub use vocabulary::*;

/// Running ONE arm: which student is built for a kind, and the triptych pass
/// itself. The two longest bodies of the module, and the only ones that step an environment.
mod the_arms;
pub(crate) use the_arms::*;

/// Running MANY arms and tallying them — the options a caller writes, the
/// single-run doors, and the campaign that sweeps them.
mod the_campaign;
pub use the_campaign::*;

/// The module's own tests, both blocks, moved whole.
mod tests;
