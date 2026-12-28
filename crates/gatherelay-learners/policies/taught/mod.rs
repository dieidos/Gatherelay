//! **The taught learner — the trajectory is given, the credit is its own.**
//!
//! A sealed lesson arrives as `(context, action, reward)` rows, contexts as full
//! `f32`. The student does not copy them: it re-quantizes each context through
//! its own levels and pushes the transition through **its own** update rule.
//! Q credits in TD, MC over the whole episode, SARSA on-policy — the same lesson
//! learned three different ways. That is re-derivation, not cloning, and it is
//! what makes a per-species delta interpretable instead of one lump.
//!
//! The four tabular learners key on `LocalObservation` **directly**. A lesson
//! carries features. The encoding does not invert, so there is no way to hand a
//! lesson to a natively-keyed student — this is not a risk to manage, it is an
//! **impossibility**.
//!
//! A `replay_trace` that quietly did nothing would make the taught arm
//! **identical to its control**, and the bench would report "teaching adds
//! nothing" — a false negative indistinguishable from the real result.
//! [`Taught::rows_replayed`] exists so the bench can assert the lesson arrived
//! before it reads what the lesson did. *A test that passes is not a
//! measurement; a lesson that was called is not a lesson that landed.*

use std::collections::{HashMap, HashSet};

use crate::policies::baseline::{
    ActorCriticAgent, BcAgent, McAgent, QAgent, QLambdaAgent, SarsaAgent, SarsaLambdaAgent,
};
use crate::policies::{
    DifferenceCounters, DifferenceSchedule, Learner, MarkAxis, Percept, SpeedForm, TutorFn,
};

// ── three faces and their tests ──────────────────────────────────────────
//
// It was ONE file of 2 197 lines carrying **no `super::` reference at all**, which is
// why nothing had to be re-aimed: the cut that cost the bench-side `taught.rs` a pass
// over every cross-module path simply did not arise here. The `use` block above stays
// in this file and the children reach it through `use super::*`.

mod likeness;
pub use likeness::*;

/// The one thing a taught learner must be able to do — take credit for a row it
/// did not live — and the five agents that can.
mod credit;
pub use credit::*;

mod difference;
pub use difference::*;

/// `Taught<C>` itself: what it wraps, in which order it replays, and what it
/// reports having replayed.
mod the_wrapper;
pub use the_wrapper::*;

/// The module's tests, moved whole.
mod tests;
