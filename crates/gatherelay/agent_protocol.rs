//! THE AGENT PROTOCOL — how a submission that we did not compile plays this world.
//!
//! The in-process socket ([`crate::policies::Learner`]) requires the third party's
//! code to be COMPILED WITH OURS. That is the right shape for a contestant who
//! writes Rust and wrong for everyone else, and it is the reason the bench could
//! never verify a submission: to run a stranger's agent we would have to build it,
//! and building a stranger's code is exactly what this repository refuses.
//!
//! # The transport, and why it is a pipe rather than a socket
//!
//! **Line-delimited JSON over the child's stdin/stdout.** Not HTTP, not a port.
//!
//! OpenAI Universe put the agent/environment boundary on the network and was
//! abandoned: *the transport became a variable of the experiment* — a CPU spike
//! changed the frame rate the agent perceived. A pipe has no port, no retry, no
//! DNS, no latency budget and no bind failure. It cannot become a variable
//! because it has no settings. *The cheapest transport is the one with nothing
//! to configure.*
//!
//! The in-process [`Percept`](crate::policies::Percept) has two views: the
//! structured `obs` and the encoded `features`. **Only `features` crosses.**
//!
//! A structured observation is a Rust type; putting it on the wire would bind the
//! protocol version to an internal struct and bump it on every field. And a
//! foreign-language agent cannot use a Rust type anyway — `features` is precisely
//! the view that was built to be dispatchable.
//!
//! # What every message costs, and why `Observe` still gets a reply
//!
//! Two round-trips per tick: one to act, one to observe. `Observe` could be
//! fire-and-forget — the trait method returns `()` — and it is not, because a
//! child that dies during `observe` would then be discovered at the NEXT `Act`,
//! and the failure would be attributed to the wrong step. *An acknowledgement
//! costs a line and buys the right answer to "when did it die".*
//!
//! The refusal above was about binding the wire to a Rust struct, and it holds: what
//! crosses in v2 is not `LocalObservation` but `WireObs`, a schema of its own,
//! documented here and versioned with the wire. It exists for the LLM track (an agent
//! that reads, not one that regresses on floats) — ARC-AGI-3's convention: every turn,
//! the state as JSON and the actions it allows. An agent that answers `protocol: 1`
//! is still seated and receives exactly what v1 sent; `obs` and the action names go
//! to a v2 agent only. *A new field reaches whoever asked for it, and nobody else.*

use serde::{Deserialize, Serialize};

/// The wire version. **Bumped whenever a message changes shape**, and a mismatch
/// is refused at the handshake rather than surviving into the arms.
pub const AGENT_PROTOCOL: u32 = 2;

/// The oldest wire an agent may answer: v1 agents keep their seat (they receive no
/// `obs`). Below it, or above [`AGENT_PROTOCOL`], the handshake refuses.
pub const MIN_AGENT_PROTOCOL: u32 = 1;

/// The action names, in the order of their indices (`envs::gatherelay::Action`) — sent
/// to a v2 agent at the handshake, so an agent that reads words never guesses a number.
pub const ACTION_NAMES: [&str; 8] = [
    "up", "down", "left", "right", "harvest", "drop", "pick_up", "mark",
];

/// A relative position `(dx, dy)` from the agent, as the wire carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rel {
    pub dx: i8,
    pub dy: i8,
}

/// A visible tree: where, and how much of its own starting yield is left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireTree {
    pub dx: i8,
    pub dy: i8,
    /// `0 ..= TREE_LEVELS` — the fraction of that tree's starting yield.
    pub remaining: u8,
}

/// The basket the agent carries: its fruit bucket, and the distance the CURRENT carrier
/// has carried it — the clock of the fatigue (`ENVIRONMENT.md` § 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireBasket {
    pub fruit: u8,
    pub carried: u8,
}

/// **The structured observation of v2 — a public schema, not the Rust struct.** Every
/// field is the agent's own, local, within its vision: nothing here is the teammate's
/// view, so two seats still cooperate without a channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireObs {
    /// The agent's own cell, as an index (row-major).
    pub cell: u16,
    pub carrying: Option<WireBasket>,
    pub trees: Vec<WireTree>,
    pub baskets: Vec<Rel>,
    pub teammates: Vec<Rel>,
    /// Markers — Shared-Memory mode only; empty otherwise.
    pub markers: Vec<Rel>,
    /// Coarse direction of the camp, `(sign(dx), sign(dy))`.
    pub camp: Rel,
    /// Manhattan distance to the camp.
    pub camp_dist: u16,
}

impl From<&crate::envs::gatherelay::observation::LocalObservation> for WireObs {
    fn from(o: &crate::envs::gatherelay::observation::LocalObservation) -> Self {
        let rel = |v: &[(i8, i8)]| v.iter().map(|&(dx, dy)| Rel { dx, dy }).collect();
        Self {
            cell: o.position,
            carrying: o
                .carrying
                .map(|(fruit, carried)| WireBasket { fruit, carried }),
            trees: o
                .visible_trees
                .iter()
                .map(|&(dx, dy, remaining)| WireTree { dx, dy, remaining })
                .collect(),
            baskets: rel(&o.visible_baskets),
            teammates: rel(&o.visible_teammates),
            markers: rel(&o.visible_markers),
            camp: Rel {
                dx: o.camp_dir.0,
                dy: o.camp_dir.1,
            },
            camp_dist: o.camp_dist,
        }
    }
}

/// What the judge sends. One line of JSON, terminated by `\n`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Request {
    /// Sent once, first. Carries what the agent needs to size itself, so it does
    /// not have to guess and be silently wrong — the doctrine of `greedy` having
    /// no default, applied to a wire.
    Hello {
        protocol: u32,
        /// The world's semantics stamp, e.g. `Gatherelay-v1`. An agent MAY refuse
        /// a world it was not written for; it may not pretend not to have seen it.
        world: String,
        n_actions: usize,
        /// Length of every `features` vector it will receive.
        obs_len: usize,
        /// v2 — [`ACTION_NAMES`]. Absent on a v1 line, and ignored by a v1 agent.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        actions: Vec<String>,
    },
    /// A new episode begins. Anything episodic in the agent resets here.
    Reset { episode: u64 },
    /// Choose an action.
    Act {
        features: Vec<f32>,
        legal: Vec<usize>,
        /// `true` at examination time. Mirrors `greedy` against `decide`: an agent
        /// that explores during its own exam measures noise and nothing signals
        /// it. `learner_check` guards the compiled side; this flag is what lets a
        /// wire agent be guarded the same way.
        exam: bool,
        /// v2 — the same instant as `WireObs`. Sent to an agent that answered
        /// `protocol: 2` only.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        obs: Option<WireObs>,
    },
    /// The transition that followed the last [`Request::Act`].
    Observe {
        action: usize,
        reward: f32,
        next_features: Vec<f32>,
        done: bool,
    },
    /// Last message. The agent should exit; the driver waits, then kills.
    Bye,
}

/// What the agent answers. Exactly one line per request, in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Reply {
    /// Answer to [`Request::Hello`]. `name` is published beside the figure, so a
    /// row in the matrix says what produced it.
    Hello { protocol: u32, name: String },
    /// Answer to [`Request::Act`]. MUST be a member of the `legal` slice that was
    /// sent — see [`Violation::IllegalAction`].
    Act { action: usize },
    /// Answer to [`Request::Reset`], [`Request::Observe`] and [`Request::Bye`].
    Ack,
    /// The agent refuses to continue, and says why. **This is a legitimate
    /// answer**, not a crash: an agent that cannot play `Gatherelay-v2` should say
    /// so at the handshake rather than return plausible numbers.
    Refuse { reason: String },
}

/// Every way a submission can break the contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Violation {
    /// A line on stdout that is not a `Reply`. **The chatter case**, and the
    /// reason this enum exists at all.
    ///
    /// It carries the line so the operator sees the log statement that caused it,
    /// rather than a parser error naming a column.
    UnparsableLine { line: String, detail: String },
    /// The handshake disagreed about the wire version.
    ProtocolMismatch { ours: u32, theirs: u32 },
    /// A reply of the wrong kind for the request that was sent — e.g. `Ack` where
    /// an action was asked for. Out-of-order or lost lines land here.
    UnexpectedReply { expected: &'static str, got: String },
    /// An action outside the `legal` slice that was sent with the request.
    IllegalAction { action: usize, legal: Vec<usize> },
    /// The agent said nothing within the driver's budget.
    Timeout {
        after_ms: u64,
        expected: &'static str,
    },
    /// The process ended while the judge was still asking.
    Closed { expected: &'static str },
    /// The agent declined, at any point.
    Refused { reason: String },
}

impl core::fmt::Display for Violation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnparsableLine { line, detail } => write!(
                f,
                "a line on stdout is not a protocol reply ({detail}). \
                 stdout carries the protocol and nothing else — send diagnostics to stderr. \
                 The line read: {line:?}"
            ),
            Self::ProtocolMismatch { ours, theirs } => write!(
                f,
                "protocol mismatch: this judge speaks v{ours}, the agent answered v{theirs}"
            ),
            Self::UnexpectedReply { expected, got } => {
                write!(f, "expected a {expected} reply, read: {got}")
            }
            Self::IllegalAction { action, legal } => write!(
                f,
                "the agent elected action {action}, which is not in the legal set {legal:?}. \
                 The mask was sent with the request; it is not inferred"
            ),
            Self::Timeout { after_ms, expected } => {
                write!(f, "no {expected} reply after {after_ms} ms")
            }
            Self::Closed { expected } => {
                write!(
                    f,
                    "the agent process ended while a {expected} reply was owed"
                )
            }
            Self::Refused { reason } => write!(f, "the agent refused to play: {reason}"),
        }
    }
}

impl Request {
    /// The reply kind this request obliges, for [`Violation::UnexpectedReply`] and
    /// [`Violation::Timeout`].
    ///
    /// *Derived from the request rather than passed beside it* — a second
    /// argument saying what we just asked for is a place where the two can
    /// disagree.
    pub fn expects(&self) -> &'static str {
        match self {
            Self::Hello { .. } => "hello",
            Self::Act { .. } => "act",
            Self::Reset { .. } | Self::Observe { .. } | Self::Bye => "ack",
        }
    }
}

impl Reply {
    /// Check a reply against the request that drew it. `Ok(())` means the reply is
    /// usable; every other case names what is wrong.
    pub fn check(&self, against: &Request) -> Result<(), Violation> {
        if let Self::Refuse { reason } = self {
            return Err(Violation::Refused {
                reason: reason.clone(),
            });
        }
        match (against, self) {
            (
                Request::Hello { protocol, .. },
                Self::Hello {
                    protocol: theirs, ..
                },
            ) => {
                // v2: an agent may answer any wire from MIN_AGENT_PROTOCOL up to ours —
                // the judge then speaks ITS version (`obs` only to v2).
                if (MIN_AGENT_PROTOCOL..=*protocol).contains(theirs) {
                    Ok(())
                } else {
                    Err(Violation::ProtocolMismatch {
                        ours: *protocol,
                        theirs: *theirs,
                    })
                }
            }
            (Request::Act { legal, .. }, Self::Act { action }) => {
                if legal.contains(action) {
                    Ok(())
                } else {
                    Err(Violation::IllegalAction {
                        action: *action,
                        legal: legal.clone(),
                    })
                }
            }
            (Request::Reset { .. } | Request::Observe { .. } | Request::Bye, Self::Ack) => Ok(()),
            (asked, got) => Err(Violation::UnexpectedReply {
                expected: asked.expects(),
                got: format!("{got:?}"),
            }),
        }
    }
}

#[cfg(test)]
mod tests;
