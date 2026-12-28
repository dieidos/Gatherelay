//! THE DOOR the submission protocol opens onto — a scored arm driven by a child process.
//!
//! # What it plugs into, and why nothing else had to change
//!
//! **No harness edit, no privileged seat** — which is precisely the claim
//! `policies/plug.rs` makes to a third party, now exercised by the operator's own
//! entry rather than only asserted.
//!
//! When the child chatters, hangs, dies, or elects an illegal action, this seat
//! **panics with the violation** rather than substituting an action and playing on.
//! A substituted action would produce a complete, plausible, publishable `far` for
//! an agent that never chose it.
//!
//! *That is the same reasoning as gesture 11 (the driver stopped substituting a
//! random legal action) and the same as `AgentSession` refusing an unparsable line
//! rather than skipping it. A benchmark's worst failure is not an error, it is a
//! number.*

use gatherelay::agent_protocol::Violation;
use gatherelay::policies::{Instrumented, Learner, Percept};
use std::time::Duration;

use crate::drivers::external_process::ProcessAgent;

/// How long a submission may take over ONE answer.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(30);

/// A contestant process occupying a seat, scored like any other learner.
///
/// `Debug` prints the declared name and nothing else: a submission's internals are
/// its own, and the one thing an operator needs in a failure message is *which*
/// contestant it was.
pub struct SubmittedSeat {
    agent: ProcessAgent,
    /// Reported beside the figure — the name the submission declared at handshake.
    name: String,
    episode: u64,
}

impl SubmittedSeat {
    /// Spawn `command` (a shell-style word list) and complete the handshake.
    pub fn spawn(command: &[String], n_actions: usize, obs_len: usize) -> Result<Self, String> {
        let (program, args) = command
            .split_first()
            .ok_or_else(|| "--agent needs a command".to_string())?;

        let mut agent = ProcessAgent::spawn(program.clone(), args, ANSWER_TIMEOUT)
            .map_err(|e| format!("could not spawn submission `{program}`: {e}"))?;

        let name = agent
            .handshake(gatherelay::SEMANTICS, n_actions, obs_len)
            .map_err(|v| format!("submission `{program}` failed the handshake: {v:?}"))?;

        Ok(Self {
            agent,
            name,
            episode: 0,
        })
    }

    /// The name the submission declared. Published beside its figure.
    pub fn declared_name(&self) -> &str {
        &self.name
    }

    /// Turn a protocol violation into an abort, with the seat's name attached.
    ///
    /// The submitter needs to know WHICH of their agents broke and HOW; the
    /// operator needs the arm to stop. Both are served by the same panic.
    fn abort(&self, what: &str, v: Violation) -> ! {
        panic!(
            "submission `{}` violated the protocol during `{what}`: {v:?}\n\
             The arm is ABORTED rather than completed with a substituted action — \
             a substituted action would publish a figure the submission never chose.",
            self.name
        );
    }
}

impl std::fmt::Debug for SubmittedSeat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SubmittedSeat({})", self.name)
    }
}

/// The empty instrumentation impl — `Plugged` is `Learner + Instrumented`, and the
/// blanket `impl<T: Learner + Instrumented> Plugged for T` does the rest.
impl Instrumented for SubmittedSeat {}

impl Learner for SubmittedSeat {
    fn decide(&mut self, percept: Percept<'_>, legal: &[usize]) -> usize {
        match self
            .agent
            .act(percept.features, Some(percept.obs), legal, false)
        {
            Ok(a) => a,
            Err(v) => self.abort("decide", v),
        }
    }

    fn greedy(&mut self, percept: Percept<'_>, legal: &[usize]) -> usize {
        // `exam: true` — the contestant is told this decision is being scored, so
        // it may stop exploring. Whether it does is its business; whether it is
        // TOLD is ours, and the protocol carries the flag for exactly this.
        match self
            .agent
            .act(percept.features, Some(percept.obs), legal, true)
        {
            Ok(a) => a,
            Err(v) => self.abort("greedy", v),
        }
    }

    fn observe(
        &mut self,
        _percept: Percept<'_>,
        action: usize,
        reward: f32,
        next: Percept<'_>,
        done: bool,
    ) {
        if let Err(v) = self.agent.observe(action, reward, next.features, done) {
            self.abort("observe", v);
        }
    }

    fn end_episode(&mut self) {
        self.episode += 1;
        if let Err(v) = self.agent.reset(self.episode) {
            self.abort("reset", v);
        }
    }
}

// `CARGO_BIN_EXE_wire-agent` — the path to the reference agent, which is the only
// honest fixture for this file — is set by cargo for INTEGRATION tests only. A
// unit test here would have had to hard-code a path to a build directory, and a
// fixture found by a hand-written path is a fixture that breaks on the first
// machine that is not ours.
