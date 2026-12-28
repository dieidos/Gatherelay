//! THE DRIVER for `gatherelay::agent_protocol` — it asks, it refuses, it never repairs.
//!
//! # Why the core is generic and the process is a thin shell
//!
//! `ProcessAgent` adds the two things a pipe has and a pair of buffers does not:
//! a process that can DIE, and a process that can HANG. Those are liveness, not
//! protocol, and they live here rather than in the core.
//!
//! `bin/wire_agent.rs` — the reference agent — ships with flags that make it
//! misbehave on command, and `tests/wire_agent_is_driven.rs` spawns it seven
//! ways: a whole exchange, a child that logs to **stdout**, one that exits
//! mid-arm, one that sleeps for an hour, one that elects outside the mask, one
//! speaking another wire version, and one killed by `Drop`.
//!
//! No substitution of a legal action for an illegal one. No skipping a line that
//! does not parse. No retry.

use gatherelay::agent_protocol::{
    ACTION_NAMES, AGENT_PROTOCOL, Reply, Request, Violation, WireObs,
};
use gatherelay::envs::gatherelay::observation::LocalObservation;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::Duration;

/// The protocol half: correct conversation, no liveness.
pub struct AgentSession<R, W> {
    reader: R,
    writer: W,
    /// Filled by the handshake, published beside the figure.
    name: Option<String>,
    /// The wire the agent answered at the handshake — `obs` crosses on v2 only.
    protocol: u32,
}

impl<R: BufRead, W: Write> AgentSession<R, W> {
    pub fn new(reader: R, writer: W) -> Self {
        Self {
            reader,
            writer,
            name: None,
            protocol: 1,
        }
    }

    /// The agent's self-declared name, available after [`Self::handshake`].
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Send one request and return the reply it obliges, already checked.
    fn exchange(&mut self, req: &Request) -> Result<Reply, Violation> {
        let mut line = serde_json::to_string(req).expect("a Request is always serialisable");
        line.push('\n');
        self.writer
            .write_all(line.as_bytes())
            .and_then(|()| self.writer.flush())
            .map_err(|_| Violation::Closed {
                expected: req.expects(),
            })?;

        let mut raw = String::new();
        match self.reader.read_line(&mut raw) {
            Ok(0) => {
                return Err(Violation::Closed {
                    expected: req.expects(),
                });
            }
            Ok(_) => {}
            Err(_) => {
                return Err(Violation::Closed {
                    expected: req.expects(),
                });
            }
        }

        let trimmed = raw.trim_end_matches(['\n', '\r']);
        let reply: Reply =
            serde_json::from_str(trimmed).map_err(|e| Violation::UnparsableLine {
                line: trimmed.to_string(),
                detail: e.to_string(),
            })?;

        reply.check(req)?;
        Ok(reply)
    }

    /// First message. Returns the agent's name.
    pub fn handshake(
        &mut self,
        world: &str,
        n_actions: usize,
        obs_len: usize,
    ) -> Result<String, Violation> {
        let req = Request::Hello {
            protocol: AGENT_PROTOCOL,
            world: world.to_string(),
            n_actions,
            obs_len,
            actions: ACTION_NAMES.iter().map(|a| a.to_string()).collect(),
        };
        match self.exchange(&req)? {
            Reply::Hello { name, protocol } => {
                self.name = Some(name.clone());
                self.protocol = protocol;
                Ok(name)
            }
            other => Err(Violation::UnexpectedReply {
                expected: "hello",
                got: format!("{other:?}"),
            }),
        }
    }

    pub fn reset(&mut self, episode: u64) -> Result<(), Violation> {
        self.exchange(&Request::Reset { episode }).map(|_| ())
    }

    /// Ask for an action. The returned index is guaranteed to be in `legal` —
    /// [`Reply::check`] enforces it, so no caller can forget to.
    pub fn act(
        &mut self,
        features: &[f32],
        obs: Option<&LocalObservation>,
        legal: &[usize],
        exam: bool,
    ) -> Result<usize, Violation> {
        debug_assert!(!legal.is_empty(), "the mask is never empty in this world");
        let req = Request::Act {
            features: features.to_vec(),
            legal: legal.to_vec(),
            exam,
            obs: obs.filter(|_| self.protocol >= 2).map(WireObs::from),
        };
        match self.exchange(&req)? {
            Reply::Act { action } => Ok(action),
            other => Err(Violation::UnexpectedReply {
                expected: "act",
                got: format!("{other:?}"),
            }),
        }
    }

    pub fn observe(
        &mut self,
        action: usize,
        reward: f32,
        next_features: &[f32],
        done: bool,
    ) -> Result<(), Violation> {
        self.exchange(&Request::Observe {
            action,
            reward,
            next_features: next_features.to_vec(),
            done,
        })
        .map(|_| ())
    }

    pub fn bye(&mut self) -> Result<(), Violation> {
        self.exchange(&Request::Bye).map(|_| ())
    }
}

/// A submission running as a child process.
pub struct ProcessAgent {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<std::io::Result<String>>,
    timeout: Duration,
    name: Option<String>,
    /// The wire the agent answered at the handshake — `obs` crosses on v2 only.
    protocol: u32,
}

impl ProcessAgent {
    /// Spawn `program` with `args` and prepare to speak the protocol to it.
    pub fn spawn<S: AsRef<std::ffi::OsStr>>(
        program: S,
        args: &[S],
        timeout: Duration,
    ) -> std::io::Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;

        let stdin = child.stdin.take().expect("stdin was piped");
        let stdout = child.stdout.take().expect("stdout was piped");

        // A reader thread rather than a read timeout on the handle: there is no
        // portable way to time out a blocking read on a pipe, and a child that
        // hangs must cost us a bounded wait rather than the campaign.
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            loop {
                let mut buf = String::new();
                match r.read_line(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(buf)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            lines,
            timeout,
            name: None,
            protocol: 1,
        })
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    fn exchange(&mut self, req: &Request) -> Result<Reply, Violation> {
        let mut line = serde_json::to_string(req).expect("a Request is always serialisable");
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.flush())
            .map_err(|_| Violation::Closed {
                expected: req.expects(),
            })?;

        let raw = match self.lines.recv_timeout(self.timeout) {
            Ok(Ok(l)) => l,
            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => {
                return Err(Violation::Closed {
                    expected: req.expects(),
                });
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(Violation::Timeout {
                    after_ms: self.timeout.as_millis() as u64,
                    expected: req.expects(),
                });
            }
        };

        let trimmed = raw.trim_end_matches(['\n', '\r']);
        let reply: Reply =
            serde_json::from_str(trimmed).map_err(|e| Violation::UnparsableLine {
                line: trimmed.to_string(),
                detail: e.to_string(),
            })?;
        reply.check(req)?;
        Ok(reply)
    }

    pub fn handshake(
        &mut self,
        world: &str,
        n_actions: usize,
        obs_len: usize,
    ) -> Result<String, Violation> {
        let req = Request::Hello {
            protocol: AGENT_PROTOCOL,
            world: world.to_string(),
            n_actions,
            obs_len,
            actions: ACTION_NAMES.iter().map(|a| a.to_string()).collect(),
        };
        match self.exchange(&req)? {
            Reply::Hello { name, protocol } => {
                self.name = Some(name.clone());
                self.protocol = protocol;
                Ok(name)
            }
            other => Err(Violation::UnexpectedReply {
                expected: "hello",
                got: format!("{other:?}"),
            }),
        }
    }

    pub fn act(
        &mut self,
        features: &[f32],
        obs: Option<&LocalObservation>,
        legal: &[usize],
        exam: bool,
    ) -> Result<usize, Violation> {
        let req = Request::Act {
            features: features.to_vec(),
            legal: legal.to_vec(),
            exam,
            obs: obs.filter(|_| self.protocol >= 2).map(WireObs::from),
        };
        match self.exchange(&req)? {
            Reply::Act { action } => Ok(action),
            other => Err(Violation::UnexpectedReply {
                expected: "act",
                got: format!("{other:?}"),
            }),
        }
    }

    pub fn reset(&mut self, episode: u64) -> Result<(), Violation> {
        self.exchange(&Request::Reset { episode }).map(|_| ())
    }

    /// `AgentSession::observe` has existed since the protocol landed; `ProcessAgent`
    /// — the half that talks to a real child — had `handshake`, `act`, `reset` and
    /// `bye`, and **no way to send a reward**. A submission driven through this type
    /// could play and could never learn.
    ///
    /// It went unnoticed because nothing drove a scored arm: the unit guards exercise
    /// `AgentSession` over buffers, and `wire_agent_is_driven` checks liveness, which
    /// needs no reward. *The gap surfaced the moment something asked this driver to
    /// run a real arm — the door found the hole in the wall it was being hung on.*
    pub fn observe(
        &mut self,
        action: usize,
        reward: f32,
        next_features: &[f32],
        done: bool,
    ) -> Result<(), Violation> {
        self.exchange(&Request::Observe {
            action,
            reward,
            next_features: next_features.to_vec(),
            done,
        })
        .map(|_| ())
    }

    pub fn bye(&mut self) -> Result<(), Violation> {
        self.exchange(&Request::Bye).map(|_| ())
    }
}

impl Drop for ProcessAgent {
    /// *Whoever spawns, sweeps.* A submission that ignores `Bye` must not outlive
    /// the campaign that started it — the bench already carries this rule for the
    /// directories it creates.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests;
