//! THE REFERENCE AGENT — the whole protocol, in one loop you can read.
//!
//! This is what a submitter reads before writing their own, in whatever language
//! they like. It is deliberately the dumbest possible player: **it elects the
//! first legal action, every time.** It learns nothing and it wins nothing, which
//! is the point — *an example that also tries to be good hides which lines are
//! the contract and which are the strategy.*
//!
//! ```text
//! cargo run -p gatherelay-harness --bin wire-agent
//! ```
//!
//! Then type a request and press enter:
//!
//! ```text
//! {"t":"hello","protocol":1,"world":"Gatherelay-v1","n_actions":6,"obs_len":22}
//! {"t":"hello","protocol":1,"name":"first-legal"}          ⟵ what it answers
//! ```
//!
//! **Everything this program prints for a human goes to `stderr`.** `stdout`
//! carries protocol lines and nothing else: the `Reply` leaves by `writeln!` on a
//! locked handle, every human message by `eprintln!`.
//!
//! # It can be told to misbehave, and that is not a toy
//!
//! | flag | what it does | which refusal it proves |
//! |---|---|---|
//! | `--chatter` | writes one log line to **stdout** before its first reply | `UnparsableLine` |
//! | `--illegal` | elects an action outside the mask it was sent | `IllegalAction` |
//! | `--hang` | answers the handshake, then never again | `Timeout` |
//! | `--die` | exits after the handshake | `Closed` |
//! | `--from-the-future` | answers with a protocol version we do not speak | `ProtocolMismatch` |

use gatherelay::agent_protocol::{AGENT_PROTOCOL, Reply, Request};
use std::io::{BufRead, Write};

fn main() {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| flags.iter().any(|a| a == f);

    eprintln!("[wire-agent] up, protocol v{AGENT_PROTOCOL}, flags: {flags:?}");

    if has("--chatter") {
        println!("[wire-agent] loaded weights from ./model.pt");
    }

    let stdin = std::io::stdin();
    let mut out = std::io::stdout();

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }

        let request: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                // We cannot answer what we cannot read, and guessing would be
                // worse than stopping: a wrong reply is spent as a decision.
                eprintln!("[wire-agent] unreadable request ({e}): {line:?}");
                break;
            }
        };

        let reply = match &request {
            Request::Hello {
                protocol, world, ..
            } => {
                eprintln!("[wire-agent] world is {world}");
                Reply::Hello {
                    protocol: if has("--from-the-future") {
                        protocol + 1
                    } else {
                        *protocol
                    },
                    name: "first-legal".into(),
                }
            }

            Request::Act { legal, exam, .. } => {
                let action = if has("--illegal") {
                    // Something certainly outside the mask.
                    legal.iter().max().copied().unwrap_or(0) + 1
                } else {
                    legal[0]
                };
                if *exam {
                    // The exam/train distinction is on the wire because it is on
                    // the socket: an agent that explores during its own exam
                    // measures noise and nothing signals it. A real agent stops
                    // exploring here.
                    eprintln!("[wire-agent] exam step — no exploration");
                }
                Reply::Act { action }
            }

            Request::Reset { .. } | Request::Observe { .. } => Reply::Ack,
            Request::Bye => Reply::Ack,
        };

        if has("--hang") && !matches!(request, Request::Hello { .. }) {
            eprintln!("[wire-agent] hanging on purpose");
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }

        let encoded = serde_json::to_string(&reply).expect("a Reply is always serialisable");
        if writeln!(out, "{encoded}").is_err() || out.flush().is_err() {
            break; // the judge went away
        }

        if has("--die") && matches!(request, Request::Hello { .. }) {
            eprintln!("[wire-agent] exiting on purpose");
            return;
        }
        if matches!(request, Request::Bye) {
            return;
        }
    }
}
