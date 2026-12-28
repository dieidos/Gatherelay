//! WHAT MAKES AN EPISODE RUN — the drivers.
//!
//! A driver owns the loop: it asks a learner to decide, steps the environment,
//! and hands back what happened. Two of them, because the harness runs two
//! shapes of world:
//!
//! | | |
//! |---|---|
//! | [`iql`]     | **multi-agent** — the `IqlTeam`, and the substitution counter |
//! | `adapter` | **mono-agent** — CartPole, FrozenLake, BipedalWalker |

pub mod external_process;
pub mod iql;
pub mod submitted_seat;
