//! ```bash
//! cargo run -p gatherelay --example random_agent
//! ```
//!
//! The repository shipped ONE example, `external_seat`, and it shows the seventh
//! seat: a factory, a bench, a scored arm. That is the second thing a newcomer
//! wants. **The first is "does this thing run".**
//!
//! Every environment in the field answers that in a screenful — Gymnasium's
//! four-line loop, PettingZoo's `while env.agents:`. Here it was a 136-line
//! example about a mechanism nobody has met yet. *A documented door with no step
//! to climb leaves the reader exactly where they were.*
//!
//! Sampling uniformly from `0..n_actions` would be shorter by one line and would
//! teach the wrong habit: the world turns an illegal action into a **no-op** and
//! says nothing about it, so a learner that ignores `legal_actions` collapses for
//! a reason invisible in its own code. The first example anyone copies is the one
//! that must not model that.

use std::collections::HashMap;

use gatherelay::SEMANTICS;
use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig, Preset};
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay::rng::Rng;

fn main() {
    let mut env = Gatherelay::new(GatherelayConfig::preset(Preset::Small));
    let mut rng = Rng::seeded(11);

    env.reset(Some(11));
    let mut banked = 0.0f64;
    let mut ticks = 0usize;

    loop {
        // One legal action per agent — drawn from the mask, never from `0..n`.
        let actions: HashMap<usize, usize> = (0..env.n_agents())
            .map(|id| {
                let legal = env.legal_actions(id);
                (id, legal[(rng.next_u32() as usize) % legal.len()])
            })
            .collect();

        let bundle = env.step(&actions);
        banked += bundle.rewards.values().sum::<f64>();
        ticks += 1;

        if (0..env.n_agents()).all(|id| bundle.over(id)) {
            break;
        }
    }

    println!("world      {SEMANTICS}");
    println!("agents     {}", env.n_agents());
    println!("obs space  {:?}", env.observation_space(0));
    println!("act space  {:?}", env.action_space(0));
    println!("ticks      {ticks}");
    println!("banked     {banked}");
    println!();
    println!("A random policy banks little and relays nothing — that is the point of the world:");
    println!("cooperation here is not rewarded, it is arithmetically necessary.");
}
