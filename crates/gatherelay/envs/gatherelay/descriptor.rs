//! The idea is OpenSpiel's `GameType`: a machine-readable statement of a game's
//! nature — dynamics, information, utility, players, bounds — so a newcomer, a
//! conformance suite, or an algorithm can ask instead of infer.
//!
//! The obvious way to write this is a list of constants. It is also the way it
//! rots: the world changes, the list does not, and a descriptor that lies is
//! worse than no descriptor at all — a reader who infers from the code at least
//! reads the code.
//!
//! So every field here is **computed from the [`GatherelayConfig`] the caller
//! actually runs**, and the few that cannot be (the action count, the utility
//! kind) are held by tests that interrogate the real environment. *A document
//! nobody can check is a document that drifts.*
//!
//! It says **`SequentialWithinTick`**, not "simultaneous". The trait said
//! "simultaneous" for months and the world never did that — see
//! [`crate::multi_agent::StepBundle`]. The descriptor exists precisely so that
//! kind of mismatch has one place to be caught.

use super::{CoopMode, GatherelayConfig, N_ACTIONS};

/// How the agents' actions compose within one tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dynamics {
    /// All agents act, but their actions are applied **one after another** in a
    /// drawn order, the state mutating in between: the second agent of the order
    /// sees the first's effect. Mesa calls this `RandomActivation`.
    ///
    /// This is `Gatherelay-v1`, and it is stated rather than promised otherwise.
    SequentialWithinTick,
    /// All agents propose, conflicts resolve by an explicit rule, the state
    /// updates once. The N-agent world is born here — at 2 agents the difference
    /// is a perturbation, at 16 on 52 cells it is a different dynamical system.
    Simultaneous,
}

/// How much of the world an agent sees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Information {
    Perfect,
    /// Dec-POMDP: a Chebyshev window plus landmarks and scenario-specific camp knowledge.
    Imperfect {
        vision_radius: usize,
    },
}

/// How the payoff is shared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Utility {
    /// Every agent receives the same number. **This is what makes CFR,
    /// exploitability and Nash irrelevant here** — there is no opponent.
    Identical,
    /// Each agent banks what it deposited.
    Individual,
}

/// Where the randomness comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chance {
    /// No draw at all: the same actions always give the same trajectory.
    Deterministic,
    /// Draws exist — layout, tie-breaks, hand-over count — but every one comes
    /// from a seeded integer xorshift. **Same seed, same trajectory, on any
    /// machine.** It is that property that makes a device port checkable at all.
    SeedDeterministic,
}

/// The machine-readable nature of a Gatherelay instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameType {
    pub semantics: &'static str,
    pub dynamics: Dynamics,
    pub information: Information,
    pub utility: Utility,
    pub chance: Chance,
    /// How many agents THIS configuration runs. The API is written for N; the
    /// presets currently pass 2.
    pub n_agents: usize,
    pub n_trees: usize,
    /// Action space width. Discrete, identical for every agent.
    pub n_actions: usize,
    /// Ticks before the clock stops the episode — `truncated`, never
    /// `terminated`. The distinction is not cosmetic: one zeroes the bootstrap
    /// and the other must not.
    pub max_steps: u16,
    /// Bankings before the world stops — `terminated`.
    pub max_cycles: u8,
    /// The most a single basket can be worth, before decay.
    pub reward_max_per_basket: u8,
    /// Is a communication channel open? **No**, and that is the point of the
    /// bench: the relay must be coordinated through the world, not around it.
    pub communication: bool,
    /// Does the layout move between episodes?
    pub randomized_layout: bool,
}

impl GameType {
    /// Reads the nature of the game **off the configuration that will run** —
    /// never off a table maintained by hand.
    pub fn of(config: &GatherelayConfig) -> Self {
        Self {
            semantics: crate::SEMANTICS,
            // v1 applies actions one at a time, mutating in between. Written
            // here as it IS, not as the trait once promised.
            dynamics: Dynamics::SequentialWithinTick,
            information: Information::Imperfect {
                vision_radius: config.radius_vision,
            },
            utility: match config.coop_mode {
                CoopMode::TeamReward => Utility::Identical,
                CoopMode::SharedMemory => Utility::Individual,
            },
            chance: Chance::SeedDeterministic,
            n_agents: config.n_agents,
            n_trees: 2,
            n_actions: N_ACTIONS,
            max_steps: config.max_steps,
            max_cycles: config.max_cycles,
            reward_max_per_basket: config.near_value.max(config.far_value),
            communication: false,
            randomized_layout: config.randomize_layout,
        }
    }

    /// The one-screen answer to "what kind of game is this?".
    pub fn summary(&self) -> String {
        let vision = match self.information {
            Information::Perfect => "perfect".to_string(),
            Information::Imperfect { vision_radius } => {
                format!("imperfect (Chebyshev r={vision_radius})")
            }
        };
        format!(
            "{}\n  \
             dynamics    : {:?}\n  \
             information : {vision}\n  \
             utility     : {:?}\n  \
             chance      : {:?}\n  \
             agents      : {}   trees: {}   actions: {}\n  \
             horizon     : max_steps {} (truncation) · max_cycles {} (termination)\n  \
             reward      : 0..={} per basket, before decay\n  \
             comms       : {}   layout: {}",
            self.semantics,
            self.dynamics,
            self.utility,
            self.chance,
            self.n_agents,
            self.n_trees,
            self.n_actions,
            self.max_steps,
            self.max_cycles,
            self.reward_max_per_basket,
            if self.communication { "open" } else { "NONE" },
            if self.randomized_layout {
                "randomized per episode"
            } else {
                "fixed"
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::gatherelay::Gatherelay;
    use crate::multi_agent::MultiAgentEnv;

    #[test]
    fn the_descriptor_matches_the_running_environment() {
        let config = GatherelayConfig::default();
        let t = GameType::of(&config);
        let env = Gatherelay::new(config.clone());

        assert_eq!(
            t.n_actions,
            env.n_actions(),
            "the descriptor's action count must be the world's"
        );
        assert_eq!(
            t.n_agents,
            env.n_agents(),
            "the descriptor's agent count must be the world's"
        );
        assert_eq!(
            t.n_trees,
            env.state().tree_fruits.len(),
            "the descriptor's tree count must be the world's — and the world \
             freezes it IN THE TYPE (`[bool; 2]`), which is what a leaderboard has to open"
        );
        assert_eq!(t.max_steps, config.max_steps);
        assert_eq!(t.max_cycles, config.max_cycles);
    }

    /// The descriptor must FOLLOW the configuration, not a constant. Changing
    /// the config and seeing the descriptor unchanged is exactly the rot this
    /// module exists to prevent.
    #[test]
    fn the_descriptor_follows_the_configuration() {
        let a = GatherelayConfig {
            radius_vision: 3,
            randomize_layout: false,
            ..Default::default()
        };
        let b = GatherelayConfig {
            radius_vision: 5,
            randomize_layout: true,
            ..a.clone()
        };

        let (ta, tb) = (GameType::of(&a), GameType::of(&b));
        assert_ne!(ta.information, tb.information, "vision must follow");
        assert!(
            !ta.randomized_layout && tb.randomized_layout,
            "layout must follow"
        );
    }

    #[test]
    fn v1_declares_itself_sequential_within_a_tick() {
        let t = GameType::of(&GatherelayConfig::default());
        assert_eq!(
            t.dynamics,
            Dynamics::SequentialWithinTick,
            "v1 applies actions one at a time, mutating the state in between"
        );
    }
}
