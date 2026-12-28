//! # Why a version, and why now
//!
//! In one week, **three changes of dynamics** were found in this repository:
//! the tie-break (`5492ed9`), the `GATHER_Q0` sweep, and truncation counted as
//! termination. Each makes part of the corpus incomparable to the rest.
//!
//! # The rule, in one sentence
//!
//! > **If a playthrough changes, the semantics changed.**
//!
//! This is not a metaphor: the transcripts under `envs/gatherelay/playthroughs/`
//! ARE the operational definition of the world — tick by tick, action by action,
//! field by field. They carry [`SEMANTICS`] in their header precisely so that a
//! diff touching their body **without** touching that line jumps out at the
//! reviewer.
//!
//! # What counts as a change of semantics
//!
//! | Changes the version | Does not |
//! |---|---|
//! | a rule of the world (`apply_action`, `check_termination`) | a bit-identical optimisation |
//! | what reaches the learner (bootstrap, legal mask, observation) | a rename, a crate move |
//! | the within-tick resolution order | a comment, a test, a tool |
//! | the geometry of a PUBLISHED preset | a preset ADDED beside |

/// The world's current semantics.
pub const SEMANTICS: &str = "Gatherelay-v1";

#[cfg(test)]
mod tests {
    use super::*;

    /// This test guards the SHAPE of the number; the playthrough tests and the
    /// bench tests guard its PRESENCE in what they publish.
    #[test]
    fn the_semantics_is_named_and_versioned() {
        assert!(
            SEMANTICS.starts_with("Gatherelay-v"),
            "the semantics must be named `Gatherelay-v<n>`: {SEMANTICS}"
        );
        let n = SEMANTICS.trim_start_matches("Gatherelay-v");
        assert!(
            n.parse::<u32>().is_ok(),
            "the suffix must be an INTEGER — `-v1`, never `-v1.2` nor `-vrc1`: {SEMANTICS}"
        );
    }
}
