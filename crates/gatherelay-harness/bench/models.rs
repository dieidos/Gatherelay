//! WHO plays — the competitors of [`ALL_MODELS`], their names, their proverbs,
//! and the `LearnerKind` each one asks the harness for.
//!
//! The proverbs are not decoration. Each states the model's THESIS ABOUT
//! ITSELF, and the matrix either upholds it or refutes it: *Sparrow's memory*
//! predicts a floor and nothing more, *False twins* predicts capacity without
//! reliability. A model whose name promised something the numbers denied would
//! be visible here, in one file, rather than diluted among the cells and the
//! arms.

use crate::learner::LearnerKind;

#[derive(Clone, Copy, PartialEq, Eq)]

pub enum Model {
    Q,

    Sarsa,

    SarsaLambda,

    Mc,

    RisenLearning,

    Mappo,

    ActorCritic,

    /// Behavioral Cloning — pure `state → action` lookup from demos.
    /// No credit, no exploration. The simplest possible learner.
    Bc,

    /// The arena spec has promised from the start *"that the matrix be able to
    /// host a sixth contestant"*. previously it could not:
    /// `LearnerKind::External` was bound **one to one** to
    /// [`Model::RisenLearning`], and a third party had no row.
    External,
}

impl Model {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Model::Q => "Sparrow's memory",

            Model::Mc => "Elephant's memory",

            Model::Sarsa => "Faithful copy",

            Model::SarsaLambda => "Ariadne's thread",

            Model::RisenLearning => "A helping hand?",

            Model::Mappo => "False twins",

            Model::ActorCritic => "Walking together",

            Model::Bc => "To the letter",

            Model::External => "The outside seat",
        }
    }

    pub(crate) fn short(self) -> &'static str {
        match self {
            Model::Q => "Q",

            Model::Mc => "MC",

            Model::Sarsa => "SARSA",

            Model::SarsaLambda => "SARSA(λ)",

            Model::RisenLearning => "Risen Learning",

            Model::Mappo => "MAPPO",
            Model::ActorCritic => "AC",

            Model::Bc => "BC",

            Model::External => "EXT",
        }
    }

    pub(crate) fn slug(self) -> &'static str {
        match self {
            Model::Q => "baseline",

            Model::Mc => "mc",

            Model::Sarsa => "sarsa",

            Model::SarsaLambda => "sarsa-lambda",

            Model::RisenLearning => "risen-learning",

            Model::Mappo => "mappo",
            Model::ActorCritic => "ac",

            Model::Bc => "bc",

            Model::External => "external",
        }
    }

    pub(crate) fn tagline(self) -> &'static str {
        match self {
            // TD(1 step): the distant deposit never reaches the start, and
            // an unseen layout does not exist for it (0/5 under Brume).
            Model::Q => "Out of sight, out of mind.",

            // Full-episode credit embraces everything, and holds it badly
            // once the episode is long: variance (C2 1/5, C3 4/5).
            Model::Mc => "Grasp all, lose all.",

            // On-policy over an imposed action is policy EVALUATION of the
            // tutor: what SARSA becomes is the offspring of what showed it —
            // a conforming copy, and nothing else. It holds C1/C2 by keeping
            // to the shown gesture, and scores 0/5 under Brume, where no
            // gesture it was shown fits the layout it is given.
            Model::Sarsa => "Like father, like son.",

            Model::SarsaLambda => "A thread unwound can be followed back.",

            // It acts where things resemble: the most RESEMBLING moment
            // speaks alone (election), and candidates converging to the
            Model::RisenLearning => "Birds of a feather flock together.",

            // The BC contradiction itself: two situations that LOOK alike
            // (same relative observation) demanding opposite actions —
            // measured at 5.8% of keys on C4. The likeness carries it on
            // C3 and betrays it on C4.
            Model::Mappo => "Clothes do not make the monk.",

            Model::ActorCritic => "Slow and steady.",

            Model::Bc => "To the letter.",

            Model::External => "—",
        }
    }

    pub(crate) fn learner_kind(self) -> Option<LearnerKind> {
        match self {
            Model::Q => Some(match std::env::var("GATHER_Q_KIND").as_deref() {
                Ok("qlambda") => LearnerKind::QLambda,
                Err(_) | Ok("") | Ok("baseline") => LearnerKind::Baseline,
                Ok(other) => {
                    eprintln!(
                        "GATHER_Q_KIND='{other}' is not a Q variant, use baseline|qlambda                          (a silent fallback would run one-step Q under the name of Q-lambda)"
                    );
                    std::process::exit(2);
                }
            }),

            Model::Sarsa => Some(LearnerKind::Sarsa),

            Model::SarsaLambda => Some(LearnerKind::SarsaLambda),

            Model::Mc => Some(LearnerKind::Mc),

            //   EpisodicControlLearner  keeps the MAXIMUM return ever seen per
            //     bucket and replays that action verbatim — *« inherit a winning
            //     trajectory as REPLAYABLE CAPACITIES »*. Literally the sentence.
            //   EpisodicLearner         AVERAGES, at three sites
            //     (`q_entry[a] * (1-lr) + lr * …`, twice, plus `* 0.5 + 0.5 * G`).
            //     **Averaging IS credit propagation** — exactly what the printed
            //     sentence denies.
            //
            Model::RisenLearning => Some(LearnerKind::External),

            Model::Mappo => None,

            Model::ActorCritic => Some(LearnerKind::ActorCritic),

            Model::Bc => Some(LearnerKind::Bc),

            Model::External => Some(LearnerKind::External),
        }
    }
}

/// The competitors, in the order every row of the matrix follows.
impl Model {
    /// Does this seat have an OCCUPANT in this repository?
    ///
    ///   · the matrix would have printed `0/5` — "it ran and lost everything";
    ///   · the C1 floor (`matrix.rs`, `wins[mi][0] > 0` for ALL) would have been
    ///     turned false, and the bench would have announced **"the floor is
    ///     broken, no other figure in the table means anything"** — because of a
    ///     competitor nobody ever supplied;
    ///   · the verdict would have added a `0/5 cells ()` row.
    pub(crate) fn has_an_occupant(self) -> bool {
        !matches!(self.learner_kind(), Some(LearnerKind::External))
    }
}

pub(crate) const ALL_MODELS: [Model; 9] = [
    Model::Q,
    Model::Sarsa,
    Model::SarsaLambda,
    Model::Mc,
    Model::Mappo,
    Model::ActorCritic,
    Model::RisenLearning,
    Model::Bc,
    Model::External,
];
