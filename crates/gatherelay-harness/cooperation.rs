//! The bench's former home — kept as a RE-EXPORT.
//!
//! The bench now lives in [`crate::bench`], split by trade. This module exists
//! so that no caller had to move: `cooperation::run` is `bench::run`. The
//! discipline of every reorganisation in these two repositories is that the
//! public surface never moves, and three lines are a cheap way to honour it.

pub use crate::bench::arms::seal_village;
pub use crate::bench::arms::seal_village_with;
pub use crate::bench::taught::{
    Assist, DEFAULT_LEVELS, Demonstrator, Domain, LessonRows, LessonWhen, Mechanisms, Merit, Opts,
    PartyRegime, TeachingModel, judge_manager_arm, parse_assist, run_taught_single,
    run_taught_single_filmed, run_taught_single_with, taught_campaign, teacher_seed,
};
pub use gatherelay::policies::{MarkAxis, SpeedForm};
pub use gatherelay_learners::policies::taught::ReplayOrder;
// The seat's occupant is a parameter of the experiment: it therefore crosses the
// facade alongside `Assist`, without which a caller could not name it.
pub use crate::bench::exam::{
    film_exam_episode, film_the_first_exam_episode, film_the_first_winning_exam_episode,
    take_the_exam_film,
};
pub use crate::bench::regard::run_regard_with;
pub use crate::bench::replay::set_replay_dir;
pub use crate::bench::{
    Cell, Model, campaign, run, run_arm_with, run_model_all_cells, run_single,
    submitted_seat_or_exit,
};
pub use crate::drivers::iql::ExternalFactory;
pub use crate::learners::learner::LearnerKind;

pub use crate::bench::export::to_marl_eval;
pub use crate::bench::matrix::verdict_from_dir;
pub use crate::bench::runner::run_campaign;

/// The seeds of the published CAMPAIGN — never those of the visualisation profile,
/// which "decides nothing".
pub fn campaign_seeds() -> Vec<u64> {
    crate::bench::config::BenchConfig::campaign().seeds
}

/// The seeds of the EXTENDED reading — fifteen, **beside** the campaign and never
/// instead of it. It publishes nothing; `bench/targets/*.tsv` and the judge read
/// [`campaign_seeds`].
pub fn extended_seeds() -> Vec<u64> {
    crate::bench::config::BenchConfig::extended().seeds
}

pub fn default_taught_episodes(cell: Cell) -> usize {
    cell.tabular_episodes()
}
