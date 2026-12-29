//! A pupil consults the elder through `governed_answer`, the one door by which a
//! master speaks (`drivers/iql.rs`, the only call site in the repository). The law
//! says the elder may ANSWER without that answering feeding back into what it
//! knows: *teaching is not a second way of learning, and a master that grew by
//! answering would be a pupil wearing the other hat.*
//!
//! ## The positive control
//!
//! A test that watched a master learn nothing would pass just as well on a master
//! nobody consulted — it would prove the silence, not the law. So the counter of
//! answers is asserted FIRST: the channel must be shown to operate before its
//! restraint means anything.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gatherelay::envs::gatherelay::{GatherelayConfig, Preset};
use gatherelay::policies::{Instrumented, Learner, Percept};
use gatherelay_harness::drivers::iql::IqlTeam;
use gatherelay_harness::learners::learner::LearnerKind;

/// A master that WRITES DOWN what it is asked and learns nothing from it.
///
/// Deliberately not an algorithm, on the pattern of `Parrot` in
/// `plugged_learner.rs`: what is under test is the DOOR, not a policy.
struct Scribe {
    /// Times the pupil consulted it — the positive control.
    answered: Arc<AtomicUsize>,
    /// Everything by which this learner could grow. Any movement here while it
    /// is only ever ANSWERING is the law being broken.
    learned: Arc<AtomicUsize>,
}

impl Learner for Scribe {
    fn decide(&mut self, _percept: Percept<'_>, legal: &[usize]) -> usize {
        legal[0]
    }

    fn greedy(&mut self, _percept: Percept<'_>, legal: &[usize]) -> usize {
        legal[0]
    }

    fn observe(
        &mut self,
        _percept: Percept<'_>,
        _action: usize,
        _reward: f32,
        _next: Percept<'_>,
        _done: bool,
    ) {
        self.learned.fetch_add(1, Ordering::Relaxed);
    }

    fn end_episode(&mut self) {
        self.learned.fetch_add(1, Ordering::Relaxed);
    }

    fn replay_trace(&mut self, trace: &[(Vec<f32>, usize, f32)]) {
        self.learned
            .fetch_add(trace.len().max(1), Ordering::Relaxed);
    }

    fn governed_answer(&mut self, _percept: Percept<'_>, legal: &[usize]) -> Option<usize> {
        self.answered.fetch_add(1, Ordering::Relaxed);
        legal.first().copied()
    }
}

impl Instrumented for Scribe {}

/// A team whose every seat is this `Scribe`, plus the two counters.
fn seated() -> (IqlTeam, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let config = GatherelayConfig::preset(Preset::Small);
    let answered = Arc::new(AtomicUsize::new(0));
    let learned = Arc::new(AtomicUsize::new(0));
    let (a, l) = (answered.clone(), learned.clone());
    let factory: gatherelay_harness::drivers::iql::ExternalFactory =
        Arc::new(move |_seat, _seed, _village| {
            Box::new(Scribe {
                answered: a.clone(),
                learned: l.clone(),
            })
        });
    let team = IqlTeam::with_external(
        &config,
        &vec![LearnerKind::External; config.n_agents],
        11,
        None,
        factory,
    );
    (team, answered, learned)
}

#[test]
fn the_master_answers_without_learning_from_it() {
    let (mut team, answered, learned) = seated();
    let features = vec![0.25_f32; 8];
    let legal = [0usize, 1, 2];

    let reply = team.greedy_of_seat_features(0, &features, &legal);
    assert_eq!(
        reply,
        Some(0),
        "the elder did not answer at all: every assertion below would then hold \
         over a door nobody opened"
    );
    assert_eq!(
        answered.load(Ordering::Relaxed),
        1,
        "`greedy_of_seat_features` no longer reaches `governed_answer` — the one \
         door by which a master speaks"
    );

    for k in 0..100 {
        let f = vec![k as f32 / 100.0; 8];
        let _ = team.greedy_of_seat_features(0, &f, &legal);
    }
    assert_eq!(
        answered.load(Ordering::Relaxed),
        101,
        "the elder stopped answering partway: the restraint below would then be \
         measured over a channel that fell silent"
    );

    assert_eq!(
        learned.load(Ordering::Relaxed),
        0,
        "the master grew while teaching: {} movements of its own learning across \
         101 answers. Teaching is not a second way of learning — a master that \
         credited itself for what it hands over would drift away from the very \
         witness its pupils are read against",
        learned.load(Ordering::Relaxed)
    );
}

/// `greedy_of_seat_features` is reserved for `External` seats: a tabular seat keys
/// on the STRUCTURED observation and cannot answer from features alone. The
/// observation handed here is EMPTY by contract, so a tabular seat answering would
/// be answering from an absence.
#[test]
fn a_seat_that_is_not_the_elder_does_not_answer_from_features_alone() {
    let config = GatherelayConfig::preset(Preset::Small);
    let mut team = IqlTeam::new_mixed(
        &config,
        &vec![LearnerKind::Baseline; config.n_agents],
        11,
        None,
    );
    assert_eq!(
        team.greedy_of_seat_features(0, &[0.5; 8], &[0, 1, 2]),
        None,
        "a tabular seat answered from the features alone — it keys on the \
         structured observation, and the one handed here is EMPTY by contract: it \
         would be answering from an absence"
    );
}
