//! **The socket, exercised** — a learner this crate knows nothing about, plugged
//! into a real team, driving a real episode.
//!
//! `docs/ENVIRONMENT.md` promises an environment *"usable on its own, with your
//! own learners"*. A trait that compiles does not keep that promise: only a learner
//! written OUTSIDE the shipped set, plugged in and actually consulted, does.
//!
//! Each test below carries its own **positive control** — a condition that must
//! FAIL if the mechanism is not doing what its name says. A test that would pass
//! on a socket wired to nothing proves the socket, not the wiring.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gatherelay::envs::gatherelay::{GatherelayConfig, Preset};
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay::policies::{Instrumented, Learner, Percept};
use gatherelay_harness::drivers::iql::IqlTeam;
use gatherelay_harness::learners::learner::LearnerKind;

/// A learner from nowhere: it counts what it is asked, and always answers the
/// FIRST legal action. Deliberately not an algorithm — what is under test is
/// the socket, not a policy.
struct Parrot {
    decided: Arc<AtomicUsize>,
    greedy_calls: Arc<AtomicUsize>,
    observed: Arc<AtomicUsize>,
    episodes: Arc<AtomicUsize>,
    lessons: Arc<AtomicUsize>,
    /// Width of the encoding it was handed, recorded on the first decision.
    features_seen: Arc<AtomicUsize>,
}

impl Instrumented for Parrot {}

impl Learner for Parrot {
    fn decide(&mut self, percept: Percept<'_>, legal: &[usize]) -> usize {
        self.decided.fetch_add(1, Ordering::Relaxed);
        self.features_seen
            .store(percept.features.len(), Ordering::Relaxed);
        legal[0]
    }

    fn greedy(&mut self, _percept: Percept<'_>, legal: &[usize]) -> usize {
        self.greedy_calls.fetch_add(1, Ordering::Relaxed);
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
        self.observed.fetch_add(1, Ordering::Relaxed);
    }

    fn end_episode(&mut self) {
        self.episodes.fetch_add(1, Ordering::Relaxed);
    }

    fn replay_trace(&mut self, trace: &[(Vec<f32>, usize, f32)]) {
        self.lessons.fetch_add(trace.len(), Ordering::Relaxed);
    }
}

struct Counters {
    decided: Arc<AtomicUsize>,
    greedy_calls: Arc<AtomicUsize>,
    observed: Arc<AtomicUsize>,
    episodes: Arc<AtomicUsize>,
    lessons: Arc<AtomicUsize>,
    features_seen: Arc<AtomicUsize>,
}

fn parrot() -> (Parrot, Counters) {
    let c = Counters {
        decided: Arc::new(AtomicUsize::new(0)),
        greedy_calls: Arc::new(AtomicUsize::new(0)),
        observed: Arc::new(AtomicUsize::new(0)),
        episodes: Arc::new(AtomicUsize::new(0)),
        lessons: Arc::new(AtomicUsize::new(0)),
        features_seen: Arc::new(AtomicUsize::new(0)),
    };
    let p = Parrot {
        decided: c.decided.clone(),
        greedy_calls: c.greedy_calls.clone(),
        observed: c.observed.clone(),
        episodes: c.episodes.clone(),
        lessons: c.lessons.clone(),
        features_seen: c.features_seen.clone(),
    };
    (p, c)
}

fn small() -> GatherelayConfig {
    GatherelayConfig::preset(Preset::Small)
}

/// The socket is consulted: an outside learner DECIDES, OBSERVES and is told
/// the episode ended — none of which this crate could do for it.
#[test]
fn an_outside_learner_drives_a_real_episode() {
    let config = small();
    let (p, c) = parrot();
    let mut team =
        IqlTeam::new(&config, LearnerKind::Baseline, 11, None).plug_learner(0, Box::new(p));
    let mut env = gatherelay::envs::gatherelay::Gatherelay::new(config);
    env.reset(Some(11));

    team.run_episode(&mut env, false);

    assert!(
        c.decided.load(Ordering::Relaxed) > 0,
        "the plugged learner was never asked to decide — the socket is not wired"
    );
    assert!(
        c.observed.load(Ordering::Relaxed) > 0,
        "the plugged learner never observed a transition"
    );
    assert_eq!(
        c.episodes.load(Ordering::Relaxed),
        1,
        "end_episode must be called exactly once per episode"
    );
}

/// **Both views arrive.** The encoding is non-empty, so an implementer that
/// wants the dispatchable one actually receives it.
#[test]
fn the_socket_hands_over_the_encoding_not_just_the_observation() {
    let config = small();
    let (p, c) = parrot();
    let mut team =
        IqlTeam::new(&config, LearnerKind::Baseline, 11, None).plug_learner(0, Box::new(p));
    let mut env = gatherelay::envs::gatherelay::Gatherelay::new(config);
    env.reset(Some(11));

    team.run_episode(&mut env, false);

    assert!(
        c.features_seen.load(Ordering::Relaxed) > 0,
        "the encoding handed to the socket was empty — only half the percept arrived"
    );
}

/// **The exam calls `greedy`, never `decide`.** This is why the trait requires
/// both instead of defaulting one to the other: a learner whose `decide`
/// explores would explore during its own exam, and the score would silently
/// measure something else.
#[test]
fn the_exam_asks_for_greedy_and_training_asks_for_decide() {
    let config = small();
    let (p, c) = parrot();
    let mut team =
        IqlTeam::new(&config, LearnerKind::Baseline, 11, None).plug_learner(0, Box::new(p));
    let mut env = gatherelay::envs::gatherelay::Gatherelay::new(config);
    env.reset(Some(11));

    team.run_episode(&mut env, true); // greedy = the exam
    let greedy_only = (
        c.greedy_calls.load(Ordering::Relaxed),
        c.decided.load(Ordering::Relaxed),
    );
    assert!(
        greedy_only.0 > 0,
        "the exam never called greedy on the plugged learner"
    );
    assert_eq!(
        greedy_only.1, 0,
        "the exam called decide — a learner that explores would explore during its own exam"
    );

    team.run_episode(&mut env, false); // training
    assert!(
        c.decided.load(Ordering::Relaxed) > 0,
        "training never called decide"
    );
}

#[test]
fn a_lesson_reaches_a_learner_that_never_heard_of_the_engine() {
    let (mut p, c) = parrot();
    let lesson = vec![
        (vec![0.1f32, 0.2, 0.3], 1usize, 0.0f32),
        (vec![0.4f32, 0.5, 0.6], 2usize, 7.0f32),
    ];

    p.replay_trace(&lesson);

    assert_eq!(
        c.lessons.load(Ordering::Relaxed),
        2,
        "the lesson did not reach the learner"
    );
}

/// The default body is EMPTY, so a learner that wants nothing to do with
/// lessons stays valid — teachable without being obliged.
#[test]
fn a_learner_may_decline_the_lesson_and_still_be_a_learner() {
    struct Deaf;
    impl Instrumented for Deaf {}
    impl Learner for Deaf {
        fn decide(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
            legal[0]
        }
        fn greedy(&mut self, _p: Percept<'_>, legal: &[usize]) -> usize {
            legal[0]
        }
        fn observe(&mut self, _p: Percept<'_>, _a: usize, _r: f32, _n: Percept<'_>, _d: bool) {}
    }

    let config = small();
    let mut team =
        IqlTeam::new(&config, LearnerKind::Baseline, 11, None).plug_learner(0, Box::new(Deaf));
    let mut env = gatherelay::envs::gatherelay::Gatherelay::new(config);
    env.reset(Some(11));

    // It drives an episode without ever hearing a lesson: no panic, no
    // requirement, no ceremony.
    team.run_episode(&mut env, false);
}
