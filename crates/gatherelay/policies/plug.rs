//! The socket: what a third-party learner plugs into. A contestant implements this trait and
//! needs no change to the harness.
//!
//! # Two views, and why both are handed over
//!
//! [`Percept`] carries the honest observation **and** its encoding. The
//! implementer takes whichever it wants — but the choice is not cosmetic, it
//! decides which silicon is reachable:
//!
//! - a **`Hash + Eq` key** over [`LocalObservation`] is a hash-map lookup:
//!   hashing plus pointer chasing, **never dispatchable to a device**;
//! - a **contiguous `&[f32]`** is what a batched evolution eats.
//!
//! Handing over both leaves that choice to the implementer instead of deciding
//! it for them. The environment's own observation stays reachable either way —
//! `local_obs(id)` is public.
//!
//! # Why `greedy` is REQUIRED and not defaulted to `decide`
//!
//! The exam runs at ε = 0. A learner whose `decide` is ε-greedy and whose
//! `greedy` merely delegated to it would explore *during its own exam*, and the
//! score would silently measure something else. Defaulting here would hide the
//! distinction that the whole protocol rests on, so the trait asks for both and
//! makes the implementer state which is which.

use crate::envs::gatherelay::LocalObservation;

/// The live answerer: a policy queried on the pupil's own features, in place
/// of a frozen map. See [`Learner::receive_tutor_fn`] for the contract.
pub type TutorFn = Box<dyn FnMut(&[f32], &[usize]) -> Option<usize> + Send>;

/// A model of transmission, made executable: what is transmitted is a
/// signed comparison `a ≻ b` between two of the pupil's actions, at zero sum;
/// every pair of actions is covered (twice, once with the rare one); the dose
/// follows the model's tranches — the last is mute; and each
/// comparison comes by one of TWO manners, on request (the pupil asks) or
/// directive (poured), in the share the pupil's colour fixes.
#[derive(Debug, Clone)]
pub struct DifferenceSchedule {
    /// How many comparisons this pupil receives in total — 36 alone (the whole
    /// design), 18 inside the amalgam (its share of the two marks per row).
    pub total: usize,
    /// `(on request, directive)` — the ratio, not the counts: `(2, 1)` for the
    /// colours taught on request (Q, SARSA), `(1, 2)` for those taught
    /// directively (MAPPO, MC).
    pub share: (u8, u8),
    /// The tranche shape, scaled to `total`. **Supplied, never defaulted** —
    /// the numbers belong to whoever authored the model.
    pub tranches: [u8; 7],
    /// The pupil's training budget in episodes — the tranches are cut on it.
    pub episodes: usize,
    /// The rare action (`Harvest`): every pair containing it has quota 1, the
    /// others 2. `None` = every pair quota 2 (42, not the model's 36).
    pub rare: Option<usize>,
    /// The pupil's action count — the dimension of the model.
    pub n_actions: usize,
    /// The unit a difference is expressed in — `δ = α × delta_unit`, with `α`
    /// the pupil's own learning rate. The world's smallest positive reward.
    pub delta_unit: f32,
    /// Ask only where the row is blank (the call's distress) — or at every
    /// decision. Both are measured; the model teaches whoever consents.
    pub on_distress_only: bool,
    /// The directive manner's pool: sealed situations `(features, the elder's
    /// gesture)`, in sealed order. Poured at the start of each tranche, in the
    /// tranche's directive share, skipping accord and exhausted pairs.
    pub pool: Vec<(Vec<f32>, usize)>,
    pub credit_region: bool,
    /// *"Teach your difference without ever exhausting the differential of the
    /// one being taught"* (the model's author). Read on the measure: a
    /// constant dose on a BLANK row is infinite in relative terms — the handed
    /// preference then decides the greedy choice outright, and in a sparse world
    /// experience never re-differentiates the row. That is the die cast early
    /// that decides the basin (a budget sweep on C2: one witness helped, twenty
    /// broken). Derived from the row instead: silence where the pupil holds
    /// nothing (`spread = 0`), a whisper where it holds much — and always
    /// revisable, being at the scale of what its own experience writes next.
    pub dose_on_spread: bool,
    pub regard: bool,
    pub axis: MarkAxis,
    pub speed: SpeedForm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MarkAxis {
    /// **Proximity** — the mark augments or diminishes a contribution: `±δ/2` on
    /// the row, at zero sum. Today's behaviour, and the default.
    #[default]
    Magnitude,
    /// **Truth** — the mark accelerates or decelerates an influence: the row is
    /// not written, the pupil's rate on that key is.
    Speed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeedForm {
    /// The mark multiplies the pupil's own learning rate on that key, once.
    /// *The pupil learns faster where it was spoken to* — and what it learns is
    /// still its own experience.
    #[default]
    Alpha,
    /// The same comparison is handed again on the following tranches, spending
    /// no further quota. *A mark that lasts, rather than a mark that is loud* —
    /// and between two arrivals the pupil's own credit runs, which is what keeps
    /// this a speed and not a dose.
    Persist,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DifferenceCounters {
    /// Decisions where the pupil asked (all of them, or the blank rows).
    pub asked: usize,
    /// The elder's gesture equalled the pupil's intent — silence, nothing written.
    pub silences: usize,
    /// The two differed — a comparison was possible.
    pub disagreements: usize,
    /// Handed on request (nudged after an ask).
    pub answered: usize,
    /// Handed directively (poured from the pool).
    pub poured: usize,
    /// Refused because the pair's quota was spent.
    pub declined_quota: usize,
    /// Refused because the tranche's budget (for that manner) was spent.
    pub declined_tranche: usize,
    /// Refused because the pupil REAPS — `gap_x` high (H3, F1).
    pub declined_reaping: usize,
    /// After a comparison on request, the pupil's own choice was the elder's `a`.
    pub followed: usize,
    /// Distinct action pairs handed at least once, and the pairs the design has.
    pub pairs_covered: usize,
    pub pairs_total: usize,
    /// Per action: how many times it was the `up` / the `down` of a comparison.
    pub per_action_up: Vec<usize>,
    pub per_action_down: Vec<usize>,
    /// Comparisons handed per tranche — the seventh must read 0.
    pub per_tranche: [usize; 7],
    /// The sum of every row-sum change — must read 0 (the guard of L2).
    pub sum_delta: f32,
    pub in_region: usize,
    pub rows_in_region: usize,
    pub silent_flat: usize,
}

/// What a learner is shown at one step: the honest observation, and its
/// encoding. See the module header for why both.
#[derive(Debug, Clone, Copy)]
pub struct Percept<'a> {
    /// The environment's own observation — structured, exact, not dispatchable.
    pub obs: &'a LocalObservation,
    /// The same instant encoded as contiguous floats — dispatchable.
    pub features: &'a [f32],
}

/// A learner that can drive agents in this environment.
///
/// `Send` so a team can cross a thread boundary; nothing else is required.
///
/// # The whole contract, in three methods
///
/// ```text
/// sed -n '/^pub trait Learner/,/^}/p' crates/gatherelay/policies/plug.rs | grep -c '^    fn '
/// ```
///
/// ```
/// use gatherelay::policies::{Instrumented, Learner, Percept, Plugged};
///
/// /// A learner that explores at random and commits to the first legal action.
/// struct Coinflip {
///     state: u64,
/// }
///
/// impl Learner for Coinflip {
///     fn decide(&mut self, _percept: Percept<'_>, legal: &[usize]) -> usize {
///         // Exploring: any legal action. The environment hands `legal`; a
///         // learner never has to know which actions the world forbids.
///         self.state = self.state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
///         legal[(self.state >> 33) as usize % legal.len()]
///     }
///
///     fn greedy(&mut self, _percept: Percept<'_>, legal: &[usize]) -> usize {
///         // NOT a call to `decide`, and that is the point of asking for both.
///         // The exam runs at ε = 0. A `greedy` that delegated to an exploring
///         // `decide` would explore during its own exam, and the score would
///         // silently measure something else. See the module header.
///         legal[0]
///     }
///
///     fn observe(
///         &mut self,
///         _percept: Percept<'_>,
///         _action: usize,
///         _reward: f32,
///         _next: Percept<'_>,
///         _done: bool,
///     ) {
///         // This one learns nothing — and that is legal. A learner that ignores
///         // the signal is a CONTROL, not a broken implementation.
///     }
/// }
///
/// // **AND THE OTHER HALF, WHICH IS ONE EMPTY LINE.**
/// //
/// // The bench seats a `Plugged`, and `Plugged = Learner + Instrumented`. Every
/// // method of `Instrumented` has a default body, so an entrant writes the
/// // `impl` and nothing inside it — but they must write it, and until 2026-08-15
/// // no document said so.
/// //
/// // => The defaults return zeros, and a zero here means **"not measured"**,
/// // not "measured at zero". They describe mechanisms a third party does not
/// // have — Capacities, porrection, replayed rows — and reporting nothing for a
/// // mechanism you do not implement is the honest answer.
/// impl Instrumented for Coinflip {}
///
/// fn takes_any_learner(_l: impl Learner) {}
/// takes_any_learner(Coinflip { state: 11 });
///
/// // What the bench actually asks for, and the reason the line above exists:
/// fn takes_a_seat(_l: impl Plugged) {}
/// takes_a_seat(Coinflip { state: 11 });
/// ```
pub trait Learner: Send {
    /// Choose an action among `legal`, exploring as the learner sees fit.
    fn decide(&mut self, percept: Percept<'_>, legal: &[usize]) -> usize;

    /// Choose the BEST known action among `legal`, without exploring.
    /// See the module header: this is deliberately not defaulted.
    fn greedy(&mut self, percept: Percept<'_>, legal: &[usize]) -> usize;

    /// Observe one transition. `reward` is the environment's own sparse signal;
    /// no shaping is applied on the way.
    fn observe(
        &mut self,
        percept: Percept<'_>,
        action: usize,
        reward: f32,
        next: Percept<'_>,
        done: bool,
    );

    /// End of episode — where episodic learners flush their buffer.
    fn end_episode(&mut self) {}

    /// Exploration rate, if the learner has one. Empty by default: the
    /// schedule is the learner's business, not the harness's.
    fn set_epsilon(&mut self, _epsilon: f32) {}

    /// How many states the learner holds, if that means anything to it.
    /// Instrumentation only — never a criterion.
    fn table_size(&self) -> usize {
        0
    }

    /// **THE LESSON.** Replay a sealed trajectory: `(context, action, reward)`
    /// rows, in order. Empty by default.
    ///
    /// Keys are full `f32` contexts, never bucket hashes: the inheritor
    /// re-quantizes through ITS OWN levels — re-derivation, not cloning. What
    /// the lesson supplies is a TRAJECTORY; the credit stays the learner's.
    fn replay_trace(&mut self, _trace: &[(Vec<f32>, usize, f32)]) {}

    /// A lesson supplies a TRAJECTORY: it can only speak where the teacher
    /// walked. A membership is a PREDICATE: it is computed on every state the
    /// pupil meets, including states no one has ever visited. That is the whole
    /// difference the corpus calls *appartenance P·C·E-native*, and it is why
    /// the two arrive by different doors rather than as a wider tuple.
    ///
    /// The receiving field (`Taught::domains`) was written, initialized empty,
    /// and read on every decision — with **no producer anywhere in either
    /// repository**, and no slot in `LessonRows` that could have carried one.
    /// The loop over it provably ran zero times on every measurement ever made.
    fn receive_domain(&mut self, _moments: &[Vec<f32>], _floor: f32) {}

    fn receive_domain_presence(&mut self, _moments: &[Vec<f32>], _spread: f32, _rate: f32) {}

    fn receive_domain_couple(&mut self, _moments: &[Vec<f32>], _spread: f32) {}

    fn receive_regard_domain(&mut self, _moments: &[Vec<f32>], _spread: f32) {}

    fn standing(&self, _features: &[f32]) -> Vec<bool> {
        Vec::new()
    }

    fn beyond(&self, _features: &[f32]) -> bool {
        false
    }

    fn elects(&self, _features: &[f32]) -> Option<(usize, f32)> {
        None
    }

    /// The mirror of [`Self::receive_domain`], under the same contract:
    /// no-op default, a learner is FREE to ignore the map. One that takes it
    /// commits to consulting it ONLY where it does not manage — the reversal
    /// of the lesson's direction: the master no longer pushes, the pupil
    /// pulls. `acts` carries the sealed acts reduced to their gestures, in
    /// order; `index` keys `quantized context → (act, rank)` in the PUPIL's
    /// own coordinates. The answer to a distress is the CONTINUATION of the
    /// act from that rank — a single isolated gesture measured insufficient
    /// on long corridors (the guided cycle breaks before it pays).
    fn receive_tutor(
        &mut self,
        _acts: Vec<Vec<usize>>,
        _index: std::collections::HashMap<Vec<i8>, (u32, u32)>,
    ) {
    }

    fn receive_tutor_fn(&mut self, _f: TutorFn) {}

    fn receive_difference(&mut self, _schedule: DifferenceSchedule) {}

    fn difference(&self) -> Option<DifferenceCounters> {
        None
    }

    fn pour_difference(&mut self, _features: &[f32], _up: usize, _down: usize) -> bool {
        false
    }

    fn offer_difference(&mut self, _features: &[f32], _up: usize, _down: usize) -> bool {
        false
    }

    fn intent(&self, _features: &[f32], _legal: &[usize]) -> Option<usize> {
        None
    }

    fn questions(&mut self) -> Vec<Vec<f32>> {
        Vec::new()
    }

    fn note_reaping(&mut self, _reaps: bool) {}

    /// `note_reaping` is called when a TRANCHE closes: seven readings over
    /// seventy-five episodes. The wound it is meant to prevent plays out per
    /// episode — between two closings, a pupil that had not yet reaped but was
    /// *about to find* takes the mark, and its trajectory tips before the gate
    /// notices. *A gate read seven times protects against a state, not against
    /// an instant: it knows "it reaped", never "it was going to".*
    ///
    /// No-op default: born unwired, like every mechanism here.
    fn note_reaping_episode(&mut self, _reaps: bool) {}

    /// Armed explicitly by the arm (never implied): a context that never tells
    /// the reaping would otherwise hold a born-closed door shut forever.
    ///
    /// No-op default: a learner with no call channel has nothing to close.
    fn arm_call_gate(&mut self) {}

    fn visited(&mut self) -> Vec<Vec<f32>> {
        Vec::new()
    }

    fn governed_answer(&mut self, _percept: Percept<'_>, _legal: &[usize]) -> Option<usize> {
        None
    }

    /// How many times the pupil has CALLED (a decision on an untouched row,
    /// map in hand). Zero = the channel did not operate — read before any
    /// verdict, like [`Self::rows_replayed`].
    fn calls_emitted(&self) -> usize {
        0
    }

    /// How many calls the master could ANSWER (context present in the map,
    /// legal gesture). The gap with [`Self::calls_emitted`] is its silence.
    fn calls_answered(&self) -> usize {
        0
    }

    fn domains_received(&self) -> usize {
        0
    }

    /// [`Self::domains_received`] says the channel operated; this says whether
    /// it operates **differently depending on the state**. Neither follows from
    /// the other: a gate that is always open — or always shut — lengthens the
    /// key without separating anything, and returns a result identical to the
    /// witness.
    fn membership_inside(&self) -> Vec<usize> {
        Vec::new()
    }

    fn membership_decisions(&self) -> usize {
        0
    }

    /// A taught arm whose lesson never landed is byte-for-byte its own control,
    /// and would report "teaching adds nothing" — a false negative that looks
    /// exactly like the real result. *"The lesson did not help" and "the lesson
    /// was never taken" are the same number and opposite findings.*
    fn rows_replayed(&self) -> usize {
        0
    }

    /// Decisions taken on knowledge this learner never earned — a key a lesson
    /// wrote and that its own experience never reached.
    ///
    /// Zero is a RESULT, not an absence: it says the lesson did not carry as
    /// far as the decision.
    ///
    /// Zero is guarded downstream — a taught arm that inherited nothing says so
    /// out loud. **The other end is not guarded at all**, and it is the end that
    /// matters: a learner whose decisions are ALL inherited is not taught, it is
    /// GOVERNED — the lesson decides in its place, and the arm measures the
    /// teacher under the pupil's name. Expressing that needs a share, and this
    /// trait has only the top of the fraction.
    fn inherited_decisions(&self) -> usize {
        0
    }

    /// Added, and it is a TWIN, not an addition: the count above is a
    /// numerator, and until this method existed the share it belongs to could not
    /// be formed at all. *A learner whose every decision is inherited was not
    /// taught, it was GOVERNED — the lesson decided in its place, and the arm
    /// measured the teacher under the pupil's name.*
    ///
    /// It sits on the trait rather than on a concrete type for a mechanical
    /// reason: the numerator crosses a `Box<dyn Learner>` to reach the bench, and
    /// an inherent method does not. *A denominator that cannot travel with its
    /// numerator is not one.*
    ///
    /// **No arm is ever refused for being too high.** Decided before the first
    /// measurement, and written here rather than held, because a threshold
    /// chosen after the numbers arrive is not a threshold — it is a comment.
    ///
    /// A defaulted method costs an implementer nothing. **A silent numerator
    /// costs a reader a wrong conclusion.**
    fn decisions(&self) -> usize {
        0
    }

    /// Whether the last `decide`/`greedy` stood on a key the learner never
    /// earned — a key a lesson wrote and that its own experience never reached.
    ///
    /// `false` by default: a learner without a lesson never stands on unearned
    /// ground. Read after each `greedy`/`decide` call to trace which decisions
    /// were inherited, tick by tick — the viz uses this to draw an aura around
    /// agents acting on borrowed knowledge.
    fn last_decision_was_unearned(&self) -> bool {
        false
    }

    /// This one is exact and answers the question directly: subtract it from the
    /// marks handed and you have the marks that were ever met. *A rate whose
    /// numerator is a lower bound is not a rate.*
    ///
    /// `0` by default — a learner with no lesson holds no unearned key, and that
    /// is indistinguishable from a lesson entirely met. The caller reads it beside
    /// the marks handed, never alone.
    fn unearned_keys(&self) -> usize {
        0
    }

    fn mark_revisits(&self) -> (usize, usize, usize) {
        (0, 0, 0)
    }

    fn mark_flips(&self) -> (usize, usize) {
        (0, 0)
    }

    /// Whether the last `decide`/`greedy` stood on a key where a TEACHER ONCE
    /// ANSWERED — a state the learner could not manage, called about, and got a
    /// gesture back on.
    ///
    /// `false` by default: a learner nobody teaches was never answered.
    fn last_decision_was_consulted(&self) -> bool {
        false
    }

    /// How many decisions stood on a key a teacher answered on — the count whose
    /// per-tick form is [`last_decision_was_consulted`](Self::last_decision_was_consulted).
    fn consulted_decisions(&self) -> usize {
        0
    }

    fn capacity_count(&self) -> usize {
        0
    }

    fn porrected_rate(&self) -> (u64, u64) {
        (0, 0)
    }

    fn victorious_count(&self) -> usize {
        0
    }
}

/// **L'INSTRUMENTATION** — what a learner reports about its own inner state, for
/// a bench that wants to explain a score rather than only record it.
///
/// # Why a SECOND trait, and not eight more methods on [`Learner`]
///
/// [`Learner`] is the contract of PARTICIPATION: implement it and you compete.
/// Nothing here is needed to compete — a learner that reports none of it still
/// runs every cell of the grid. Folding these in would make the socket harder
/// to fill for the one thing it exists for.
///
/// The split is also what keeps the promise honest: *"usable on its own, with
/// your own learners"* must stay a SHORT list, and it
/// must not grow because the bench grew curious.
pub type CoveredOverlap = (Vec<(usize, usize, f32, f32)>, usize, usize);

/// Same for agreement: `(pairs, sample, total)`, each pair carrying
/// `(i, j, moments judged, agreement rate)`.
pub type CoveredAgreement = (Vec<(usize, usize, usize, f32)>, usize, usize);

pub trait Instrumented: Learner {
    fn capacity_spans(&self) -> Vec<f32> {
        Vec::new()
    }

    fn capacity_overlap(&self) -> CoveredOverlap {
        (Vec::new(), 0, 0)
    }

    fn capacity_agreement(&self) -> CoveredAgreement {
        (Vec::new(), 0, 0)
    }

    fn capacity_converged_signatures(&self) -> Vec<Vec<f32>> {
        Vec::new()
    }

    /// `(hits, misses)` on the greedy path at exam time — how often the
    /// learner's own table held the key it was asked for.
    fn greedy_key_stats(&self) -> (u64, u64) {
        (0, 0)
    }

    /// How far the learner's idea moved over the last episode. A STEP, not a
    /// defect: rising values are movement, not error.
    fn ontology_drift(&self) -> f32 {
        0.0
    }

    /// Mean tension over the last episode — the arena's own instrument.
    fn last_episode_mean_tension(&self) -> f32 {
        0.0
    }

    fn report_json(&self) -> Option<String> {
        None
    }
}

/// **THE COMPLETE SOCKET** — what a bench can both DRIVE and QUESTION.
///
/// [`Learner`] says how to compete; [`Instrumented`] says what to report. A
/// bench that only runs the grid needs the first; a bench that wants to explain
/// a score needs both, through ONE trait object.
///
/// # It is never implemented by hand
///
/// The blanket impl below covers every type that has the two. An implementer
/// writes their learner, adds `impl Instrumented for Mine {}` — **empty, because
/// every instrument is defaulted** — and plugs in. That empty line is the whole
/// price of the split, and it buys [`Learner`] staying SHORT.
pub trait Plugged: Learner + Instrumented {}

impl<T: Learner + Instrumented> Plugged for T {}
