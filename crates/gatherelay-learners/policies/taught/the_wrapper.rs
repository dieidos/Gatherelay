//! `Taught<C>` itself: what it wraps, in which order it replays, and what it
//! reports having replayed.

use super::*;

/// A tabular species keyed on quantized features, able to receive a lesson.
///
/// It plugs in through [`Learner`] — the same socket a third party would use.
/// **The control arm is this same type with no lesson replayed into it**, which
/// is what keeps both arms in one key space.
pub struct Taught<C: Credit> {
    pub(super) inner: C,
    pub(super) levels: u8,
    pub(super) lessons: usize,
    pub(super) rows_replayed: usize,
    /// This is the strict reading of "inherited", and it was chosen before the
    /// first pixel rather than when someone objected. A key the lesson wrote
    /// *and* the student also reached by its own experience is no longer
    /// inherited — it is **shared**. Counting shared keys as inherited would
    /// overstate teaching, **and overstate it in the direction that flatters
    /// us**. So a key leaves this set the first time the student meets it.
    ///
    /// It therefore UNDERCOUNTS, and that is the right direction for a number
    /// meant to be believed.
    pub(super) unearned: HashSet<Key>,
    persisting: Vec<(Key, Vec<f32>, usize, usize)>,
    /// Whether the last `decide`/`greedy` stood on an unearned key.
    pub(super) last_inherited: bool,
    pub(super) inherited_decisions: usize,
    pub(super) decisions: usize,
    /// Each adds ONE component to the pupil's key: "am I inside this domain?".
    /// *That is what makes it bear on EVERY decision, and not only on the
    /// situations the lesson happened to write.*
    pub(super) domains: Vec<(Vec<Vec<f32>>, f32)>,
    pub(super) domains_presence: Vec<(Vec<Vec<f32>>, f32, f32)>,
    pub(super) domains_couple: Vec<(Vec<Vec<f32>>, f32)>,
    pub(super) membership_key: bool,
    /// "The component was added" and "the component DISCRIMINATES" are two
    /// facts, and the first does not entail the second: a gate that is always
    /// open — or always shut — lengthens the key without separating anything,
    /// doubles the key space, and returns a result identical to the witness.
    pub(super) domain_inside: Vec<usize>,
    pub(super) membership_decisions: usize,
    pub(super) order: ReplayOrder,
    /// `quantized context (the pupil's own levels) → (act, rank)`: a POINTER
    /// into [`Self::tutor_acts`], never an isolated gesture. `None` = channel
    /// off, and the pupil is bit-identical to what it has always been.
    pub(super) tutor: Option<HashMap<Key, (u32, u32)>>,
    /// The master's acts, reduced to their gestures, in sealed order.
    pub(super) tutor_acts: Vec<Vec<usize>>,
    /// Consulted only when `Credit::on_policy()` is false: one answer per state
    /// for those that explore (Q, Watkins), an answer on every distress for
    /// those that credit their own policy (SARSA, MC). See `Credit::on_policy`
    /// for the two symmetric refutations that impose this split.
    pub(super) answered_keys: HashSet<Key>,
    pub(super) tutor_fn: Option<TutorFn>,
    pub(super) a_tranche_has_closed: bool,
    /// The hatch, read once at construction.
    pub(super) ungoverned_first: bool,
    /// `None` = unarmed: the call as it always was (every context that never
    /// tells the reaping, and the control arm under `GATHER_CALL_NO_GAP_X=1`).
    /// `Some(true)` = the door is SHUT: the pupil reaped in the tranche just
    /// closed, or no tranche has closed yet (born closed, F1′). `Some(false)` =
    /// open: a whole tranche passed without reaping. Same criterion as
    /// `Difference::reaping`, told by the same `note_reaping` — no new one.
    pub(super) call_gate: Option<bool>,
    pub(super) calls_emitted: usize,
    /// The master answered: a legal gesture came back.
    pub(super) calls_answered: usize,
    /// `unearned` is written by [`Self::replay_trace`]: a lesson PUSHED a row the
    /// pupil never reached. The call pushes nothing — the answer is executed and
    /// credited by the pupil's OWN rule, in its own key, so it is by construction
    /// *earned* the instant it lands. Reading `unearned` on a called arm therefore
    /// reports an empty teaching about the one channel measured 5/5 seeds: **a
    /// sound instrument aimed at the wrong side of the thesis.**
    pub(super) marks_flipped: usize,
    pub(super) marks_handed: usize,
    pub(super) marked_keys: HashSet<Key>,
    pub(super) decisions_on_marked: usize,
    pub(super) marked_keys_revisited: HashSet<Key>,
    pub(super) consulted_keys: HashSet<Key>,
    /// Whether the LAST `decide`/`greedy` stood on a key of [`Self::consulted_keys`].
    pub(super) last_consulted: bool,
    /// How many decisions stood on an answered key — the numerator whose
    /// denominator is [`Self::decisions`], the same pair as
    /// [`Self::inherited_decisions`].
    pub(super) consulted_decisions: usize,
    pub(super) difference: Option<Difference>,
    pub(super) pending: HashMap<Key, usize>,
    pub(super) regard: HashMap<Key, Vec<f32>>,
    pub(super) regard_domains: Vec<(Vec<Vec<f32>>, f32)>,
    pub(super) regard_region: HashMap<Vec<bool>, Vec<f32>>,
    pub(super) pending_region: HashMap<Vec<bool>, usize>,
    pub(super) region_keys: HashMap<Vec<bool>, Vec<(Key, Vec<f32>)>>,
    pub(super) questions: std::collections::VecDeque<Vec<f32>>,
    pub(super) visited: std::collections::VecDeque<Vec<f32>>,
    pub(super) visited_tick: usize,
}

/// A sealed trajectory carries its return at the END. What each species draws
/// from it depends on the direction in which it is replayed:
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReplayOrder {
    /// The order as lived. The only one under which published figures were
    /// measured.
    #[default]
    Forward,
    /// From the terminal back to the origin — **reserved for species that
    /// bootstrap**.
    Backward,
}

impl<C: Credit> Taught<C> {
    pub fn new(inner: C, levels: u8) -> Self {
        assert!(
            levels > 0,
            "a quantizer with zero levels maps every context to the same key"
        );
        Self {
            inner,
            levels,
            lessons: 0,
            rows_replayed: 0,
            unearned: HashSet::new(),
            persisting: Vec::new(),
            last_inherited: false,
            inherited_decisions: 0,
            decisions: 0,
            order: ReplayOrder::Forward,
            domains: Vec::new(),
            domains_presence: Vec::new(),
            domains_couple: Vec::new(),
            membership_key: false,
            domain_inside: Vec::new(),
            membership_decisions: 0,
            tutor: None,
            tutor_acts: Vec::new(),
            answered_keys: HashSet::new(),
            tutor_fn: None,
            a_tranche_has_closed: false,
            ungoverned_first: gatherelay::hatch::flag("GATHER_UNGOVERNED_FIRST"),
            call_gate: None,
            calls_emitted: 0,
            calls_answered: 0,
            marks_flipped: 0,
            marks_handed: 0,
            marked_keys: HashSet::new(),
            decisions_on_marked: 0,
            marked_keys_revisited: HashSet::new(),
            consulted_keys: HashSet::new(),
            last_consulted: false,
            consulted_decisions: 0,
            difference: None,
            pending: HashMap::new(),
            regard: HashMap::new(),
            regard_domains: Vec::new(),
            regard_region: HashMap::new(),
            pending_region: HashMap::new(),
            region_keys: HashMap::new(),
            questions: std::collections::VecDeque::new(),
            visited: std::collections::VecDeque::new(),
            visited_tick: 0,
        }
    }
    pub fn with_replay_order(mut self, order: ReplayOrder) -> Self {
        assert!(
            order == ReplayOrder::Forward || self.inner.bootstraps(),
            "BACKWARD replay only makes sense for a species that bootstraps: \
             Monte-Carlo would compute its return in reverse"
        );
        self.order = order;
        self
    }

    pub fn with_membership_key(mut self, on: bool) -> Self {
        self.membership_key = on;
        self
    }

    /// How many lessons were replayed into this student.
    pub fn lessons(&self) -> usize {
        self.lessons
    }

    /// A taught arm whose lesson never landed is byte-for-byte its own control,
    /// and would report "teaching adds nothing" — a false negative that looks
    /// exactly like the real result.
    pub fn rows_replayed(&self) -> usize {
        self.rows_replayed
    }

    /// **Did the last decision stand on knowledge the student never earned?**
    ///
    /// Read by the recorder right after a decision, to mark the moment a taught
    /// learner drops its basket somewhere it never discovered.
    pub fn last_decision_was_unearned(&self) -> bool {
        self.last_inherited
    }

    /// How many decisions so far stood on unearned knowledge.
    pub fn inherited_decisions(&self) -> usize {
        self.inherited_decisions
    }

    /// Read it WITH [`Self::inherited_decisions`], never instead of it. Together
    /// they say whether a student was TAUGHT or GOVERNED: a pupil whose every
    /// decision is inherited did not learn, the lesson decided in its place, and
    /// the arm measured the teacher under the pupil's name.
    pub fn decisions(&self) -> usize {
        self.decisions
    }

    #[must_use]
    pub fn mark_flips(&self) -> (usize, usize) {
        (self.marks_flipped, self.marks_handed)
    }

    #[must_use]
    pub fn mark_revisits(&self) -> (usize, usize, usize) {
        (
            self.marked_keys.len(),
            self.marked_keys_revisited.len(),
            self.decisions_on_marked,
        )
    }

    pub fn unearned_keys(&self) -> usize {
        self.unearned.len()
    }

    /// **Did the last decision stand on a key the master once answered on?**
    ///
    /// The call channel's counterpart to [`Self::last_decision_was_unearned`] —
    /// see [`Self::consulted_keys`] for why they are two questions and not one.
    pub fn last_decision_was_consulted(&self) -> bool {
        self.last_consulted
    }

    /// How many decisions so far stood on a key the master answered on.
    /// Denominator: [`Self::decisions`], the same as `inherited_decisions`'.
    pub fn consulted_decisions(&self) -> usize {
        self.consulted_decisions
    }

    /// How many distinct keys the master has answered on.
    pub fn consulted_keys(&self) -> usize {
        self.consulted_keys.len()
    }

    /// The guard on `last_consulted` is what keeps the count honest: on a key
    /// already answered, `note_provenance` counted this decision a moment ago, and
    /// counting it twice would put a numerator above its own denominator.
    pub(super) fn note_answer(&mut self, key: &Key) {
        self.consulted_keys.insert(key.clone());
        if !self.last_consulted {
            self.last_consulted = true;
            self.consulted_decisions += 1;
        }
    }

    pub(super) fn to_regard(&self) -> bool {
        self.difference.as_ref().is_some_and(|d| d.schedule.regard)
    }

    pub(super) fn region_of(&self, features: &[f32]) -> Option<Vec<bool>> {
        if self.regard_domains.is_empty() {
            return None;
        }
        let profile: Vec<bool> = self
            .regard_domains
            .iter()
            .map(|(moments, spread)| couple_to_moments_local(features, moments) <= *spread)
            .collect();
        if profile.iter().any(|&b| b) {
            Some(profile)
        } else {
            None
        }
    }

    pub(super) fn regard_for(&self, k: &Key, features: &[f32]) -> Option<Vec<f32>> {
        if self.regard.is_empty() && self.regard_region.is_empty() {
            return None;
        }
        if let Some(r) = self.regard.get(k) {
            return Some(r.clone());
        }
        if self.regard_region.is_empty() {
            return None;
        }
        self.region_of(features)
            .and_then(|region| self.regard_region.get(&region).cloned())
    }

    /// The pupil's own intent on `k` — greedy, regard included: what it WOULD do.
    pub(super) fn intent_on(&self, k: &Key, features: &[f32], legal: &[usize]) -> usize {
        let r = self.regard_for(k, features);
        self.inner.greedy_among_regard(k, legal, r.as_deref())
    }

    pub(super) fn credit_region_armed(&self) -> bool {
        !self.regard_domains.is_empty()
            && self
                .difference
                .as_ref()
                .is_some_and(|d| d.schedule.credit_region)
    }

    pub(super) fn hand_region(&mut self, k: &Key, features: &[f32], a: usize, b: usize) -> usize {
        let Some(region) = self.region_of(features) else {
            return 0;
        };
        let spread = self
            .regard_domains
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::INFINITY, f32::min);
        let mut keys: Vec<Key> = vec![k.clone()];
        if let Some(ks) = self.region_keys.get(&region) {
            for (other, feats) in ks {
                if other != k && couple_norm_local(feats, features) <= spread {
                    keys.push(other.clone());
                }
            }
        }
        let share = 1.0 / keys.len().max(1) as f32;
        let mut rows = 0usize;
        for key in keys {
            let delta = self.dose_on(&key) * share;
            if delta <= 0.0 {
                continue;
            }
            // The pupil's own intent on THAT key: a difference is only a
            // difference where the two gestures differ. Elsewhere: silence.
            let all: Vec<usize> = (0..self
                .difference
                .as_ref()
                .map(|d| d.schedule.n_actions)
                .unwrap_or(0))
                .collect();
            let own = self.intent_on(&key, features, &all);
            if own == a {
                continue;
            }
            let down = if key == *k { b } else { own };
            self.hand(&key, features, a, down, delta);
            rows += 1;
        }
        if rows > 0
            && let Some(d) = self.difference.as_mut()
        {
            d.note_rows_in_region(rows);
        }
        rows
    }

    pub(super) fn dose_on(&self, k: &Key) -> f32 {
        let Some(d) = self.difference.as_ref() else {
            return 0.0;
        };
        let alpha = self.inner.learning_rate().unwrap_or(0.0);
        if !d.schedule.dose_on_spread {
            return alpha * d.schedule.delta_unit;
        }
        // The pupil's own differential — `None` (row never seen) is a flat row.
        alpha * self.inner.spread(k).unwrap_or(0.0).abs()
    }

    pub(super) fn hand(
        &mut self,
        k: &Key,
        features: &[f32],
        a: usize,
        b: usize,
        delta: f32,
    ) -> f32 {
        self.marked_keys.insert(k.clone());
        let avant = self.inner.greedy_among(k, &[a, b]);
        if self.difference.as_ref().map(|d| d.schedule.axis) == Some(MarkAxis::Speed) {
            return self.hand_speed(k, features, a, b, delta);
        }
        if self.to_regard() {
            let n = self
                .difference
                .as_ref()
                .map(|d| d.schedule.n_actions)
                .unwrap_or(0)
                .max(a + 1)
                .max(b + 1);
            let row = self.regard.entry(k.clone()).or_insert_with(|| vec![0.0; n]);
            if row.len() < n {
                row.resize(n, 0.0);
            }
            row[a] += delta / 2.0;
            row[b] -= delta / 2.0;
            if let Some(region) = self.region_of(features) {
                let row = self
                    .regard_region
                    .entry(region)
                    .or_insert_with(|| vec![0.0; n]);
                if row.len() < n {
                    row.resize(n, 0.0);
                }
                row[a] += delta / 2.0;
                row[b] -= delta / 2.0;
                if let Some(d) = self.difference.as_mut() {
                    d.note_region();
                }
            }
            return 0.0;
        }
        let before = self.inner.nudge(k, a, a, 0.0).unwrap_or(0.0);
        let after = self.inner.nudge(k, a, b, delta).unwrap_or(before);
        self.marks_handed += 1;
        if self.inner.greedy_among(k, &[a, b]) != avant {
            self.marks_flipped += 1;
        }
        after - before
    }

    /// **`Alpha`** — the pupil's rate on this key is multiplied by
    /// `1 + δ/spread(k)`: the mark expressed as a fraction of what the pupil
    /// ALREADY distinguishes there. Dimensionless, derived from the pupil, and
    /// no constant of the teacher's enters it.
    ///
    /// **`Persist`** — the same comparison is queued for the tranches that
    /// follow, spending no further quota. There is no `k` to choose: it lasts
    /// until the plan's tranches run out, and the seventh is mute by design. *A
    /// mark that lasts, not a mark that is loud* — and the pupil's own credit
    /// runs between two arrivals, which is what keeps this a speed and not a dose.
    fn hand_speed(&mut self, k: &Key, features: &[f32], a: usize, b: usize, delta: f32) -> f32 {
        let form = self
            .difference
            .as_ref()
            .map(|d| d.schedule.speed)
            .unwrap_or_default();
        match form {
            SpeedForm::Alpha => {
                let spread = self.inner.spread(k).unwrap_or(0.0).abs();
                let ratio = if spread > 0.0 { delta / spread } else { 0.0 };
                if !(ratio > 0.0 && ratio <= 1.0) || !self.inner.quicken(k, 1.0 + ratio) {
                    if let Some(d) = self.difference.as_mut() {
                        d.note_silent_flat();
                    }
                    return 0.0;
                }
            }
            SpeedForm::Persist => {
                self.persisting.push((k.clone(), features.to_vec(), a, b));
            }
        }
        0.0
    }

    fn hand_persisting(&mut self) {
        if self.persisting.is_empty() {
            return;
        }
        let again = self.persisting.clone();
        for (k, feats, a, b) in again {
            let delta = self.dose_on(&k);
            if delta <= 0.0 {
                continue;
            }
            if self.to_regard() {
                continue;
            }
            self.inner.nudge(&k, a, b, delta);
            let _ = feats;
        }
    }

    /// The elder's sealed situations, in sealed order: at each, `a` is the
    /// elder's gesture and `b` the pupil's own intent on that key (all actions —
    /// a sealed row carries no legal mask). Accord is skipped, an exhausted pair
    /// is skipped, and the tranche's directive budget bounds the pour. Every
    /// poured key enters `unearned`: a decision that later stands on it is the
    /// lesson's hand — the same mark, the same `taught` on the film, the same
    /// subtraction when the pupil's own experience reaches the key.
    pub(super) fn pour_directive(&mut self) {
        self.hand_persisting();
        let Some(d) = self.difference.as_ref() else {
            return;
        };
        let (_, budget) = d.budget(d.tranche());
        if budget == 0 || d.pool_cursor >= d.schedule.pool.len() {
            return;
        }
        let n = d.schedule.n_actions;
        let all: Vec<usize> = (0..n).collect();
        // The pool is walked with a STRIDE, so that the poured situations span the
        // elder's whole trajectory rather than its first hundred ticks: with a pool
        // of tens of thousands of rows and a dose of a few dozen, a cursor that
        // advanced by one would pour the walk to the tree and never the relay.
        let stride = (d.schedule.pool.len() / (d.schedule.total.max(1) * 4)).max(1);
        let mut cursor = d.pool_cursor;
        let mut poured_now = 0usize;
        while poured_now < budget {
            let Some((feats, a)) = self
                .difference
                .as_ref()
                .and_then(|d| d.schedule.pool.get(cursor).cloned())
            else {
                break;
            };
            cursor += stride;
            let (k, _) = self.key_and_membership(&feats);
            let b = self.intent_on(&k, &feats, &all);
            if a == b || a >= n {
                if let Some(d) = self.difference.as_mut() {
                    d.note_silence();
                }
                continue;
            }
            let verdict = self
                .difference
                .as_mut()
                .map(|d| {
                    d.note_disagreement();
                    d.may_hand(a, b, Manner::Directive)
                })
                .unwrap_or(Err(Declined::Quota));
            match verdict {
                Ok(()) => {
                    if self.credit_region_armed() && self.hand_region(&k, &feats, a, b) > 0 {
                        self.unearned.insert(k);
                        if let Some(d) = self.difference.as_mut() {
                            d.record(a, b, Manner::Directive, 0.0);
                        }
                        poured_now += 1;
                        continue;
                    }
                    let delta = self.dose_on(&k);
                    if delta <= 0.0 {
                        if let Some(d) = self.difference.as_mut() {
                            d.note_silent_flat();
                        }
                        continue;
                    }
                    let moved = self.hand(&k, &feats, a, b, delta);
                    self.unearned.insert(k);
                    if let Some(d) = self.difference.as_mut() {
                        d.record(a, b, Manner::Directive, moved);
                    }
                    poured_now += 1;
                }
                Err(why @ (Declined::Tranche | Declined::Reaping)) => {
                    // The situation is NOT consumed: a closed gate (F1′) or a
                    // spent tranche defers it, and the next pour starts on it.
                    cursor -= stride;
                    if let Some(d) = self.difference.as_mut() {
                        d.note_declined(why);
                    }
                    break;
                }
                Err(why) => {
                    if let Some(d) = self.difference.as_mut() {
                        d.note_declined(why);
                    }
                }
            }
        }
        if let Some(d) = self.difference.as_mut() {
            d.pool_cursor = cursor;
        }
    }

    pub(super) fn note_provenance(&mut self, key: &Key) {
        self.decisions += 1;
        self.last_inherited = self.unearned.contains(key);
        if self.last_inherited {
            self.inherited_decisions += 1;
        }
        self.last_consulted = self.consulted_keys.contains(key);
        if self.last_consulted {
            self.consulted_decisions += 1;
        }
    }

    pub(super) fn key(&self, features: &[f32]) -> Key {
        self.key_and_membership(features).0
    }

    /// The key AND, for each domain, whether the state is interior to it.
    pub(super) fn key_and_membership(&self, features: &[f32]) -> (Key, Vec<bool>) {
        let bare_len = features.len();
        let mut k = quantize(features, self.levels);
        // A value only serves whoever is already there: crediting 144 keys the
        // exam meets 19 times out of 15,000 cannot shift anything. A MEMBERSHIP,
        // by contrast, is computed everywhere — so it changes what the pupil
        // distinguishes on EVERY decision.
        let mut dedans = Vec::with_capacity(self.domains.len() + self.domains_presence.len());
        for (moments, floor) in &self.domains {
            let inside = best_likeness(features, moments) >= *floor;
            k.push(if inside { self.levels as i8 } else { 0 });
            dedans.push(inside);
        }
        for (moments, spread, rate) in &self.domains_presence {
            let inside = presence_to_moments_local(features, moments, *rate) <= *spread;
            k.push(if inside { self.levels as i8 } else { 0 });
            dedans.push(inside);
        }
        for (moments, spread) in &self.domains_couple {
            let inside = couple_to_moments_local(features, moments) <= *spread;
            k.push(if inside { self.levels as i8 } else { 0 });
            dedans.push(inside);
        }
        if self.membership_key && !dedans.is_empty() {
            k.drain(..bare_len);
        }
        (k, dedans)
    }

    /// Records, for one decision, which domains admitted it.
    pub(super) fn note_membership(&mut self, dedans: &[bool]) {
        if dedans.is_empty() {
            return;
        }
        self.membership_decisions += 1;
        for (compte, &inside) in self.domain_inside.iter_mut().zip(dedans) {
            if inside {
                *compte += 1;
            }
        }
    }
}

impl<C: Credit> Learner for Taught<C> {
    fn decide(&mut self, percept: Percept<'_>, legal: &[usize]) -> usize {
        let (k, dedans) = self.key_and_membership(percept.features);
        self.note_membership(&dedans);
        self.note_provenance(&k);
        if self.marked_keys.contains(&k) {
            self.decisions_on_marked += 1;
            self.marked_keys_revisited.insert(k.clone());
        }
        if self.difference.is_some() {
            if !self.inner.knows(&k) {
                if self.questions.len() >= 64 {
                    self.questions.pop_front();
                }
                self.questions.push_back(percept.features.to_vec());
            }
            self.visited_tick = self.visited_tick.wrapping_add(1);
            if self.visited_tick.is_multiple_of(4) {
                if self.visited.len() >= 128 {
                    self.visited.pop_front();
                }
                self.visited.push_back(percept.features.to_vec());
            }
            if self.credit_region_armed()
                && let Some(region) = self.region_of(percept.features)
            {
                let ks = self.region_keys.entry(region).or_default();
                if ks.len() < 256 && !ks.iter().any(|(other, _)| *other == k) {
                    ks.push((k.clone(), percept.features.to_vec()));
                }
            }
        }
        // The returned gesture is EXECUTED, hence credited by my own rule with
        // MY return, in MY key — the lesson lands by construction in the very
        // bucket queried. Measured before this line existed: the pushed lesson
        // reached 0.1% of decisions (88/93,375, C2/11) — the room with no door.
        let nue: Key = if self.membership_key && !dedans.is_empty() {
            quantize(percept.features, self.levels)
        } else {
            k[..k.len() - dedans.len()].to_vec()
        };
        let nue = &nue[..];
        // A model of transmission allows a teacher one unit:
        // a signed difference between two dimensions, at zero sum. Here the two
        // dimensions are two ACTIONS — the elder's `a` and the pupil's own
        // intent `b` — and the pupil's row receives `a ≻ b` (`+δ/2`, `−δ/2`),
        // its level untouched. Then the pupil DECIDES ALONE, on its own table:
        // what was handed is a preference, never a gesture. Three properties
        // the call channel did not have, each answering a paradox of §2.5:
        //   · silence at accord (`a == b`) — H2's reading of the contact;
        //   · quotas per pair and a dose that ends in silence — the effacement
        //     WRITTEN (SARSA × C4 was answered on 80 % of its decisions and
        //     banked 0: the elder played in its place);
        //   · zero sum — the regime `q0` the pupil believes of the unknown is
        //     left exactly as it was (P2: a regime posed for the call broke SARSA).
        if self.difference.is_some()
            && (self.tutor.is_some() || self.tutor_fn.is_some() || !self.pending.is_empty())
        {
            let offer_waits = self.pending.contains_key(&k)
                || (!self.pending_region.is_empty()
                    && self
                        .region_of(percept.features)
                        .is_some_and(|r| self.pending_region.contains_key(&r)));
            let ask = self
                .difference
                .as_ref()
                .is_some_and(|d| !d.schedule.on_distress_only)
                || !self.inner.knows(&k)
                || offer_waits;
            if ask {
                self.calls_emitted += 1;
                if let Some(d) = self.difference.as_mut() {
                    d.note_asked();
                }
                // The elder's gesture — the amalgam's OFFER on this key first (a
                // difference routed here, waiting for the ask), then the LIVE
                // answerer, then the map — exactly as the call reads it, and only
                // if legal here.
                let offered = self
                    .pending
                    .remove(&k)
                    .or_else(|| {
                        if self.pending_region.is_empty() {
                            return None;
                        }
                        let region = self.region_of(percept.features)?;
                        self.pending_region.remove(&region)
                    })
                    .filter(|a| legal.contains(a));
                let a = offered
                    .or_else(|| {
                        self.tutor_fn
                            .as_mut()
                            .and_then(|f| f(percept.features, legal))
                            .filter(|a| legal.contains(a))
                    })
                    .or_else(|| {
                        self.tutor
                            .as_ref()
                            .and_then(|t| t.get(nue))
                            .and_then(|&(act, rank)| {
                                self.tutor_acts
                                    .get(act as usize)?
                                    .get(rank as usize)
                                    .copied()
                            })
                            .filter(|g| legal.contains(g))
                    });
                // Outside the model's dimensions (an action past `n_actions`, e.g.
                // `Mark`) there is no comparison to make: nothing is counted.
                let dims = self
                    .difference
                    .as_ref()
                    .map(|d| d.schedule.n_actions)
                    .unwrap_or(0);
                if let Some(a) = a.filter(|&a| a < dims) {
                    let b = self.intent_on(&k, percept.features, legal);
                    if b >= dims {
                        // The pupil's intent is not a dimension of the model.
                    } else if a == b {
                        if let Some(d) = self.difference.as_mut() {
                            d.note_silence();
                        }
                    } else {
                        let verdict = self
                            .difference
                            .as_mut()
                            .map(|d| {
                                d.note_disagreement();
                                d.may_hand(a, b, Manner::OnRequest)
                            })
                            .unwrap_or(Err(Declined::Quota));
                        match verdict {
                            Ok(()) => {
                                if self.credit_region_armed()
                                    && self.hand_region(&k, percept.features, a, b) > 0
                                {
                                    self.calls_answered += 1;
                                    self.note_answer(&k);
                                    if let Some(d) = self.difference.as_mut() {
                                        d.record(a, b, Manner::OnRequest, 0.0);
                                    }
                                } else {
                                    let delta = self.dose_on(&k);
                                    if delta <= 0.0 {
                                        if let Some(d) = self.difference.as_mut() {
                                            d.note_silent_flat();
                                        }
                                    } else {
                                        let moved = self.hand(&k, percept.features, a, b, delta);
                                        self.calls_answered += 1;
                                        self.note_answer(&k);
                                        if let Some(d) = self.difference.as_mut() {
                                            d.record(a, b, Manner::OnRequest, moved);
                                        }
                                    }
                                }
                            }
                            Err(why) => {
                                if let Some(d) = self.difference.as_mut() {
                                    d.note_declined(why);
                                }
                            }
                        }
                    }
                }
            }
            // The pupil decides — on its own table, by its own rule; the regard,
            // if it has one, cuts only the ties.
            let chosen = match self.regard_for(&k, percept.features) {
                None => self.inner.decide_among(&k, legal),
                Some(r) => self.inner.decide_among_regard(&k, legal, Some(&r)),
            };
            if let Some(d) = self.difference.as_mut() {
                d.note_choice(chosen);
            }
            return chosen;
        }
        if (self.tutor.is_some() || self.tutor_fn.is_some())
            && !self.inner.knows(&k)
            && !(self.ungoverned_first && !self.a_tranche_has_closed)
            && self.call_gate != Some(true)
        {
            self.calls_emitted += 1;
            // The LIVE one first: it generalizes where the verbatim is silent.
            if let Some(a) = self
                .tutor_fn
                .as_mut()
                .and_then(|f| f(percept.features, legal))
                .filter(|a| legal.contains(a))
            {
                {
                    self.calls_answered += 1;
                    self.note_answer(&k);
                    self.inner.forced(a);
                    return a;
                }
            }
            if let Some(&g) = self
                .tutor
                .as_ref()
                .and_then(|t| t.get(nue))
                .and_then(|&(act, rank)| self.tutor_acts.get(act as usize)?.get(rank as usize))
            {
                {
                    if legal.contains(&g)
                        && (self.inner.on_policy() || self.answered_keys.insert(k.clone()))
                    {
                        self.calls_answered += 1;
                        self.note_answer(&k);

                        self.inner.forced(g);
                        return g;
                    }
                }
            }
        }
        self.inner.decide_among(&k, legal)
    }

    fn greedy(&mut self, percept: Percept<'_>, legal: &[usize]) -> usize {
        let (k, dedans) = self.key_and_membership(percept.features);
        // Also here, and not only in `decide`: the exam and the recorded replay
        // both run greedy. A provenance set only on the exploring path would be
        // stale exactly where it is read. Same reason for membership: a domain
        // whose exploration steps alone were counted would describe the
        // TRAINING, and it is the EXAM that is read.
        self.note_membership(&dedans);
        self.note_provenance(&k);
        self.intent_on(&k, percept.features, legal)
    }

    fn observe(
        &mut self,
        percept: Percept<'_>,
        action: usize,
        reward: f32,
        next: Percept<'_>,
        done: bool,
    ) {
        let (k, n) = (self.key(percept.features), self.key(next.features));
        self.unearned.remove(&k);
        // No next action is known here: the driver reports a transition, not the
        // choice that follows it. On-policy species complete on their next call.
        self.inner.credit(k, action, reward, n, None, done);
    }

    fn end_episode(&mut self) {
        self.inner.end_episode();
        if self.difference.as_mut().is_some_and(|d| d.end_episode()) {
            self.pour_directive();
        }
    }

    fn set_epsilon(&mut self, epsilon: f32) {
        self.inner.set_epsilon(epsilon);
    }

    fn table_size(&self) -> usize {
        self.inner.table_size()
    }

    fn rows_replayed(&self) -> usize {
        self.rows_replayed
    }

    fn receive_tutor(&mut self, acts: Vec<Vec<usize>>, index: HashMap<Vec<i8>, (u32, u32)>) {
        if !index.is_empty() && !acts.is_empty() {
            self.tutor_acts = acts;
            self.tutor = Some(index);
        }
    }

    fn receive_tutor_fn(&mut self, f: TutorFn) {
        self.tutor_fn = Some(f);
    }

    fn receive_difference(&mut self, schedule: DifferenceSchedule) {
        if self.inner.learning_rate().is_none() {
            return;
        }
        if schedule.regard && !self.inner.has_regard() {
            return;
        }
        self.difference = Some(Difference::new(schedule));
        // The first tranche opens now.
        self.pour_directive();
    }

    fn difference(&self) -> Option<DifferenceCounters> {
        self.difference.as_ref().map(|d| d.counters())
    }

    fn pour_difference(&mut self, features: &[f32], up: usize, _down: usize) -> bool {
        let Some(d) = self.difference.as_ref() else {
            return false;
        };
        let n = d.schedule.n_actions;
        if up >= n {
            return false;
        }
        let (k, _) = self.key_and_membership(features);
        let all: Vec<usize> = (0..n).collect();
        let b = self.intent_on(&k, features, &all);
        if b >= n || b == up {
            if let Some(d) = self.difference.as_mut() {
                d.note_silence();
            }
            return false;
        }
        let verdict = self
            .difference
            .as_mut()
            .map(|d| {
                d.note_disagreement();
                d.may_hand(up, b, Manner::Directive)
            })
            .unwrap_or(Err(Declined::Quota));
        match verdict {
            Ok(()) => {
                if self.credit_region_armed() && self.hand_region(&k, features, up, b) > 0 {
                    self.unearned.insert(k);
                    if let Some(d) = self.difference.as_mut() {
                        d.record(up, b, Manner::Directive, 0.0);
                    }
                    return true;
                }
                let delta = self.dose_on(&k);
                if delta <= 0.0 {
                    if let Some(d) = self.difference.as_mut() {
                        d.note_silent_flat();
                    }
                    return false;
                }
                let moved = self.hand(&k, features, up, b, delta);
                self.unearned.insert(k);
                if let Some(d) = self.difference.as_mut() {
                    d.record(up, b, Manner::Directive, moved);
                }
                true
            }
            Err(why) => {
                if let Some(d) = self.difference.as_mut() {
                    d.note_declined(why);
                }
                false
            }
        }
    }

    fn note_reaping(&mut self, reaps: bool) {
        self.a_tranche_has_closed = true;
        if let Some(shut) = self.call_gate.as_mut() {
            *shut = reaps;
        }
        let was = self.difference.as_ref().map(|d| d.reaping);
        if let Some(d) = self.difference.as_mut() {
            d.reaping = reaps;
        }
        // The gate just opened: the tranche's directive share, declined while it
        // was closed (the pour breaks on `Reaping`), is poured now — bounded by
        // the tranche's budget in `may_hand`, so a share already poured is not
        // poured twice.
        if was == Some(true) && !reaps {
            self.pour_directive();
        }
    }

    /// `a_tranche_has_closed` is deliberately left untouched: the ungoverned
    /// phase ends with a TRANCHE, and a mechanism that quietly ended it with an
    /// episode would be measuring two things at once. The falling-edge pour DOES
    /// stay — it is part of the gate: when it opens, the share held back flows,
    /// bounded by `may_hand`, so a share already poured is not poured twice.
    fn note_reaping_episode(&mut self, reaps: bool) {
        let was = self.difference.as_ref().map(|d| d.reaping);
        if let Some(d) = self.difference.as_mut() {
            d.reaping = reaps;
        }
        if was == Some(true) && !reaps {
            self.pour_directive();
        }
    }

    fn arm_call_gate(&mut self) {
        self.call_gate = Some(true);
    }

    fn questions(&mut self) -> Vec<Vec<f32>> {
        self.questions.drain(..).collect()
    }

    fn visited(&mut self) -> Vec<Vec<f32>> {
        self.visited.drain(..).collect()
    }

    fn intent(&self, features: &[f32], legal: &[usize]) -> Option<usize> {
        let (k, _) = self.key_and_membership(features);
        // A blank row has no intent — only a tie-break. Saying `None` there is
        // what lets an emulating sibling be believed only where it KNOWS.
        if !self.inner.knows(&k) {
            return None;
        }
        Some(self.intent_on(&k, features, legal))
    }

    fn offer_difference(&mut self, features: &[f32], up: usize, _down: usize) -> bool {
        if self.difference.is_none() {
            return false;
        }
        let (k, _) = self.key_and_membership(features);
        self.pending.insert(k, up);
        if let Some(region) = self.region_of(features) {
            self.pending_region.insert(region, up);
        }
        true
    }

    fn elects(&self, features: &[f32]) -> Option<(usize, f32)> {
        let source = if self.regard_domains.is_empty() {
            &self.domains_couple
        } else {
            &self.regard_domains
        };
        super::likeness::elect_idea(source, features)
    }

    fn beyond(&self, features: &[f32]) -> bool {
        let source = if self.regard_domains.is_empty() {
            &self.domains_couple
        } else {
            &self.regard_domains
        };
        super::likeness::couple_direction_in(source, features)
            .into_iter()
            .flatten()
            .any(|(gap_z, gap_x)| gap_x > gap_z)
    }

    fn standing(&self, features: &[f32]) -> Vec<bool> {
        let source = if self.regard_domains.is_empty() {
            &self.domains_couple
        } else {
            &self.regard_domains
        };
        super::likeness::standing_in(source, features)
    }

    fn receive_regard_domain(&mut self, moments: &[Vec<f32>], spread: f32) {
        if moments.is_empty() || !spread.is_finite() {
            return;
        }
        self.regard_domains.push((moments.to_vec(), spread));
    }

    fn calls_emitted(&self) -> usize {
        self.calls_emitted
    }

    fn calls_answered(&self) -> usize {
        self.calls_answered
    }

    fn decisions(&self) -> usize {
        self.decisions
    }

    fn inherited_decisions(&self) -> usize {
        self.inherited_decisions
    }

    fn last_decision_was_unearned(&self) -> bool {
        self.last_inherited
    }

    fn unearned_keys(&self) -> usize {
        self.unearned.len()
    }

    fn mark_revisits(&self) -> (usize, usize, usize) {
        Taught::mark_revisits(self)
    }

    fn mark_flips(&self) -> (usize, usize) {
        Taught::mark_flips(self)
    }

    fn last_decision_was_consulted(&self) -> bool {
        self.last_consulted
    }

    fn consulted_decisions(&self) -> usize {
        self.consulted_decisions
    }

    fn receive_domain(&mut self, moments: &[Vec<f32>], floor: f32) {
        if moments.is_empty() || !floor.is_finite() {
            return;
        }
        self.domains.push((moments.to_vec(), floor));
        self.domain_inside.push(0);
    }

    fn receive_domain_presence(&mut self, moments: &[Vec<f32>], spread: f32, rate: f32) {
        if moments.is_empty() || !spread.is_finite() || rate <= 0.0 {
            return;
        }
        self.domains_presence.push((moments.to_vec(), spread, rate));
        self.domain_inside.push(0);
    }

    fn receive_domain_couple(&mut self, moments: &[Vec<f32>], spread: f32) {
        if moments.is_empty() || !spread.is_finite() {
            return;
        }
        self.domains_couple.push((moments.to_vec(), spread));
        self.domain_inside.push(0);
    }

    fn membership_inside(&self) -> Vec<usize> {
        self.domain_inside.clone()
    }

    fn membership_decisions(&self) -> usize {
        self.membership_decisions
    }

    fn domains_received(&self) -> usize {
        self.domains.len() + self.domains_presence.len() + self.domains_couple.len()
    }

    fn replay_trace(&mut self, trace: &[(Vec<f32>, usize, f32)]) {
        if self.ungoverned_first && !self.a_tranche_has_closed {
            self.lessons += 1;
            return;
        }
        if trace.is_empty() {
            // Counted as a lesson all the same: the bench must be able to tell
            // "no lesson was offered" from "an empty one was", and a silent
            // return would make both look like the control arm.
            self.lessons += 1;
            return;
        }
        // Row `i`'s transition stays `i → i+1`, and the terminal stays the
        // last: the world is not reversed, the chain is climbed. That is what
        // makes one BACKWARD pass equivalent to `len` FORWARD passes for a
        // species that bootstraps, and what leaves it exact.
        let indices: Vec<usize> = match self.order {
            ReplayOrder::Forward => (0..trace.len()).collect(),
            ReplayOrder::Backward => (0..trace.len()).rev().collect(),
        };
        for i in indices {
            let (context, action, reward) = &trace[i];
            let key = self.key(context);
            let last = i + 1 == trace.len();
            let (next, next_action) = if last {
                (key.clone(), None)
            } else {
                (self.key(&trace[i + 1].0), Some(trace[i + 1].1))
            };
            self.unearned.insert(key.clone());
            self.inner
                .credit(key, *action, *reward, next, next_action, last);
            self.rows_replayed += 1;
        }
        self.inner.end_episode();
        self.lessons += 1;
    }
}

impl<C: Credit> crate::policies::plug::Instrumented for Taught<C> {}
