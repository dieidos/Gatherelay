//! The one thing a taught learner must be able to do — take credit for a row it
//! did not live — and the five agents that can.

use super::*;

/// What a species does with one transition — **its credit, and nothing else**.
///
/// The four implementations below differ only here, which is the point: give
/// them the same trajectory and the difference in what they learn is the
/// difference in how they credit.
pub trait Credit: Send {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize;
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize;
    fn knows(&self, _key: &Key) -> bool {
        true
    }
    fn best_value(&self, _key: &Key) -> Option<f32> {
        None
    }
    fn on_policy(&self) -> bool {
        true
    }
    /// The answered gesture IS the next action actually taken: the pending
    /// must be settled with it, exactly as `complete_sarsa` already does for
    /// the driver's imposed episodes. *The call imposes outside the imposed
    /// regime — the same defect, one door further.*
    ///
    /// No-op by default: Q, MC, Q(λ) and BC have no pending chain to settle —
    /// their credit reads whole from the reported transition.
    fn forced(&mut self, _action: usize) {}
    /// The one unit the Difference channel hands over: `+delta/2` on `up`,
    /// `−delta/2` on `down`, the row's sum unchanged. Returns the row's sum after
    /// the write so the guard can hold `Σδ = 0`; `None` for a species that has
    /// no row to write on — and that species then simply cannot be taught this
    /// way, which is a fact to print, never a silent default.
    fn nudge(&mut self, _key: &Key, _up: usize, _down: usize, _delta: f32) -> Option<f32> {
        None
    }
    /// Returns `true` when the species carries a rate to quicken. `false` — the
    /// default — is a species that cannot be taught this way, and that is a fact
    /// to print, never a silent no-op the reading is then attributed to.
    fn quicken(&mut self, _key: &Key, _factor: f32) -> bool {
        false
    }
    fn quickened_states(&self) -> usize {
        0
    }
    fn decide_among_regard(
        &mut self,
        key: &Key,
        legal: &[usize],
        _regard: Option<&[f32]>,
    ) -> usize {
        self.decide_among(key, legal)
    }
    fn greedy_among_regard(&self, key: &Key, legal: &[usize], _regard: Option<&[f32]>) -> usize {
        self.greedy_among(key, legal)
    }
    /// Whether this species reads a regard at all (false = the defaults above).
    fn has_regard(&self) -> bool {
        false
    }
    fn spread(&self, _key: &Key) -> Option<f32> {
        None
    }
    /// The pupil's own learning rate — the scale a difference is expressed in
    /// (`δ = α × r_unit`), so that no constant of the teacher's enters the row.
    /// `None` for a species without one.
    fn learning_rate(&self) -> Option<f32> {
        None
    }
    /// One transition, credited this species' way. `next_action` is what was
    /// taken next — on-policy species need it, off-policy ones ignore it.
    fn credit(
        &mut self,
        key: Key,
        action: usize,
        reward: f32,
        next: Key,
        next_action: Option<usize>,
        done: bool,
    );
    fn end_episode(&mut self) {}
    fn set_epsilon(&mut self, epsilon: f32);
    fn table_size(&self) -> usize;

    /// True for Q, SARSA, Q(λ) — their update reads the next state's value.
    /// False for Monte-Carlo, which learns nothing per transition and computes
    /// the full return at `end_episode`.
    ///
    /// # Why the trait must know
    ///
    /// [`Taught::replay_trace`] replays a sealed trajectory. **Its order is not
    /// neutral, and it is neutral only for Monte-Carlo.** In FORWARD order one
    /// pass propagates the value by only ONE step from the terminal: a
    /// twelve-segment relay would need twelve. In BACKWARD order a single pass
    /// carries it along the whole trajectory.
    fn bootstraps(&self) -> bool {
        true
    }
}

impl Credit for QAgent<Key> {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize {
        QAgent::decide_among(self, key, legal)
    }
    fn nudge(&mut self, key: &Key, up: usize, down: usize, delta: f32) -> Option<f32> {
        Some(QAgent::nudge(self, key, up, down, delta))
    }
    fn learning_rate(&self) -> Option<f32> {
        Some(QAgent::learning_rate(self))
    }
    fn quicken(&mut self, key: &Key, factor: f32) -> bool {
        QAgent::quicken(self, key, factor);
        true
    }
    fn quickened_states(&self) -> usize {
        QAgent::quickened_states(self)
    }
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize {
        QAgent::greedy_among(self, key, legal)
    }
    fn decide_among_regard(&mut self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        QAgent::decide_among_regard(self, key, legal, regard)
    }
    fn greedy_among_regard(&self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        QAgent::greedy_among_regard(self, key, legal, regard)
    }
    fn has_regard(&self) -> bool {
        true
    }
    fn knows(&self, key: &Key) -> bool {
        QAgent::knows(self, key)
    }
    fn best_value(&self, key: &Key) -> Option<f32> {
        QAgent::best_value(self, key)
    }
    fn spread(&self, key: &Key) -> Option<f32> {
        QAgent::spread(self, key)
    }
    fn on_policy(&self) -> bool {
        false
    }
    /// Off-policy: the target takes the max over next actions, so it is SOUND
    /// on a trajectory this agent did not generate. `next_action` is ignored,
    /// and that is exactly why Q is the species a lesson should suit.
    fn credit(&mut self, key: Key, a: usize, r: f32, next: Key, _na: Option<usize>, done: bool) {
        QAgent::observe(self, &key, a, r, &next, done);
    }
    fn set_epsilon(&mut self, e: f32) {
        QAgent::set_epsilon(self, e);
    }
    fn table_size(&self) -> usize {
        QAgent::q_table_size(self)
    }
}

impl Credit for McAgent<Key> {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize {
        McAgent::decide_among(self, key, legal)
    }
    fn nudge(&mut self, key: &Key, up: usize, down: usize, delta: f32) -> Option<f32> {
        Some(McAgent::nudge(self, key, up, down, delta))
    }
    fn learning_rate(&self) -> Option<f32> {
        Some(McAgent::learning_rate(self))
    }
    fn quicken(&mut self, key: &Key, factor: f32) -> bool {
        McAgent::quicken(self, key, factor);
        true
    }
    fn quickened_states(&self) -> usize {
        McAgent::quickened_states(self)
    }
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize {
        McAgent::greedy_among(self, key, legal)
    }
    fn decide_among_regard(&mut self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        McAgent::decide_among_regard(self, key, legal, regard)
    }
    fn greedy_among_regard(&self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        McAgent::greedy_among_regard(self, key, legal, regard)
    }
    fn has_regard(&self) -> bool {
        true
    }
    fn knows(&self, key: &Key) -> bool {
        McAgent::knows(self, key)
    }
    fn best_value(&self, key: &Key) -> Option<f32> {
        McAgent::best_value(self, key)
    }
    fn spread(&self, key: &Key) -> Option<f32> {
        McAgent::spread(self, key)
    }
    /// Whole-episode credit: the transition is only recorded, and the return is
    /// computed backwards at `end_episode`. Teaching MC therefore needs **no new
    /// learning code at all** — `end_episode` already IS the MC backward pass.
    fn credit(&mut self, key: Key, a: usize, r: f32, _n: Key, _na: Option<usize>, _done: bool) {
        McAgent::record(self, key, a, r);
    }
    fn bootstraps(&self) -> bool {
        false
    }
    fn end_episode(&mut self) {
        McAgent::end_episode(self);
    }
    fn set_epsilon(&mut self, e: f32) {
        McAgent::set_epsilon(self, e);
    }
    fn table_size(&self) -> usize {
        McAgent::q_table_size(self)
    }
}

impl Credit for SarsaAgent<Key> {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize {
        SarsaAgent::decide_among(self, key, legal)
    }
    fn nudge(&mut self, key: &Key, up: usize, down: usize, delta: f32) -> Option<f32> {
        Some(SarsaAgent::nudge(self, key, up, down, delta))
    }
    fn learning_rate(&self) -> Option<f32> {
        Some(SarsaAgent::learning_rate(self))
    }
    fn quicken(&mut self, key: &Key, factor: f32) -> bool {
        SarsaAgent::quicken(self, key, factor);
        true
    }
    fn quickened_states(&self) -> usize {
        SarsaAgent::quickened_states(self)
    }
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize {
        SarsaAgent::greedy_among(self, key, legal)
    }
    fn decide_among_regard(&mut self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        SarsaAgent::decide_among_regard(self, key, legal, regard)
    }
    fn greedy_among_regard(&self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        SarsaAgent::greedy_among_regard(self, key, legal, regard)
    }
    fn has_regard(&self) -> bool {
        true
    }
    fn knows(&self, key: &Key) -> bool {
        SarsaAgent::knows(self, key)
    }
    fn best_value(&self, key: &Key) -> Option<f32> {
        SarsaAgent::best_value(self, key)
    }
    fn spread(&self, key: &Key) -> Option<f32> {
        SarsaAgent::spread(self, key)
    }
    /// It is fed the teacher's next action anyway, because that is what
    /// on-policy credit *means* on a replayed trajectory. Substituting the
    /// student's own next action would quietly turn SARSA into something else
    /// and destroy the comparison with Q.
    fn credit(&mut self, key: Key, a: usize, r: f32, next: Key, na: Option<usize>, done: bool) {
        SarsaAgent::record(self, key, a, r, next, done);
        if let Some(na) = na {
            SarsaAgent::complete_pending(self, na);
        }
    }
    fn forced(&mut self, action: usize) {
        SarsaAgent::complete_pending(self, action);
    }
    fn end_episode(&mut self) {
        SarsaAgent::end_episode(self);
    }
    fn set_epsilon(&mut self, e: f32) {
        SarsaAgent::set_epsilon(self, e);
    }
    fn table_size(&self) -> usize {
        SarsaAgent::q_table_size(self)
    }
}

impl Credit for SarsaLambdaAgent<Key> {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize {
        SarsaLambdaAgent::decide_among(self, key, legal)
    }
    fn nudge(&mut self, key: &Key, up: usize, down: usize, delta: f32) -> Option<f32> {
        Some(SarsaLambdaAgent::nudge(self, key, up, down, delta))
    }
    fn learning_rate(&self) -> Option<f32> {
        Some(SarsaLambdaAgent::learning_rate(self))
    }
    fn quicken(&mut self, key: &Key, factor: f32) -> bool {
        SarsaLambdaAgent::quicken(self, key, factor);
        true
    }
    fn quickened_states(&self) -> usize {
        SarsaLambdaAgent::quickened_states(self)
    }
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize {
        SarsaLambdaAgent::greedy_among(self, key, legal)
    }
    fn decide_among_regard(&mut self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        SarsaLambdaAgent::decide_among_regard(self, key, legal, regard)
    }
    fn greedy_among_regard(&self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        SarsaLambdaAgent::greedy_among_regard(self, key, legal, regard)
    }
    fn has_regard(&self) -> bool {
        true
    }
    fn knows(&self, key: &Key) -> bool {
        SarsaLambdaAgent::knows(self, key)
    }
    fn best_value(&self, key: &Key) -> Option<f32> {
        SarsaLambdaAgent::best_value(self, key)
    }
    fn spread(&self, key: &Key) -> Option<f32> {
        SarsaLambdaAgent::spread(self, key)
    }
    fn on_policy(&self) -> bool {
        true
    }
    fn credit(&mut self, key: Key, a: usize, r: f32, next: Key, na: Option<usize>, done: bool) {
        SarsaLambdaAgent::record(self, key, a, r, next, done);
        if let Some(na) = na {
            SarsaLambdaAgent::complete_pending(self, na);
        }
    }
    fn forced(&mut self, action: usize) {
        SarsaLambdaAgent::complete_pending(self, action);
    }
    fn end_episode(&mut self) {
        SarsaLambdaAgent::end_episode(self);
    }
    fn set_epsilon(&mut self, e: f32) {
        SarsaLambdaAgent::set_epsilon(self, e);
    }
    fn table_size(&self) -> usize {
        SarsaLambdaAgent::q_table_size(self)
    }
}

impl Credit for QLambdaAgent<Key> {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize {
        QLambdaAgent::decide_among(self, key, legal)
    }
    fn nudge(&mut self, key: &Key, up: usize, down: usize, delta: f32) -> Option<f32> {
        Some(QLambdaAgent::nudge(self, key, up, down, delta))
    }
    fn learning_rate(&self) -> Option<f32> {
        Some(QLambdaAgent::learning_rate(self))
    }
    fn quicken(&mut self, key: &Key, factor: f32) -> bool {
        QLambdaAgent::quicken(self, key, factor);
        true
    }
    fn quickened_states(&self) -> usize {
        QLambdaAgent::quickened_states(self)
    }
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize {
        QLambdaAgent::greedy_among(self, key, legal)
    }
    fn decide_among_regard(&mut self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        QLambdaAgent::decide_among_regard(self, key, legal, regard)
    }
    fn greedy_among_regard(&self, key: &Key, legal: &[usize], regard: Option<&[f32]>) -> usize {
        QLambdaAgent::greedy_among_regard(self, key, legal, regard)
    }
    fn has_regard(&self) -> bool {
        true
    }
    fn knows(&self, key: &Key) -> bool {
        QLambdaAgent::knows(self, key)
    }
    fn best_value(&self, key: &Key) -> Option<f32> {
        QLambdaAgent::best_value(self, key)
    }
    fn spread(&self, key: &Key) -> Option<f32> {
        QLambdaAgent::spread(self, key)
    }
    /// Watkins: off-policy, like Q — same extinction.
    fn on_policy(&self) -> bool {
        false
    }
    /// Eligibility traces: credit between one-step TD and the whole episode.
    fn credit(&mut self, key: Key, a: usize, r: f32, next: Key, _na: Option<usize>, done: bool) {
        QLambdaAgent::observe(self, &key, a, r, &next, done);
    }
    fn end_episode(&mut self) {
        QLambdaAgent::end_episode(self);
    }
    fn set_epsilon(&mut self, e: f32) {
        QLambdaAgent::set_epsilon(self, e);
    }
    fn table_size(&self) -> usize {
        QLambdaAgent::q_table_size(self)
    }
}

impl Credit for ActorCriticAgent<Key> {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize {
        ActorCriticAgent::decide_among(self, key, legal)
    }
    fn nudge(&mut self, key: &Key, up: usize, down: usize, delta: f32) -> Option<f32> {
        Some(ActorCriticAgent::nudge(self, key, up, down, delta))
    }
    fn learning_rate(&self) -> Option<f32> {
        Some(ActorCriticAgent::learning_rate(self))
    }
    fn quicken(&mut self, key: &Key, factor: f32) -> bool {
        ActorCriticAgent::quicken(self, key, factor);
        true
    }
    fn quickened_states(&self) -> usize {
        ActorCriticAgent::quickened_states(self)
    }
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize {
        ActorCriticAgent::greedy_among(self, key, legal)
    }
    fn has_regard(&self) -> bool {
        false
    }
    /// ```text
    /// Q  : knows = false   spread = Some(0.1)
    /// AC : knows = true    spread = Some(0.1)
    /// ```
    fn knows(&self, key: &Key) -> bool {
        ActorCriticAgent::knows(self, key)
    }
    fn best_value(&self, key: &Key) -> Option<f32> {
        ActorCriticAgent::best_value(self, key)
    }
    fn spread(&self, key: &Key) -> Option<f32> {
        ActorCriticAgent::spread(self, key)
    }
    fn on_policy(&self) -> bool {
        true
    }
    fn credit(&mut self, key: Key, a: usize, r: f32, next: Key, _na: Option<usize>, done: bool) {
        ActorCriticAgent::observe(self, &key, a, r, &next, done);
    }
    fn bootstraps(&self) -> bool {
        true
    }
    fn end_episode(&mut self) {
        ActorCriticAgent::end_episode(self);
    }
    fn set_epsilon(&mut self, e: f32) {
        ActorCriticAgent::set_epsilon(self, e);
    }
    fn table_size(&self) -> usize {
        ActorCriticAgent::q_table_size(self)
    }
}

impl Credit for BcAgent<Key> {
    fn decide_among(&mut self, key: &Key, legal: &[usize]) -> usize {
        BcAgent::decide_among(self, key, legal)
    }
    fn greedy_among(&self, key: &Key, legal: &[usize]) -> usize {
        BcAgent::greedy_among(self, key, legal)
    }
    /// BC credits NOTHING: it records the demonstrated action and ignores
    /// reward, next state, and next action. The "credit" is the action itself.
    fn credit(
        &mut self,
        key: Key,
        action: usize,
        _r: f32,
        _next: Key,
        _na: Option<usize>,
        _done: bool,
    ) {
        BcAgent::observe(self, &key, action, 0.0, &key, false);
    }
    fn set_epsilon(&mut self, _e: f32) {}
    fn table_size(&self) -> usize {
        BcAgent::table_size(self)
    }
}

#[cfg(test)]
mod the_green_may_still_call {
    use super::*;

    fn key(a: i8, b: i8) -> Key {
        vec![a, b]
    }

    #[test]
    fn an_untouched_row_does_not_know_and_a_touched_one_does() {
        let mut ac = ActorCriticAgent::<Key>::new(4, 11);
        assert!(!Credit::knows(&ac, &key(1, 2)), "guard failed");
        Credit::credit(&mut ac, key(1, 2), 0, 1.0, key(1, 3), None, true);
        assert!(Credit::knows(&ac, &key(1, 2)), "guard failed");
        assert!(!Credit::knows(&ac, &key(9, 9)), "guard failed");
    }

    #[test]
    fn a_failure_teaches_both_the_same_and_knows_says_the_opposite() {
        let mut q = QAgent::<Key>::new(4, 11);
        let mut ac = ActorCriticAgent::<Key>::new(4, 11);
        Credit::credit(&mut q, key(1, 2), 0, -1.0, key(1, 3), None, true);
        Credit::credit(&mut ac, key(1, 2), 0, -1.0, key(1, 3), None, true);

        let (sq, sa) = (
            Credit::spread(&q, &key(1, 2)),
            Credit::spread(&ac, &key(1, 2)),
        );
        assert!(
            sq.zip(sa).is_some_and(|(a, b)| (a - b).abs() < 1e-6),
            "guard failed: {sq:?} {sa:?}"
        );
        assert!(!Credit::knows(&q, &key(1, 2)), "guard failed");
        assert!(Credit::knows(&ac, &key(1, 2)), "guard failed");
    }

    #[test]
    fn a_real_success_closes_the_channel_under_both_readings() {
        let mut ac = ActorCriticAgent::<Key>::new(4, 11);
        Credit::credit(&mut ac, key(1, 2), 0, 1.0, key(1, 3), None, true);
        assert!(Credit::knows(&ac, &key(1, 2)), "guard failed");
        assert!(
            Credit::spread(&ac, &key(1, 2)).is_some_and(|s| s > 1e-6),
            "guard failed"
        );
        assert!(Credit::spread(&ac, &key(7, 7)).is_none(), "guard failed");
    }

    /// ```text
    /// la Différence  → écrit sur la ligne des préférences ; le CRITIQUE l'ignore
    /// l'Appel        → fait VIVRE le pas ; le critique évalue un état de plus
    /// ```
    #[test]
    fn the_call_is_lived_where_the_difference_is_only_written() {
        let saturated = || {
            let mut ac = ActorCriticAgent::<Key>::new(7, 11);
            for _ in 0..3 {
                Credit::credit(&mut ac, key(1, 2), 3, 255.0, key(1, 3), None, true);
            }
            ac
        };

        let pi = saturated().policy(&key(1, 2), &(0..7).collect::<Vec<_>>())[0];
        assert!(pi < 1e-6, "guard failed: {pi:e}");

        let fresh = key(5, 5);
        let (mut by_difference, mut by_call) = (saturated(), saturated());
        let valued_before = by_difference.valued_states();

        Credit::nudge(&mut by_difference, &fresh, 0, 3, 10.0);
        Credit::credit(&mut by_call, fresh.clone(), 0, 1.0, key(5, 6), None, true);

        for (name, ac) in [("the Difference", &by_difference), ("the Call", &by_call)] {
            assert!(
                Credit::spread(ac, &fresh).is_some_and(|s| s > 1e-6),
                "guard failed: {name}"
            );
        }

        assert_eq!(by_difference.valued_states(), valued_before, "guard failed");
        assert!(by_call.valued_states() > valued_before, "guard failed");
    }
}

#[cfg(test)]
mod what_a_mark_buys_in_the_green_s_own_currency {
    use super::*;

    fn key(a: i8, b: i8) -> Key {
        vec![a, b]
    }

    #[test]
    fn the_common_dose_barely_moves_the_draw_and_the_row_s_own_currency_does() {
        let legal: Vec<usize> = (0..7).collect();

        let vierge = || {
            let mut ac = ActorCriticAgent::<Key>::new(7, 11);
            for _ in 0..3 {
                Credit::credit(&mut ac, key(1, 2), 3, 255.0, key(1, 3), None, true);
            }
            ac
        };
        let ac = vierge();
        let ecart = Credit::spread(&ac, &key(1, 2)).expect("guard failed");
        let proba =
            |ac: &ActorCriticAgent<Key>, a: usize| -> f32 { ac.policy(&key(1, 2), &legal)[a] };

        let avant = proba(&ac, 0);

        let mut commune = vierge();
        Credit::nudge(&mut commune, &key(1, 2), 0, 1, 0.1 * 2.0);
        let gain_commun = proba(&commune, 0) / avant;

        let mut propre = vierge();
        Credit::nudge(&mut propre, &key(1, 2), 0, 1, 0.1 * ecart);
        let gain_propre = proba(&propre, 0) / avant;

        eprintln!("guard failed: {ecart:.3} {avant:.5} {gain_commun:.3} {gain_propre:.3}");

        let apres_propre = proba(&propre, 0);
        assert!(avant < 1e-6, "guard failed: {avant:e}");
        assert!(apres_propre < 1e-3, "guard failed: {apres_propre:e}");
        eprintln!("guard failed: {gain_commun:.3} {gain_propre:.3} {apres_propre:e}");
    }

    #[test]
    fn an_epsilon_greedy_actor_on_the_same_row_would_actually_live_the_mark() {
        let legal: Vec<usize> = (0..7).collect();
        let mut ac = ActorCriticAgent::<Key>::new(7, 11);
        for _ in 0..3 {
            Credit::credit(&mut ac, key(1, 2), 3, 255.0, key(1, 3), None, true);
        }
        Credit::nudge(&mut ac, &key(1, 2), 0, 1, 0.1 * 25.5);

        let softmax = ac.policy(&key(1, 2), &legal)[0];
        let epsilon = 0.1_f32;
        let e_greedy = epsilon / legal.len() as f32;

        eprintln!(
            "guard failed: {softmax:e} {e_greedy:.5} {:.3e}",
            f64::from(e_greedy) / f64::from(softmax)
        );

        assert!(
            e_greedy / softmax > 1e6,
            "guard failed: {:.3e}",
            f64::from(e_greedy) / f64::from(softmax)
        );
        assert!(e_greedy > 1e-3, "guard failed: {e_greedy:e}");
    }
}

#[cfg(test)]
mod what_a_trace_buys_on_a_relay {
    use super::*;

    fn key(a: i8, b: i8) -> Key {
        vec![a, b]
    }

    /// ```text
    /// s0 --a0--> s1 --a1--> s2 --a2--> ⌂   (r = 255 au dernier pas seulement)
    /// ```
    #[test]
    fn the_credit_reaches_the_giver_in_one_episode_only_with_a_trace() {
        let chain = [
            (key(0, 0), 0usize, key(0, 1), 0.0f32, false),
            (key(0, 1), 1, key(0, 2), 0.0, false),
            (key(0, 2), 2, key(0, 3), 255.0, true),
        ];

        let mut sans = SarsaAgent::<Key>::new(4, 11);
        let mut avec = QLambdaAgent::<Key>::new(4, 11, 0.9);

        let suivant = [Some(1usize), Some(2), None];
        for (i, (s, a, next, r, done)) in chain.iter().enumerate() {
            Credit::credit(
                &mut sans,
                s.clone(),
                *a,
                *r,
                next.clone(),
                suivant[i],
                *done,
            );
            Credit::credit(&mut avec, s.clone(), *a, *r, next.clone(), None, *done);
        }

        for (nom, v) in [
            ("SARSA", Credit::best_value(&sans, &key(0, 2))),
            ("Q(λ)", Credit::best_value(&avec, &key(0, 2))),
        ] {
            assert!(v.is_some_and(|x| x > 1e-6), "guard failed: {nom} {v:?}");
        }

        let donneur_sans = Credit::best_value(&sans, &key(0, 0)).unwrap_or(0.0);
        let donneur_avec = Credit::best_value(&avec, &key(0, 0)).unwrap_or(0.0);
        assert!(donneur_sans.abs() < 1e-6, "guard failed: {donneur_sans}");
        assert!(donneur_avec > 1e-6, "guard failed: {donneur_avec}");
    }

    #[test]
    fn at_lambda_zero_the_trace_buys_nothing() {
        let mut plat = QLambdaAgent::<Key>::new(4, 11, 0.0);
        Credit::credit(&mut plat, key(0, 0), 0, 0.0, key(0, 1), None, false);
        Credit::credit(&mut plat, key(0, 1), 1, 0.0, key(0, 2), None, false);
        Credit::credit(&mut plat, key(0, 2), 2, 255.0, key(0, 3), None, true);
        assert!(
            Credit::best_value(&plat, &key(0, 0)).unwrap_or(0.0).abs() < 1e-6,
            "guard failed"
        );
    }
}
