//! Vanilla tabular Q-learning baseline.

use gatherelay::rng::Rng;
use std::collections::HashMap;
use std::hash::Hash;

/// Default exploration rate.
pub const DEFAULT_EPSILON: f32 = 0.1;
/// Default learning rate.
pub const DEFAULT_LR: f32 = 0.1;
/// Default discount factor.
pub const DEFAULT_GAMMA: f32 = 0.95;

/// `decide_among` (the TRAINING path) breaks ties AT RANDOM, and says why fifty
/// lines below: *a deterministic argmax over the all-zero initial table turns
/// every non-ε step into the same fixed action — a systematic drift that can
/// starve whole regions of the state space (observed empirically on
/// FrozenLake).* That argument was measured.
///
/// `greedy_among` (the EXAM path) did the opposite, and nothing measured it:
/// strict `>` from `legal[0]`, so every tie fell on the first legal action. In
/// Gatherelay `legal` always opens with the four movements and pushes
/// `Harvest`/`Drop`/`PickUp` after them — so *every tie at the exam elected a
/// step, never a gesture*. Together with `q0 = 1.0` (which keeps untried
/// actions above every tried one) that held Q at exactly zero on all five
/// cells of the benchmark.
///
/// The default is [`TieBreak::First`] — the published numbers do not move
/// unless someone asks. Swept with `GATHER_TIE_BREAK`; see `BENCHMARK.md`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TieBreak {
    /// Keep the first legal action among the tied ones. The historical rule.
    #[default]
    First,
    /// Cut the tie by hashing the state: deterministic, but not always the
    /// same rank, so a tie no longer systematically elects a movement.
    StateHash,
}

/// Tabular Q-learning agent keyed by a hashable state.
pub struct QAgent<S: Hash + Eq + Clone> {
    q: HashMap<S, Vec<f32>>,
    n_actions: usize,
    epsilon: f32,
    learning_rate: f32,
    discount: f32,
    init_q: f32,
    rng_state: Rng,
    tie_break: TieBreak,
    quickened: HashMap<S, f32>,
}

impl<S: Hash + Eq + Clone> QAgent<S> {
    /// # Why a tabular learner needs one too
    ///
    /// Generational changeover replaces an agent with a NOVICE, and the only
    /// knowledge meant to survive is what the elder left behind. One family of
    /// learners could bequeath — a sealed, re-derivable memory — and the others
    /// started from an empty table. That made the transmission result a
    /// DEFINITION rather than a comparison: of course only the one mechanism
    /// that has a legacy transmits anything.
    ///
    /// This is the legacy in a tabular learner's own currency: everything the
    /// elder learned, exactly as it learned it. It is in fact the STRONGER
    /// bequest of the two — a perfect copy against a re-derivation — which is
    /// what makes the comparison worth running:
    ///
    /// > **Does a sealed, re-derivable memory transmit better than a copied
    /// > table?**
    ///
    /// The prediction is mechanical rather than hopeful. A table indexes states
    /// that were VISITED, so an heir knows only where its elder walked; under a
    /// resampled layout the exam states are new and the inheritance is mute.
    /// A memory elected by RESEMBLANCE speaks on states never seen. If the copy
    /// wins anyway, the thesis is refuted — and that is the point of measuring
    /// it against the strongest legacy the rival can have, not the weakest.
    pub fn bequeath_to(&self, heir: &mut Self) {
        heir.q = self.q.clone();
    }

    /// How many states this agent's table holds — the size of what it can pass
    /// on, and the natural denominator when reading what an heir does with it.
    pub fn table_size(&self) -> usize {
        self.q.len()
    }

    /// Create an agent with `n_actions` and the given RNG seed.
    pub fn new(n_actions: usize, seed: u64) -> Self {
        Self {
            q: HashMap::new(),
            n_actions,
            epsilon: DEFAULT_EPSILON,
            learning_rate: DEFAULT_LR,
            discount: DEFAULT_GAMMA,
            init_q: 0.0,
            // Xorshift state must be non-zero.
            rng_state: Rng::seeded(seed),
            tie_break: TieBreak::default(),
            quickened: HashMap::new(),
        }
    }

    /// Marks compound (`factor` multiplies what is already there) and nothing
    /// clamps them — the bound is the ledger, which allows a pair two marks and
    /// a colour eighteen. A non-finite or non-positive factor is refused rather
    /// than stored: a rate that is not a rate would silently freeze a row.
    pub fn quicken(&mut self, state: &S, factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        *self.quickened.entry(state.clone()).or_insert(1.0) *= factor;
    }

    pub fn lr_on(&self, state: &S) -> f32 {
        match self.quickened.get(state) {
            Some(&f) => self.learning_rate * f,
            None => self.learning_rate,
        }
    }

    pub fn quickened_states(&self) -> usize {
        self.quickened.len()
    }

    /// Optimistic initialization: unseen `(state, action)` pairs start at
    /// `q0` instead of 0, pushing systematic exploration of the untried.
    pub fn with_optimistic_init(mut self, q0: f32) -> Self {
        self.init_q = q0;
        self
    }

    /// How the EXAM cuts a tie — see [`TieBreak`]. Default: [`TieBreak::First`].
    pub fn with_tie_break(mut self, tie_break: TieBreak) -> Self {
        self.tie_break = tie_break;
        self
    }

    /// Set the exploration rate (0 = fully greedy).
    pub fn set_epsilon(&mut self, epsilon: f32) {
        self.epsilon = epsilon;
    }

    /// Current exploration rate.
    pub fn epsilon(&self) -> f32 {
        self.epsilon
    }

    /// ε-greedy action selection over the full action set.
    pub fn decide(&mut self, state: &S) -> usize {
        let all: Vec<usize> = (0..self.n_actions).collect();
        self.decide_among(state, &all)
    }

    /// ε-greedy restricted to `legal` actions (action masking). Falls back
    /// to the full set if `legal` is empty.
    pub fn decide_among(&mut self, state: &S, legal: &[usize]) -> usize {
        if legal.is_empty() {
            return (self.next_u32() as usize) % self.n_actions;
        }
        // Explore when ε fires, or on unseen states without optimistic init
        // (with optimistic init, greedy over unseen = systematic optimism).
        let unseen_without_optimism = !self.q.contains_key(state) && self.init_q == 0.0;
        if self.next_f32() < self.epsilon || unseen_without_optimism {
            return legal[(self.next_u32() as usize) % legal.len()];
        }
        // Exploit with RANDOM tie-breaking: a deterministic argmax over the
        // all-zero initial table turns every non-ε step into the same fixed
        // action — a systematic drift that can starve whole regions of the
        // state space (observed empirically on FrozenLake).
        let qs = self.q.get(state);
        let value = |a: usize| qs.and_then(|v| v.get(a)).copied().unwrap_or(self.init_q);
        let best = legal
            .iter()
            .copied()
            .map(value)
            .fold(f32::NEG_INFINITY, f32::max);
        let ties: Vec<usize> = legal
            .iter()
            .copied()
            .filter(|&a| (value(a) - best).abs() < 1e-9)
            .collect();
        ties[(self.next_u32() as usize) % ties.len().max(1)]
    }

    /// `false` means "I do not manage in this state": the pupil's own
    /// distress predicate, derived from its OWN table — no chosen threshold,
    /// zero being the additive identity of return, not a tuned constant.
    pub fn knows(&self, state: &S) -> bool {
        match self.q.get(state) {
            Some(row) => row.iter().any(|&v| v > 0.0),
            None => self.init_q > 0.0,
        }
    }

    /// `up ≻ down` on `state`: `+delta/2` on `up`, `−delta/2` on `down`, and the
    /// row's SUM is unchanged. This is the one unit a model of transmission
    /// allows a teacher to hand over: *a signed difference between two
    /// dimensions — never a value on one.* Two consequences that are the point:
    ///
    /// * the row's LEVEL does not move, so whatever the pupil believes of the
    ///   unknown (`init_q`, optimism or zero) is left exactly as it was — the
    ///   channel cannot recreate P2, where a regime posed for the call broke SARSA;
    /// * only the ORDER of two actions changes, and the pupil's own `decide_among`
    ///   still chooses: what is handed over is a preference, not a gesture.
    ///
    /// An absent row is created at `init_q` first, so the difference lands on the
    /// same ground every other credit lands on. `up == down` writes nothing.
    ///
    /// Returns the row's sum after the write, for the guard that holds `Σδ = 0`.
    pub fn nudge(&mut self, state: &S, up: usize, down: usize, delta: f32) -> f32 {
        let init = self.init_q;
        let n = self.n_actions;
        let row = self.q.entry(state.clone()).or_insert_with(|| vec![init; n]);
        if up != down && up < n && down < n {
            row[up] += delta / 2.0;
            row[down] -= delta / 2.0;
        }
        row.iter().sum()
    }

    /// The pupil's own learning rate — the one scale a difference may be
    /// expressed in without becoming a constant of the teacher's choosing.
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn best_value(&self, state: &S) -> Option<f32> {
        self.q
            .get(state)
            .map(|row| row.iter().copied().fold(f32::NEG_INFINITY, f32::max))
    }

    pub fn spread(&self, state: &S) -> Option<f32> {
        self.q.get(state).map(|row| {
            let hi = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lo = row.iter().copied().fold(f32::INFINITY, f32::min);
            if hi.is_finite() && lo.is_finite() {
                hi - lo
            } else {
                0.0
            }
        })
    }

    /// Greedy action over the full action set.
    pub fn greedy(&self, state: &S) -> usize {
        let all: Vec<usize> = (0..self.n_actions).collect();
        self.greedy_among(state, &all)
    }

    /// Greedy action restricted to `legal` actions. Unseen states score every
    /// action at `init_q`; ties are cut by [`TieBreak`] — by default toward the
    /// first legal action, which is what the published numbers were measured
    /// under and what the doc-comment on `TieBreak` explains at length.
    pub fn greedy_among(&self, state: &S, legal: &[usize]) -> usize {
        if legal.is_empty() {
            return 0;
        }
        let qs = self.q.get(state);
        let value = |a: usize| qs.and_then(|v| v.get(a)).copied().unwrap_or(self.init_q);
        let mut best = legal[0];
        for &a in &legal[1..] {
            if value(a) > value(best) {
                best = a;
            }
        }
        if self.tie_break == TieBreak::First {
            return best;
        }
        let top = value(best);
        let ties: Vec<usize> = legal
            .iter()
            .copied()
            .filter(|&a| (value(a) - top).abs() < 1e-9)
            .collect();
        if ties.len() < 2 {
            return best;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        state.hash(&mut h);
        ties[(std::hash::Hasher::finish(&h) as usize) % ties.len()]
    }

    pub fn greedy_among_regard(&self, state: &S, legal: &[usize], regard: Option<&[f32]>) -> usize {
        let Some(r) = regard else {
            return self.greedy_among(state, legal);
        };
        if legal.is_empty() {
            return 0;
        }
        let qs = self.q.get(state);
        let value = |a: usize| qs.and_then(|v| v.get(a)).copied().unwrap_or(self.init_q);
        let top = legal
            .iter()
            .copied()
            .map(value)
            .fold(f32::NEG_INFINITY, f32::max);
        let ties: Vec<usize> = legal
            .iter()
            .copied()
            .filter(|&a| (value(a) - top).abs() < 1e-9)
            .collect();
        if ties.len() < 2 {
            return self.greedy_among(state, legal);
        }
        let pref = |a: usize| r.get(a).copied().unwrap_or(0.0);
        let best_pref = ties
            .iter()
            .copied()
            .map(pref)
            .fold(f32::NEG_INFINITY, f32::max);
        let by_regard: Vec<usize> = ties
            .iter()
            .copied()
            .filter(|&a| (pref(a) - best_pref).abs() < 1e-9)
            .collect();
        if by_regard.len() == ties.len() {
            // The regard is silent here: the ordinary rule.
            return self.greedy_among(state, legal);
        }
        // Among what the regard prefers, the ordinary rule cuts what remains.
        self.greedy_among(state, &by_regard)
    }

    /// **A blank row IS a tie** — every action at `init_q`. Without a regard the
    /// pupil draws there (`decide_among`); with one, it looks first: *the regard
    /// is what one sees before one knows.* The row stays blank (`knows` false),
    /// nothing is written, and the pupil's own experience overrides the regard
    /// the moment the row differentiates. Same RNG consumption on both paths.
    pub fn decide_among_regard(
        &mut self,
        state: &S,
        legal: &[usize],
        regard: Option<&[f32]>,
    ) -> usize {
        let Some(r) = regard else {
            return self.decide_among(state, legal);
        };
        if legal.is_empty() {
            return (self.next_u32() as usize) % self.n_actions;
        }
        if self.next_f32() < self.epsilon {
            return legal[(self.next_u32() as usize) % legal.len()];
        }
        let qs = self.q.get(state);
        let value = |a: usize| qs.and_then(|v| v.get(a)).copied().unwrap_or(self.init_q);
        let best = legal
            .iter()
            .copied()
            .map(value)
            .fold(f32::NEG_INFINITY, f32::max);
        let ties: Vec<usize> = legal
            .iter()
            .copied()
            .filter(|&a| (value(a) - best).abs() < 1e-9)
            .collect();
        let pref = |a: usize| r.get(a).copied().unwrap_or(0.0);
        let best_pref = ties
            .iter()
            .copied()
            .map(pref)
            .fold(f32::NEG_INFINITY, f32::max);
        let by_regard: Vec<usize> = ties
            .iter()
            .copied()
            .filter(|&a| (pref(a) - best_pref).abs() < 1e-9)
            .collect();
        // The same random cut as `decide_among`, over what the regard leaves.
        by_regard[(self.next_u32() as usize) % by_regard.len().max(1)]
    }

    /// Standard Q-learning update. `terminated` suppresses bootstrapping.
    pub fn observe(
        &mut self,
        state: &S,
        action: usize,
        reward: f32,
        next_state: &S,
        terminated: bool,
    ) {
        let max_next = if terminated {
            0.0
        } else {
            self.q
                .get(next_state)
                .and_then(|qs| {
                    qs.iter()
                        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                        .copied()
                })
                .unwrap_or(self.init_q)
        };
        let init = self.init_q;
        let lr = self.lr_on(state);
        let entry = self
            .q
            .entry(state.clone())
            .or_insert_with(|| vec![init; self.n_actions]);
        if action < entry.len() {
            entry[action] = entry[action] * (1.0 - lr) + lr * (reward + self.discount * max_next);
        }
    }

    /// Number of distinct states visited.
    pub fn q_table_size(&self) -> usize {
        self.q.len()
    }

    /// Number of actions this agent was built for.
    pub fn n_actions(&self) -> usize {
        self.n_actions
    }

    fn next_u32(&mut self) -> u32 {
        self.rng_state.next_u32()
    }

    fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }
}

pub struct McAgent<S: Hash + Eq + Clone> {
    q: QAgent<S>,
    episode: Vec<(S, usize, f32)>,
}

/// `McAgent`, `SarsaAgent` and `QLambdaAgent` wrap a `QAgent` and each spelled these
/// ten out: thirty one-line bodies, identical to the character. What they do NOT share
/// is `new`, `decide_among` and `end_episode` — which is exactly right, since those are
/// the three places a credit rule lives. *A macro that swallowed those would erase the
/// only difference between the agents.*
macro_rules! delegates_to_its_q {
    ($agent:ident) => {
        impl<S: Hash + Eq + Clone> $agent<S> {
            pub fn bequeath_to(&self, heir: &mut Self) {
                self.q.bequeath_to(&mut heir.q);
            }

            pub fn best_value(&self, state: &S) -> Option<f32> {
                self.q.best_value(state)
            }
            pub fn spread(&self, state: &S) -> Option<f32> {
                self.q.spread(state)
            }
            pub fn nudge(&mut self, state: &S, up: usize, down: usize, delta: f32) -> f32 {
                self.q.nudge(state, up, down, delta)
            }
            /// See [`QAgent::learning_rate`].
            pub fn learning_rate(&self) -> f32 {
                self.q.learning_rate()
            }
            pub fn quicken(&mut self, state: &S, factor: f32) {
                self.q.quicken(state, factor)
            }
            pub fn quickened_states(&self) -> usize {
                self.q.quickened_states()
            }
            pub fn greedy_among_regard(
                &self,
                state: &S,
                legal: &[usize],
                regard: Option<&[f32]>,
            ) -> usize {
                self.q.greedy_among_regard(state, legal, regard)
            }
            /// Greedy over `legal` actions.
            pub fn greedy_among(&self, state: &S, legal: &[usize]) -> usize {
                self.q.greedy_among(state, legal)
            }

            pub fn knows(&self, state: &S) -> bool {
                self.q.knows(state)
            }

            /// Number of actions this agent was built for.
            pub fn n_actions(&self) -> usize {
                self.q.n_actions()
            }

            /// Number of distinct states visited.
            pub fn q_table_size(&self) -> usize {
                self.q.q_table_size()
            }

            /// Set the exploration rate.
            pub fn set_epsilon(&mut self, epsilon: f32) {
                self.q.set_epsilon(epsilon);
            }

            /// States held — the size of what can be passed on.
            pub fn table_size(&self) -> usize {
                self.q.table_size()
            }

            /// Optimistic initialization (see [`QAgent::with_optimistic_init`]).
            pub fn with_optimistic_init(mut self, q0: f32) -> Self {
                self.q = self.q.with_optimistic_init(q0);
                self
            }

            /// How the EXAM cuts a tie (see [`TieBreak`]).
            pub fn with_tie_break(mut self, tie_break: TieBreak) -> Self {
                self.q = self.q.with_tie_break(tie_break);
                self
            }
        }
    };
}

pub struct ActorCriticAgent<S: Hash + Eq + Clone> {
    q: QAgent<S>,
    v: HashMap<S, f32>,
}

impl<S: Hash + Eq + Clone> ActorCriticAgent<S> {
    pub fn new(n_actions: usize, seed: u64) -> Self {
        Self {
            q: QAgent::new(n_actions, seed),
            v: HashMap::new(),
        }
    }

    pub(crate) fn policy(&self, state: &S, legal: &[usize]) -> Vec<f32> {
        let row = self.q.q.get(state);
        let pref = |a: usize| row.and_then(|r| r.get(a)).copied().unwrap_or(0.0);
        let top = legal.iter().fold(f32::NEG_INFINITY, |m, &a| m.max(pref(a)));
        let mut w: Vec<f32> = legal.iter().map(|&a| (pref(a) - top).exp()).collect();
        let z: f32 = w.iter().sum();
        if z > 0.0 && z.is_finite() {
            for x in &mut w {
                *x /= z;
            }
        } else {
            let u = 1.0 / legal.len().max(1) as f32;
            w.iter_mut().for_each(|x| *x = u);
        }
        w
    }

    pub fn decide_among(&mut self, state: &S, legal: &[usize]) -> usize {
        if legal.is_empty() {
            return 0;
        }
        if gatherelay::hatch::value("GATHER_AC_ACTOR", &["greedy"]) == "greedy" {
            let epsilon = self.q.epsilon();
            if self.q.next_f32() < epsilon {
                let i = (self.q.next_f32() * legal.len() as f32) as usize;
                return legal[i.min(legal.len() - 1)];
            }
            return self.q.greedy_among(state, legal);
        }
        let w = self.policy(state, legal);
        let mut u = self.q.next_f32();
        for (i, &a) in legal.iter().enumerate() {
            u -= w[i];
            if u <= 0.0 {
                return a;
            }
        }
        *legal.last().expect("non vide")
    }

    /// ```text
    /// δ        = r + γ·V[s'] − V[s]          (bootstrapé : il corrige à CHAQUE pas)
    /// V[s]    += α·δ
    /// H[s,a]  += α·δ·(1 − π(a|s))            et  H[s,a'] −= α·δ·π(a'|s)
    /// ```
    pub fn observe(&mut self, state: &S, action: usize, reward: f32, next: &S, done: bool) {
        let lr = self.q.lr_on(state);
        let v_s = self.v.get(state).copied().unwrap_or(0.0);
        let v_next = if done {
            0.0
        } else {
            self.v.get(next).copied().unwrap_or(0.0)
        };
        let delta = reward + self.q.discount * v_next - v_s;
        self.v.insert(state.clone(), v_s + lr * delta);

        let all: Vec<usize> = (0..self.q.n_actions).collect();
        let pi = self.policy(state, &all);
        let init = self.q.init_q;
        let n = self.q.n_actions;
        let row = self
            .q
            .q
            .entry(state.clone())
            .or_insert_with(|| vec![init; n]);
        for a in 0..n.min(row.len()) {
            let indicator = if a == action { 1.0 } else { 0.0 };
            row[a] += lr * delta * (indicator - pi[a]);
        }
    }

    pub fn end_episode(&mut self) {}

    pub fn valued_states(&self) -> usize {
        self.v.len()
    }
}

delegates_to_its_q!(ActorCriticAgent);
delegates_to_its_q!(McAgent);
delegates_to_its_q!(SarsaAgent);
delegates_to_its_q!(QLambdaAgent);
delegates_to_its_q!(SarsaLambdaAgent);

impl<S: Hash + Eq + Clone> McAgent<S> {
    /// Create an agent with `n_actions` and the given RNG seed.
    pub fn new(n_actions: usize, seed: u64) -> Self {
        Self {
            q: QAgent::new(n_actions, seed),
            episode: Vec::new(),
        }
    }

    /// ε-greedy over `legal` actions.
    pub fn decide_among(&mut self, state: &S, legal: &[usize]) -> usize {
        self.q.decide_among(state, legal)
    }

    pub fn decide_among_regard(
        &mut self,
        state: &S,
        legal: &[usize],
        regard: Option<&[f32]>,
    ) -> usize {
        self.q.decide_among_regard(state, legal, regard)
    }

    /// Record a transition into the episode buffer (no learning yet).
    pub fn record(&mut self, state: S, action: usize, reward: f32) {
        self.episode.push((state, action, reward));
    }

    /// Every-visit Monte-Carlo update over the buffered episode:
    /// `Q(s_t, a_t) ← (1-lr)·Q + lr·G_t` with `G_t = r_t + γ·G_{t+1}`.
    pub fn end_episode(&mut self) {
        let mut g = 0.0f32;
        let episode = std::mem::take(&mut self.episode);
        // Walk backward so each step sees the return from its own time on.
        let mut updates: Vec<(S, usize, f32)> = Vec::with_capacity(episode.len());
        for (state, action, reward) in episode.into_iter().rev() {
            g = reward + self.q.discount * g;
            updates.push((state, action, g));
        }
        for (state, action, g_t) in updates {
            let init = self.q.init_q;
            let lr = self.q.lr_on(&state);
            let entry = self
                .q
                .q
                .entry(state)
                .or_insert_with(|| vec![init; self.q.n_actions]);
            if action < entry.len() {
                entry[action] = entry[action] * (1.0 - lr) + lr * g_t;
            }
        }
    }
}

/// On-policy SARSA agent. The update uses the action *actually chosen* at
/// the next step, so the pending transition is held until that choice is
/// made: call [`SarsaAgent::decide_among`] each step and the agent completes
/// the previous update internally; call [`SarsaAgent::end_episode`] to flush
/// the final (terminal) transition.
pub struct SarsaAgent<S: Hash + Eq + Clone> {
    q: QAgent<S>,
    /// Transition awaiting the next on-policy action: `(s, a, r, s')`.
    pending: Option<(S, usize, f32, S)>,
}

impl<S: Hash + Eq + Clone> SarsaAgent<S> {
    /// Create an agent with `n_actions` and the given RNG seed.
    pub fn new(n_actions: usize, seed: u64) -> Self {
        Self {
            q: QAgent::new(n_actions, seed),
            pending: None,
        }
    }

    /// ε-greedy over `legal`; completes the pending SARSA update with the
    /// chosen action (`Q(s,a) ← (1-lr)Q + lr(r + γ·Q(s',a'))`).
    pub fn decide_among(&mut self, state: &S, legal: &[usize]) -> usize {
        self.decide_among_regard(state, legal, None)
    }

    pub fn decide_among_regard(
        &mut self,
        state: &S,
        legal: &[usize],
        regard: Option<&[f32]>,
    ) -> usize {
        let action = self.q.decide_among_regard(state, legal, regard);
        if let Some((s, a, r, s_next)) = self.pending.take() {
            debug_assert!(s_next == *state);
            let next_q = self
                .q
                .q
                .get(&s_next)
                .and_then(|v| v.get(action))
                .copied()
                .unwrap_or(self.q.init_q);
            let init = self.q.init_q;
            let lr = self.q.lr_on(&s);
            let entry = self
                .q
                .q
                .entry(s)
                .or_insert_with(|| vec![init; self.q.n_actions]);
            if a < entry.len() {
                entry[a] = entry[a] * (1.0 - lr) + lr * (r + self.q.discount * next_q);
            }
        }
        action
    }

    /// Complete the pending SARSA update with an externally-imposed next
    /// action (demonstration pipelines where the tutor's action replaces
    /// the agent's own choice).  Called BEFORE `record` on the next tick.
    pub fn complete_pending(&mut self, next_action: usize) {
        if let Some((s, a, r, s_next)) = self.pending.take() {
            let next_q = self
                .q
                .q
                .get(&s_next)
                .and_then(|v| v.get(next_action))
                .copied()
                .unwrap_or(self.q.init_q);
            let init = self.q.init_q;
            let lr = self.q.lr_on(&s);
            let entry = self
                .q
                .q
                .entry(s)
                .or_insert_with(|| vec![init; self.q.n_actions]);
            if a < entry.len() {
                entry[a] = entry[a] * (1.0 - lr) + lr * (r + self.q.discount * next_q);
            }
        }
    }

    /// Record a transition; the update completes at the next `decide_among`
    /// (on-policy), or at `end_episode` for terminal transitions.
    pub fn record(
        &mut self,
        state: S,
        action: usize,
        reward: f32,
        next_state: S,
        terminated: bool,
    ) {
        if terminated {
            // Terminal: no next action, bootstrap is zero.
            let init = self.q.init_q;
            let lr = self.q.lr_on(&state);
            let entry = self
                .q
                .q
                .entry(state)
                .or_insert_with(|| vec![init; self.q.n_actions]);
            if action < entry.len() {
                entry[action] = entry[action] * (1.0 - lr) + lr * reward;
            }
            self.pending = None;
        } else {
            self.pending = Some((state, action, reward, next_state));
        }
    }

    /// Flush a dangling pending transition (episode truncation): treated as
    /// terminal-without-bootstrap.
    pub fn end_episode(&mut self) {
        if let Some((s, a, r, _)) = self.pending.take() {
            let init = self.q.init_q;
            let lr = self.q.lr_on(&s);
            let entry = self
                .q
                .q
                .entry(s)
                .or_insert_with(|| vec![init; self.q.n_actions]);
            if a < entry.len() {
                entry[a] = entry[a] * (1.0 - lr) + lr * r;
            }
        }
    }
}

/// Watkins Q(λ) agent: one-step Q-learning plus replacing eligibility
/// traces, cut on exploratory (non-greedy) actions. Bridges the credit
/// propagation gap between one-step TD and Monte-Carlo.
pub struct QLambdaAgent<S: Hash + Eq + Clone> {
    q: QAgent<S>,
    lambda: f32,
    /// Eligibility traces of the current episode.
    traces: HashMap<S, Vec<f32>>,
    /// Whether the last decided action was greedy (Watkins cut).
    last_was_greedy: bool,
}

impl<S: Hash + Eq + Clone> QLambdaAgent<S> {
    /// Create an agent with `n_actions`, RNG seed, and trace decay λ.
    pub fn new(n_actions: usize, seed: u64, lambda: f32) -> Self {
        Self {
            q: QAgent::new(n_actions, seed),
            lambda,
            traces: HashMap::new(),
            last_was_greedy: true,
        }
    }

    /// ε-greedy over `legal`, tracking greediness for the Watkins cut.
    /// Greediness is judged by VALUE (any tie with the max counts as greedy)
    /// so random tie-breaking does not spuriously cut the traces.
    pub fn decide_among(&mut self, state: &S, legal: &[usize]) -> usize {
        self.decide_among_regard(state, legal, None)
    }

    pub fn decide_among_regard(
        &mut self,
        state: &S,
        legal: &[usize],
        regard: Option<&[f32]>,
    ) -> usize {
        let action = self.q.decide_among_regard(state, legal, regard);
        let qs = self.q.q.get(state);
        let value = |a: usize| qs.and_then(|v| v.get(a)).copied().unwrap_or(self.q.init_q);
        let best = legal
            .iter()
            .copied()
            .map(value)
            .fold(f32::NEG_INFINITY, f32::max);
        self.last_was_greedy = (value(action) - best).abs() < 1e-9;
        action
    }

    /// Watkins Q(λ) update: TD error propagated along all traced pairs;
    /// traces decay by γλ after a greedy action, reset after exploration.
    pub fn observe(
        &mut self,
        state: &S,
        action: usize,
        reward: f32,
        next_state: &S,
        terminated: bool,
    ) {
        let max_next = if terminated {
            0.0
        } else {
            self.q
                .q
                .get(next_state)
                .and_then(|qs| {
                    qs.iter()
                        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                        .copied()
                })
                .unwrap_or(self.q.init_q)
        };
        let init = self.q.init_q;
        let current = self
            .q
            .q
            .get(state)
            .and_then(|v| v.get(action))
            .copied()
            .unwrap_or(init);
        let delta = reward + self.q.discount * max_next - current;

        // Replacing trace on the current pair.
        let n = self.q.n_actions;
        self.traces
            .entry(state.clone())
            .or_insert_with(|| vec![0.0; n])[action] = 1.0;

        // Propagate the TD error along all traces.
        for (s, tr) in &self.traces {
            let lr = self.q.lr_on(s);
            let entry = self.q.q.entry(s.clone()).or_insert_with(|| vec![init; n]);
            for (a, &e) in tr.iter().enumerate() {
                if e > 1e-6 {
                    entry[a] += lr * delta * e;
                }
            }
        }

        // Decay traces — or cut them after exploratory actions (Watkins).
        if self.last_was_greedy && !terminated {
            let decay = self.q.discount * self.lambda;
            for tr in self.traces.values_mut() {
                for e in tr.iter_mut() {
                    *e *= decay;
                }
            }
            self.traces.retain(|_, tr| tr.iter().any(|&e| e > 1e-6));
        } else {
            self.traces.clear();
        }
    }

    /// Reset traces at episode boundaries.
    pub fn end_episode(&mut self) {
        self.traces.clear();
    }
}

/// ```text
/// le MAX d'un pas          D   Q-learning
/// le VÉCU d'un pas         C   SARSA
/// l'ÉPISODE entier         I   Monte-Carlo
/// le CHEMIN qui s'estompe  S   ← ici
/// ```
pub struct SarsaLambdaAgent<S: Hash + Eq + Clone> {
    q: QAgent<S>,
    lambda: f32,
    traces: HashMap<S, Vec<f32>>,
    pending: Option<(S, usize, f32, S)>,
}

impl<S: Hash + Eq + Clone> SarsaLambdaAgent<S> {
    pub fn new(n_actions: usize, seed: u64, lambda: f32) -> Self {
        Self {
            q: QAgent::new(n_actions, seed),
            lambda,
            traces: HashMap::new(),
            pending: None,
        }
    }

    pub fn decide_among(&mut self, state: &S, legal: &[usize]) -> usize {
        self.decide_among_regard(state, legal, None)
    }

    pub fn decide_among_regard(
        &mut self,
        state: &S,
        legal: &[usize],
        regard: Option<&[f32]>,
    ) -> usize {
        let action = self.q.decide_among_regard(state, legal, regard);
        self.complete_pending(action);
        action
    }

    pub fn complete_pending(&mut self, next_action: usize) {
        let Some((s, a, r, s_next)) = self.pending.take() else {
            return;
        };
        let next_q = self
            .q
            .q
            .get(&s_next)
            .and_then(|v| v.get(next_action))
            .copied()
            .unwrap_or(self.q.init_q);
        let target = r + self.q.discount * next_q;
        self.propagate(s, a, target, true);
    }

    pub fn record(
        &mut self,
        state: S,
        action: usize,
        reward: f32,
        next_state: S,
        terminated: bool,
    ) {
        if terminated {
            self.propagate(state, action, reward, false);
            self.pending = None;
        } else {
            self.pending = Some((state, action, reward, next_state));
        }
    }

    fn propagate(&mut self, state: S, action: usize, target: f32, decay: bool) {
        let init = self.q.init_q;
        let n = self.q.n_actions;
        let current = self
            .q
            .q
            .get(&state)
            .and_then(|v| v.get(action))
            .copied()
            .unwrap_or(init);
        let delta = target - current;

        self.traces.entry(state).or_insert_with(|| vec![0.0; n])[action] = 1.0;

        for (s, tr) in &self.traces {
            let lr = self.q.lr_on(s);
            let entry = self.q.q.entry(s.clone()).or_insert_with(|| vec![init; n]);
            for (a, &e) in tr.iter().enumerate() {
                if e > 1e-6 {
                    entry[a] += lr * delta * e;
                }
            }
        }

        if decay {
            let d = self.q.discount * self.lambda;
            for tr in self.traces.values_mut() {
                for e in tr.iter_mut() {
                    *e *= d;
                }
            }
            self.traces.retain(|_, tr| tr.iter().any(|&e| e > 1e-6));
        }
    }

    pub fn end_episode(&mut self) {
        if let Some((s, a, r, _)) = self.pending.take() {
            self.propagate(s, a, r, false);
        }
        self.traces.clear();
    }

    pub fn traced_states(&self) -> usize {
        self.traces.len()
    }
}

/// Behavioral Cloning agent: a pure lookup table `state → action` built
/// from demonstrations alone.
///
/// No credit propagation, no exploration, no value function. The agent
/// records `(state, action)` pairs during `observe` and replays the
/// demonstrated action during `decide`/`greedy`. Unseen states fall back
/// to the first legal action.
///
/// Why this line exists at all: the ECONOMY axis does not separate a
/// replay-based learner from BC — GENERALIZATION does, because on a FIXED
/// layout BC draws level trivially. Adding BC addresses that objection rather
/// than leaving it open.
pub struct BcAgent<S: Hash + Eq + Clone> {
    table: HashMap<S, usize>,
    n_actions: usize,
}

impl<S: Hash + Eq + Clone> BcAgent<S> {
    pub fn new(n_actions: usize) -> Self {
        Self {
            table: HashMap::new(),
            n_actions,
        }
    }

    pub fn bequeath_to(&self, heir: &mut Self) {
        heir.table = self.table.clone();
    }

    /// Record the demonstrated action for this state. Reward, next state
    /// and terminal flag are ignored — BC learns from the action alone.
    pub fn observe(&mut self, state: &S, action: usize, _reward: f32, _next: &S, _done: bool) {
        self.table.insert(state.clone(), action);
    }

    /// Replay the demonstrated action. If the state was not seen during
    /// demos, fall back to the first legal action. `epsilon` is ignored:
    /// BC has no exploration by design.
    pub fn decide_among(&mut self, state: &S, legal: &[usize]) -> usize {
        self.greedy_among(state, legal)
    }

    /// Greedy = replay the demonstrated action. Same as `decide_among`
    /// because BC has no exploration.
    pub fn greedy_among(&self, state: &S, legal: &[usize]) -> usize {
        if let Some(&a) = self.table.get(state)
            && legal.contains(&a)
        {
            return a;
        }
        if legal.is_empty() { 0 } else { legal[0] }
    }

    /// No-op: BC has no exploration.
    pub fn set_epsilon(&mut self, _epsilon: f32) {}

    /// No-op: BC has no episode-level buffers.
    pub fn end_episode(&mut self) {}

    /// Number of distinct demonstrated states.
    pub fn table_size(&self) -> usize {
        self.table.len()
    }

    /// Number of actions this agent was built for.
    pub fn n_actions(&self) -> usize {
        self.n_actions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The indices are those of `envs::gatherelay::Action`: 0-3 = Up/Down/Left/Right,
    // 4 = Harvest, 5 = Drop, 6 = PickUp. `available_actions`
    // ALWAYS builds `legal` opening with the four movements and pushing the
    // gestures after them — hence the order written as-is here.
    // ─────────────────────────────────────────────────────────────────────

    const MOVES_THEN_GESTURE: [usize; 5] = [0, 1, 2, 3, 5];

    /// The value the gesture ends up carrying. Strictly between 0 and
    /// `Q_OPTIMISTIC_INIT = 1.0`: a REWARDED gesture, yet worth less than what
    /// optimism promises for free to any action never tried.
    const GESTURE_VALUE: f32 = 0.5;

    /// An agent that has repeated a PAID gesture — the `Drop` case, whose point
    /// arrives through banking.
    fn agent_having_repeated_the_gesture(q0: f32) -> QAgent<usize> {
        let mut a = QAgent::<usize>::new(8, 7).with_optimistic_init(q0);
        for _ in 0..200 {
            // state 1 → gesture 5 → terminal, paid `GESTURE_VALUE`.
            // `terminated` cuts the bootstrap: the value converges to the
            // reward itself, without depending on `q0` sideways.
            a.observe(&1, 5, GESTURE_VALUE, &2, true);
        }
        a
    }

    /// A gesture paid 0.5 is beaten by four movements NEVER TRIED, still at
    /// `q0 = 1.0`. The threshold is brutal: under that init, a gesture must be
    /// worth **more than optimism itself** to be elected — that is, beat a
    /// promise nothing ever had to keep.
    #[test]
    fn optimistic_q0_makes_the_gesture_unelectable() {
        let optimistic = agent_having_repeated_the_gesture(1.0);
        assert_eq!(
            optimistic.greedy_among(&1, &MOVES_THEN_GESTURE),
            0,
            "at q0=1.0 the exam must elect the FIRST movement, not the learned gesture"
        );

        // The control, which isolates the cause: same agent, same trace, q0 = 0.
        let sober = agent_having_repeated_the_gesture(0.0);
        assert_eq!(
            sober.greedy_among(&1, &MOVES_THEN_GESTURE),
            5,
            "at q0=0.0 the learned gesture must win — it is the INIT that decides, \
             not the credit rule"
        );
    }

    #[test]
    fn the_optimism_threshold_is_q0_itself() {
        for (paid, expected) in [(0.99_f32, 0_usize), (1.01, 5)] {
            let mut a = QAgent::<usize>::new(8, 7).with_optimistic_init(1.0);
            for _ in 0..400 {
                a.observe(&1, 5, paid, &2, true);
            }
            assert_eq!(
                a.greedy_among(&1, &MOVES_THEN_GESTURE),
                expected,
                "gesture paid {paid} against an optimism of 1.0"
            );
        }
    }

    /// This is the mechanism's second half, the one that had no hatch at all.
    /// On a state NEVER SEEN the eight actions are all worth `q0`: the tie is
    /// total, and `legal[0]` is a movement by construction. The outcome depends
    /// neither on the state, nor on the table, nor on anything learnable.
    #[test]
    fn total_tie_first_always_elects_the_same_movement() {
        let a = QAgent::<usize>::new(8, 7).with_optimistic_init(1.0);
        for state in 0..64 {
            assert_eq!(
                a.greedy_among(&state, &MOVES_THEN_GESTURE),
                0,
                "state {state}: under `First` a tie falls invariably on legal[0]"
            );
        }
    }

    /// Two requirements in one: the gesture becomes electable again on a share
    /// of the states, AND no state holding a STRICT maximum changes its answer.
    /// *A tie-break that displaced a winner would not be breaking a tie: it
    /// would be changing the policy.*
    #[test]
    fn state_hash_opens_the_gesture_without_displacing_a_winner() {
        let hashed = QAgent::<usize>::new(8, 7)
            .with_optimistic_init(1.0)
            .with_tie_break(TieBreak::StateHash);

        let gestures = (0..64)
            .filter(|e| hashed.greedy_among(e, &MOVES_THEN_GESTURE) == 5)
            .count();
        assert!(
            gestures > 0,
            "under `StateHash` the gesture must be elected on at least one state; it is on {gestures}"
        );
        assert!(
            gestures < 64,
            "nor must it be elected EVERYWHERE — that would be the opposite artefact"
        );

        // Winners must not move, on a state holding a strict maximum.
        let mut with = QAgent::<usize>::new(8, 7).with_tie_break(TieBreak::StateHash);
        let mut without = QAgent::<usize>::new(8, 7);
        for _ in 0..200 {
            with.observe(&1, 5, 1.0, &2, true);
            without.observe(&1, 5, 1.0, &2, true);
        }
        assert_eq!(
            with.greedy_among(&1, &MOVES_THEN_GESTURE),
            without.greedy_among(&1, &MOVES_THEN_GESTURE),
            "a strict maximum must survive the tie-break, identically"
        );
    }

    /// The guard for the rule "without the hatch, bit-identical" — placed here
    /// rather than at the bench, so it costs a millisecond and not a quarter of
    /// an hour.
    #[test]
    fn default_tie_break_is_first() {
        assert_eq!(TieBreak::default(), TieBreak::First);
        let bare = QAgent::<usize>::new(8, 7).with_optimistic_init(1.0);
        let explicit = QAgent::<usize>::new(8, 7)
            .with_optimistic_init(1.0)
            .with_tie_break(TieBreak::First);
        for state in 0..64 {
            assert_eq!(
                bare.greedy_among(&state, &MOVES_THEN_GESTURE),
                explicit.greedy_among(&state, &MOVES_THEN_GESTURE)
            );
        }
    }

    #[test]
    fn bc_replays_demonstrated_actions() {
        let mut agent = BcAgent::<usize>::new(4);
        // "Demonstrate": state 1 → action 2, state 2 → action 0.
        agent.observe(&1, 2, 0.0, &0, false);
        agent.observe(&2, 0, 0.0, &0, true);
        agent.end_episode();
        // Greedy exam: must replay the demonstrated actions verbatim.
        assert_eq!(agent.greedy_among(&1, &[0, 1, 2]), 2);
        assert_eq!(agent.greedy_among(&2, &[0, 1, 2]), 0);
        // Unseen state: falls back to first legal action.
        assert_eq!(agent.greedy_among(&99, &[0, 1, 2]), 0);
        assert_eq!(agent.table_size(), 2);
    }
}

#[cfg(test)]
mod actor_critic_is_an_actor_critic {
    use super::*;

    #[test]
    fn the_actor_draws_and_does_not_pick() {
        let mut ac: ActorCriticAgent<usize> = ActorCriticAgent::new(3, 11);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..200 {
            seen.insert(ac.decide_among(&0, &[0, 1, 2]));
        }
        assert!(
            seen.len() > 1,
            "200 draws at one untouched state returned only {seen:?} — the seat \
             is deciding like a value table, and its exploration would then depend \
             on an ε its own `decide_among` never reads"
        );
    }

    #[test]
    fn the_critic_moves_where_no_preference_can() {
        let mut ac: ActorCriticAgent<usize> = ActorCriticAgent::new(1, 11);
        assert_eq!(ac.valued_states(), 0);
        ac.observe(&0, 0, 1.0, &1, true);
        assert_eq!(ac.valued_states(), 1, "the critic evaluated nothing");
        let preference = ac.best_value(&0).expect("the row was created");
        assert!(
            preference.abs() < 1e-6,
            "a preference moved on a one-action row ({preference}) — with a \
             single action `indicator − π` is exactly zero, so this figure can only \
             come from a term that does not belong to the actor"
        );
    }

    #[test]
    fn the_difference_moves_the_order_and_not_the_level() {
        let mut ac: ActorCriticAgent<usize> = ActorCriticAgent::new(4, 11);
        ac.observe(&7, 2, 0.5, &8, false);
        let before: f32 = ac.best_value(&7).expect("row") + ac.spread(&7).expect("row");
        let level = ac.nudge(&7, 0, 3, 0.8);
        assert!(
            level.abs() < 1e-5,
            "the row's level moved to {level}: the Difference bought something \
             the softmax cannot read"
        );
        let after: f32 = ac.best_value(&7).expect("row") + ac.spread(&7).expect("row");
        assert!(
            (after - before).abs() > 1e-6,
            "the row did not move AT ALL — a zero-sum nudge that changes no order \
             would pass the assertion above while teaching nothing"
        );
    }

    #[test]
    fn it_learns_the_corridor_alone() {
        const LEFT: usize = 0;
        const RIGHT: usize = 1;
        let mut ac: ActorCriticAgent<usize> = ActorCriticAgent::new(2, 11);
        for _ in 0..3000 {
            let mut s = 0usize;
            for _ in 0..30 {
                let a = ac.decide_among(&s, &[LEFT, RIGHT]);
                let next = if a == RIGHT {
                    s + 1
                } else {
                    s.saturating_sub(1)
                };
                let done = next == 4;
                ac.observe(&s, a, if done { 1.0 } else { 0.0 }, &next, done);
                s = next;
                if done {
                    break;
                }
            }
            ac.end_episode();
        }
        for s in 0..4 {
            assert_eq!(
                ac.greedy_among(&s, &[LEFT, RIGHT]),
                RIGHT,
                "at state {s} the exam does not walk towards the reward — the seat                  does not clear its own corridor, and no later `aid 0/n` on it can be read"
            );
        }
    }
}

#[cfg(test)]
mod the_fourth_seat_credits_the_path {
    use super::*;

    type K = usize;

    fn walk(agent: &mut SarsaLambdaAgent<K>, reward_at_end: f32) {
        agent.record(0, 0, 0.0, 1, false);
        agent.complete_pending(1);
        agent.record(1, 1, 0.0, 2, false);
        agent.complete_pending(2);
        agent.record(2, 2, reward_at_end, 3, true);
        agent.end_episode();
    }

    fn value(agent: &SarsaLambdaAgent<K>, s: K, a: usize) -> f32 {
        agent
            .q
            .q
            .get(&s)
            .and_then(|v| v.get(a))
            .copied()
            .unwrap_or(0.0)
    }

    #[test]
    fn the_credit_reaches_the_giver_in_one_episode() {
        let mut avec = SarsaLambdaAgent::<K>::new(4, 11, 0.9);
        walk(&mut avec, 255.0);
        assert!(value(&avec, 2, 2) > 1e-6, "guard failed");
        assert!(
            value(&avec, 0, 0) > 1e-6,
            "guard failed: {}",
            value(&avec, 0, 0)
        );
    }

    #[test]
    fn at_lambda_zero_it_is_sarsa_to_the_bit() {
        let mut plat = SarsaLambdaAgent::<K>::new(4, 11, 0.0);
        walk(&mut plat, 255.0);
        assert!(
            value(&plat, 0, 0).abs() < 1e-6,
            "guard failed: {}",
            value(&plat, 0, 0)
        );

        let mut sarsa = SarsaAgent::<K>::new(4, 11);
        sarsa.record(0, 0, 0.0, 1, false);
        sarsa.complete_pending(1);
        sarsa.record(1, 1, 0.0, 2, false);
        sarsa.complete_pending(2);
        sarsa.record(2, 2, 255.0, 3, true);
        sarsa.end_episode();
        for (s, a) in [(0usize, 0usize), (1, 1), (2, 2)] {
            let (l, c) = (
                value(&plat, s, a),
                sarsa
                    .q
                    .q
                    .get(&s)
                    .and_then(|v| v.get(a))
                    .copied()
                    .unwrap_or(0.0),
            );
            assert!((l - c).abs() < 1e-6, "guard failed: {s} {a} {l} {c}");
        }
    }

    #[test]
    fn the_target_is_the_step_that_was_lived_not_the_best_one() {
        let mut a = SarsaLambdaAgent::<K>::new(4, 11, 0.9);
        // On installe la ligne de `s1` : action 3 riche, action 0 pauvre.
        a.record(1, 3, 100.0, 9, true);
        a.end_episode();
        let riche = value(&a, 1, 3);
        assert!(riche > 1.0, "guard failed: {riche}");

        a.record(0, 0, 0.0, 1, false);
        a.complete_pending(0);
        let vecu = value(&a, 0, 0);
        assert!(vecu.abs() < 1e-6, "guard failed: {vecu} {riche}");
    }

    #[test]
    fn a_truncated_episode_still_pays_its_last_step() {
        let mut a = SarsaLambdaAgent::<K>::new(4, 11, 0.9);
        a.record(5, 1, 42.0, 6, false); // pas terminal : reste en attente
        a.end_episode();
        assert!(value(&a, 5, 1) > 1e-6, "guard failed");
        assert_eq!(a.traced_states(), 0, "guard failed");
    }
}

#[cfg(test)]
mod the_green_s_actor_may_be_epsilon_greedy {
    use super::*;

    type K = Vec<i8>;

    fn credited_row() -> ActorCriticAgent<K> {
        let mut ac = ActorCriticAgent::<K>::new(7, 11);
        for _ in 0..3 {
            ac.observe(&vec![1, 2], 3, 255.0, &vec![1, 3], true);
        }
        ac
    }

    #[test]
    fn the_softmax_cannot_draw_what_the_greedy_actor_can() {
        let ac = credited_row();
        let legal: Vec<usize> = (0..7).collect();
        let softmax = ac.policy(&vec![1, 2], &legal)[0];
        assert!(softmax < 1e-6, "guard failed: {softmax:e}");
        assert_eq!(ac.greedy_among(&vec![1, 2], &legal), 3, "guard failed");
    }

    #[test]
    fn the_hatch_is_off_by_default_and_the_draw_stays_stochastic() {
        let mut ac = credited_row();
        let legal: Vec<usize> = (0..7).collect();
        let a = ac.decide_among(&vec![1, 2], &legal);
        assert!(legal.contains(&a), "guard failed");
        assert!(
            gatherelay::hatch::value("GATHER_AC_ACTOR", &["greedy"]).is_empty(),
            "guard failed"
        );
    }
}
