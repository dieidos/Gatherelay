//! Independent learners (IQL) driver for the Gatherelay MARL environment.
//!
//! One learner per gatherer, each fed its own local observation and its own
//! reward (Team-Reward mode hands every agent the shared team reward).

use std::collections::HashMap;

use crate::learner::{LearnerKind, RewardMode};
use gatherelay::envs::gatherelay::observation::{EncodeCtx, encode_features};
use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig, LocalObservation, Stats};
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay::policies::plug::{CoveredAgreement, CoveredOverlap};
use gatherelay::policies::{Percept, Plugged as PluggedLearner};
use gatherelay::rng::Rng;
use gatherelay_learners::policies::baseline::{
    ActorCriticAgent, BcAgent, McAgent, QAgent, QLambdaAgent, SarsaAgent, SarsaLambdaAgent,
};

/// Relative observation key: same as `LocalObservation` but with `position`
/// zeroed out so that tabular learners generalize across layouts (A1 fix).
/// Entity lists are already relative `(dx, dy)`, so only `position` breaks
/// transfer between randomized layouts. Only used when `relative_keys` is
/// true (Generalization cells with `randomize_layout`).
fn rel_obs(obs: &LocalObservation) -> LocalObservation {
    let mut o = obs.clone();
    o.position = 0;
    o
}

/// One per-agent learner in the team.
enum TeamLearner {
    /// One-step TD baseline keyed on `LocalObservation`.
    Baseline(QAgent<LocalObservation>),
    /// Monte-Carlo baseline keyed on `LocalObservation`.
    Mc(McAgent<LocalObservation>),
    /// On-policy SARSA keyed on `LocalObservation`.
    Sarsa(SarsaAgent<LocalObservation>),
    /// Watkins Q(λ) keyed on `LocalObservation`.
    QLambda(QLambdaAgent<LocalObservation>),
    SarsaLambda(SarsaLambdaAgent<LocalObservation>),
    ActorCritic(ActorCriticAgent<LocalObservation>),
    /// Behavioral Cloning: pure `state → action` lookup from demos.
    /// No credit, no exploration — the simplest possible learner.
    Bc(BcAgent<LocalObservation>),
    /// **THE BRIDGE** — a learner from outside, behind the public socket.
    ///
    /// An enum does not extend from the outside; a trait does. Rather than
    /// convert the match arms of this file into a trait object —
    /// which would cost the exhaustive readability that makes them checkable —
    /// the enum gains ONE variant and each match gains ONE arm. The closed set
    /// stays closed for the contestants we ship, and open for everyone else.
    External(Box<dyn PluggedLearner>),
}

/// A team of independent learners driving Gatherelay.
pub struct IqlTeam {
    learners: Vec<TeamLearner>,
    /// Encoding context (radius, fatigue cap, grid width) — bundled.
    encode_ctx: EncodeCtx,
    reward_mode: RewardMode,
    rng_state: Rng,
    /// False, the sealing condition is `!greedy` exactly as before: every
    /// bit-identical reference holds without being re-proven.
    seal_on_exam: bool,
    /// Sealing **writes an act**; learning **changes the agent**. A single flag
    /// for both would make "opening the sealing" silently mean "training during
    /// the exam" — the gentlest way to lose a distinction, and a name that
    /// would lie.
    learn_on_exam: bool,
    /// ONE KIND PER SEAT — `kinds[id]` is what agent `id` is.
    ///
    /// It was a single `kind` until mixed teams; a `Vec` because the question
    /// mixed teams ask is *what does a species add to what the world already
    /// transmits*, and that question has no answer if a team can only hold one.
    /// A uniform team is the case where every entry is equal, not a separate
    /// code path — `new` delegates to `new_mixed`, so there is one constructor
    /// and no second body to drift.
    kinds: Vec<LearnerKind>,
    seed: u64,
    shared_aimer: Option<String>,
    epsilon: f32,
    /// Increments at every generational replacement so a novice never reuses
    /// a predecessor's RNG stream.
    generation: u64,
    risen_learning_decisions: u64,
    risen_learning_substitutions: u64,
    sealed_episodes: u64,
    /// The world distinguishes two endings (`check_termination`): `terminated`
    /// when `max_cycles` is reached or the world is exhausted, `truncated` when
    /// `step >= max_steps`. `StepBundle` MERGES them into a single `dones`, and
    /// that boolean reaches the learners in a parameter named `terminated`,
    /// whose body does `if terminated { bootstrap = 0 }`.
    episodes_total: u64,
    episodes_truncated: u64,
    /// A1 fix: when true, tabular learners use relative keys (position=0)
    /// to generalize across randomized layouts. Only for Generalization cells.
    relative_keys: bool,
    /// This sealing directory's number within the process — see
    /// [`Self::seal_dir`]. One team, one directory, swept at its death.
    seal_dir_id: u64,
    /// `(seat, seed) -> Box<dyn PluggedLearner>`, supplied by whoever OWNS the
    /// learner. This repository knows neither its type nor its provenance: it
    /// hands it a seat and a seed, then reads what the public instrumentation
    /// reports.
    ///
    /// # Why a factory, and not an already-built learner
    ///
    /// A team re-manufactures its learners at every generational changeover
    /// (`spawn_learner` is called at construction AND at each changeover). An
    /// already-built object could not be re-drawn; a factory can, with the SAME
    /// seed derivation as the four other species.
    external: Option<ExternalFactory>,
}

/// The process's team counter — see [`IqlTeam::seal_dir`].
static SEAL_DIR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for IqlTeam {
    fn drop(&mut self) {
        let dir = self.seal_dir();
        // `remove_dir_all` on a directory never created returns an error, and
        // that is the NORMAL case: a team that sealed nothing has no directory.
        // It is ignored — there is nothing to report to anyone.
        let _ = std::fs::remove_dir_all(dir);
    }
}

pub type ExternalFactory =
    std::sync::Arc<dyn Fn(usize, u64, Option<&str>) -> Box<dyn PluggedLearner> + Send + Sync>;

/// It was three positional arguments previously, and two of the four
/// things a teacher may need were simply absent. They are here now, and a
/// struct rather than five positions so that adding a sixth cannot silently
/// reorder the five.
pub struct Showing<'a> {
    pub id: usize,
    /// The OMNISCIENT view: all trees, all ground baskets, true teammates, camp
    /// always known. What the hand-written tutor is scripted for.
    pub tutor_obs: &'a LocalObservation,
    /// The HONEST view — what every learner is trained on, radius and all.
    pub obs: &'a LocalObservation,
    pub legal: &'a [usize],
    pub max_fatigue: u8,
}

/// Every Gatherelay action — for a tutor's policy, which has no environment
/// at hand (legality is caught up by `run_imposed`).
fn all_actions() -> Vec<usize> {
    (0..gatherelay::envs::gatherelay::N_ACTIONS).collect()
}

#[path = "iql_instruments.rs"]
mod instruments;

impl IqlTeam {
    pub fn new(
        config: &GatherelayConfig,
        kind: LearnerKind,
        seed: u64,
        shared_aimer: Option<&str>,
    ) -> Self {
        Self::new_mixed(config, &vec![kind; config.n_agents], seed, shared_aimer)
    }

    /// Build a team where agent `id` is `kinds[id]` — **two species facing the
    /// same dilemma**.
    ///
    /// The question is not whether two species can cooperate; it is *what does
    /// sealed memory add to what the world already transmits*. That is read as
    /// the gap between two arms — without channel (pure stigmergy, the world as
    /// the only medium) and with one — and neither arm exists if a team can
    /// only hold one species.
    pub fn new_mixed(
        config: &GatherelayConfig,
        kinds: &[LearnerKind],
        seed: u64,
        shared_aimer: Option<&str>,
    ) -> Self {
        assert_eq!(
            kinds.len(),
            config.n_agents,
            "new_mixed was handed {} kinds for {} agents — a team built from a              mismatched list would attribute its numbers to the wrong mix",
            kinds.len(),
            config.n_agents
        );
        let mut team = Self {
            seal_dir_id: SEAL_DIR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            // No factory by default: a tabular bench does not need one, and
            // `with_external` is the only path that installs one.
            external: None,
            learners: Vec::new(),
            encode_ctx: EncodeCtx::from_config(config),
            reward_mode: crate::learner::reward_mode_from_env(),
            rng_state: Rng::seeded(seed),
            seal_on_exam: false,
            learn_on_exam: false,
            kinds: kinds.to_vec(),
            seed,
            shared_aimer: shared_aimer.map(str::to_owned),
            epsilon: 0.3,
            generation: 0,
            risen_learning_decisions: 0,
            risen_learning_substitutions: 0,
            sealed_episodes: 0,
            episodes_total: 0,
            episodes_truncated: 0,
            relative_keys: false,
        };
        team.learners = (0..config.n_agents)
            .map(|id| team.spawn_learner(id))
            .collect();
        team
    }

    pub fn with_reward_mode(mut self, reward_mode: RewardMode) -> Self {
        self.reward_mode = reward_mode;
        let n = self.learners.len();
        self.learners = (0..n).map(|id| self.spawn_learner(id)).collect();
        self
    }

    /// Replay a lesson into ONE seat.
    ///
    /// Only a plugged learner can be taught — the enum's own variants key on
    /// `LocalObservation` and a lesson carries features, which do not invert
    /// into one. Calling this on a native seat is a **no-op by construction**,
    /// and the caller finds out through [`Self::rows_replayed`] rather than
    /// through a silence.
    pub fn replay_into(&mut self, id: usize, trace: &[(Vec<f32>, usize, f32)]) {
        if let Some(TeamLearner::External(l)) = self.learners.get_mut(id) {
            l.replay_trace(trace);
        }
    }

    /// Rows seat `id` actually credited from lessons. Zero for a native seat.
    pub fn rows_replayed(&self, id: usize) -> usize {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.rows_replayed(),
            _ => 0,
        }
    }

    pub fn tutor_into(
        &mut self,
        id: usize,
        acts: Vec<Vec<usize>>,
        index: std::collections::HashMap<Vec<i8>, (u32, u32)>,
    ) {
        if let Some(TeamLearner::External(l)) = self.learners.get_mut(id) {
            l.receive_tutor(acts, index);
        }
    }

    pub fn calls(&self, id: usize) -> (usize, usize) {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => (l.calls_emitted(), l.calls_answered()),
            _ => (0, 0),
        }
    }

    pub fn tutor_fn_into(&mut self, id: usize, f: gatherelay::policies::TutorFn) {
        if let Some(TeamLearner::External(l)) = self.learners.get_mut(id) {
            l.receive_tutor_fn(f);
        }
    }

    pub fn difference_into(&mut self, id: usize, s: gatherelay::policies::DifferenceSchedule) {
        if let Some(TeamLearner::External(l)) = self.learners.get_mut(id) {
            l.receive_difference(s);
        }
    }

    pub fn pour_difference_into(
        &mut self,
        id: usize,
        feats: &[f32],
        up: usize,
        down: usize,
    ) -> bool {
        match self.learners.get_mut(id) {
            Some(TeamLearner::External(l)) => l.pour_difference(feats, up, down),
            _ => false,
        }
    }
    pub fn offer_difference_into(
        &mut self,
        id: usize,
        feats: &[f32],
        up: usize,
        down: usize,
    ) -> bool {
        match self.learners.get_mut(id) {
            Some(TeamLearner::External(l)) => l.offer_difference(feats, up, down),
            _ => false,
        }
    }
    pub fn note_reaping_into(&mut self, id: usize, reaps: bool) {
        if let Some(TeamLearner::External(l)) = self.learners.get_mut(id) {
            l.note_reaping(reaps);
        }
    }
    pub fn arm_call_gate_into(&mut self, id: usize) {
        if let Some(TeamLearner::External(l)) = self.learners.get_mut(id) {
            l.arm_call_gate();
        }
    }
    pub fn note_reaping_episode_into(&mut self, id: usize, reaps: bool) {
        if let Some(TeamLearner::External(l)) = self.learners.get_mut(id) {
            l.note_reaping_episode(reaps);
        }
    }
    pub fn questions_of_seat(&mut self, id: usize) -> Vec<Vec<f32>> {
        match self.learners.get_mut(id) {
            Some(TeamLearner::External(l)) => l.questions(),
            _ => Vec::new(),
        }
    }
    pub fn visited_of_seat(&mut self, id: usize) -> Vec<Vec<f32>> {
        match self.learners.get_mut(id) {
            Some(TeamLearner::External(l)) => l.visited(),
            _ => Vec::new(),
        }
    }
    pub fn standing_of_seat(&self, id: usize, features: &[f32]) -> Vec<bool> {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.standing(features),
            _ => Vec::new(),
        }
    }

    pub fn elects_of_seat(&self, id: usize, features: &[f32]) -> Option<(usize, f32)> {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.elects(features),
            _ => None,
        }
    }

    pub fn beyond_of_seat(&self, id: usize, features: &[f32]) -> bool {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.beyond(features),
            _ => false,
        }
    }

    pub fn intent_of_seat(&self, id: usize, feats: &[f32], legal: &[usize]) -> Option<usize> {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.intent(feats, legal),
            _ => None,
        }
    }

    pub fn difference(&self, id: usize) -> Option<gatherelay::policies::DifferenceCounters> {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.difference(),
            _ => None,
        }
    }

    pub fn greedy_of_seat_features(
        &mut self,
        id: usize,
        features: &[f32],
        legal: &[usize],
    ) -> Option<usize> {
        match self.learners.get_mut(id) {
            Some(TeamLearner::External(a)) => {
                let absent_obs = LocalObservation {
                    position: 0,
                    carrying: None,
                    visible_trees: Vec::new(),
                    visible_baskets: Vec::new(),
                    visible_teammates: Vec::new(),
                    visible_markers: Vec::new(),
                    camp_dir: (0, 0),
                    camp_dist: 0,
                };
                a.governed_answer(
                    Percept {
                        obs: &absent_obs,
                        features,
                    },
                    legal,
                )
            }
            _ => None,
        }
    }

    /// Decisions seat `id` took on knowledge it never earned.
    pub fn inherited_decisions(&self, id: usize) -> usize {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.inherited_decisions(),
            _ => 0,
        }
    }

    /// Whether seat `id`'s last greedy decision stood on unearned knowledge.
    /// `false` for a native seat (no lesson, no unearned ground).
    pub fn last_decision_was_unearned(&self, id: usize) -> bool {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.last_decision_was_unearned(),
            _ => false,
        }
    }

    /// Decisions seat `id` took on a key a master answered on. Shares
    /// [`Self::decisions`] as denominator with [`Self::inherited_decisions`].
    pub fn consulted_decisions(&self, id: usize) -> usize {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.consulted_decisions(),
            _ => 0,
        }
    }

    /// Whether seat `id`'s last greedy decision stood on a key a master once
    /// ANSWERED on — the call channel's provenance, which is not the lesson's
    /// (see `Learner::last_decision_was_consulted`). `false` for a native seat.
    pub fn last_decision_was_consulted(&self, id: usize) -> bool {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.last_decision_was_consulted(),
            _ => false,
        }
    }

    pub fn membership_inside(&self, id: usize) -> (Vec<usize>, usize) {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => (l.membership_inside(), l.membership_decisions()),
            _ => (Vec::new(), 0),
        }
    }

    /// Restore a team RNG checkpoint — see [`Self::rng_checkpoint`].
    pub fn restore_rng(&mut self, checkpoint: u64) {
        self.rng_state = Rng::from_state(checkpoint);
    }

    /// **Plug an outside learner in at agent `id`** — the socket's only door.
    ///
    /// The team is built as usual (so every other agent keeps its kind), then
    /// one seat is handed to a learner this crate knows nothing about. That is
    /// what makes a sixth contestant possible without editing this file.
    ///
    /// The transmission axis confirms it from the other side: `raise_elder`
    /// takes a `LearnerKind` and **re-fabricates** a learner at every arm. An
    /// external one arrives constructed, with no seed and no recipe — it could
    /// not enter there. Excluding it is not a limitation of the bridge, it is
    /// the correct typing of what a kind IS.
    pub fn plug_learner(mut self, id: usize, learner: Box<dyn PluggedLearner>) -> Self {
        assert!(
            id < self.learners.len(),
            "no agent {id}: the team has {}",
            self.learners.len()
        );
        self.learners[id] = TeamLearner::External(learner);
        self
    }

    pub fn with_optimistic_init(mut self, q0: f32) -> Self {
        self.learners = std::mem::take(&mut self.learners)
            .into_iter()
            .map(|l| match l {
                TeamLearner::Baseline(a) => TeamLearner::Baseline(a.with_optimistic_init(q0)),
                TeamLearner::Mc(a) => TeamLearner::Mc(a.with_optimistic_init(q0)),
                TeamLearner::Sarsa(a) => TeamLearner::Sarsa(a.with_optimistic_init(q0)),
                TeamLearner::SarsaLambda(a) => TeamLearner::SarsaLambda(a.with_optimistic_init(q0)),
                TeamLearner::QLambda(a) => TeamLearner::QLambda(a.with_optimistic_init(q0)),
                other => other,
            })
            .collect();
        self
    }

    pub fn with_tie_break(
        mut self,
        tie_break: gatherelay_learners::policies::baseline::TieBreak,
    ) -> Self {
        self.learners = std::mem::take(&mut self.learners)
            .into_iter()
            .map(|l| match l {
                TeamLearner::Baseline(a) => TeamLearner::Baseline(a.with_tie_break(tie_break)),
                TeamLearner::Mc(a) => TeamLearner::Mc(a.with_tie_break(tie_break)),
                TeamLearner::Sarsa(a) => TeamLearner::Sarsa(a.with_tie_break(tie_break)),
                TeamLearner::SarsaLambda(a) => {
                    TeamLearner::SarsaLambda(a.with_tie_break(tie_break))
                }
                TeamLearner::QLambda(a) => TeamLearner::QLambda(a.with_tie_break(tie_break)),
                other => other,
            })
            .collect();
        self
    }

    /// Flush episode buffers for every learner (MC, SARSA, QLambda, Bc, External).
    /// `Baseline` (one-step TD) has no buffer — it is the explicit no-op arm.
    ///
    /// Extracted from three verbatim-identical blocks in `run_episode_reported`,
    /// `run_imposed`, and `run_scripted`. The `sealed_episodes` increment stays
    /// in each caller because `run_episode_reported` gates it behind
    /// `!greedy || self.seal_on_exam` while the other two always increment.
    fn flush_episodes(&mut self) {
        for l in self.learners.iter_mut() {
            match l {
                TeamLearner::Baseline(_) => {}
                TeamLearner::Mc(a) => a.end_episode(),
                TeamLearner::Sarsa(a) => a.end_episode(),
                TeamLearner::SarsaLambda(a) => a.end_episode(),
                TeamLearner::QLambda(a) => a.end_episode(),
                TeamLearner::ActorCritic(a) => a.end_episode(),
                TeamLearner::Bc(a) => a.end_episode(),
                TeamLearner::External(a) => a.end_episode(),
            }
        }
    }

    /// `run_episode(greedy=true)` does NOT call `flush_episodes` (gated by
    /// `!greedy || self.seal_on_exam`). SARSA's `pending` transition survives
    /// the probe. Under Generalization (randomized layouts), the exam's
    /// first state won't match `pending.s_next`, and SARSA's
    /// `debug_assert!(s_next == *state)` panics.
    ///
    /// This is the diagnostic probe's cleanup: flush after the probe, before
    /// the exam. The probe is a diagnostic, not a training episode — it must
    /// leave no trace in the learners' on-policy buffers.
    pub fn flush_after_probe(&mut self) {
        self.flush_episodes();
    }

    /// Observe one transition for one learner. Extracted from three near-identical
    /// dispatch blocks in `run_episode_reported`, `run_imposed`, and `run_scripted`.
    ///
    /// `complete_sarsa`: `run_episode_reported` passes `false` because the next
    /// tick's `decide` calls `complete_pending` naturally; `run_imposed` and
    /// `run_scripted` pass `true` because the action is forced by the tutor, so
    /// SARSA's on-policy bookkeeping must be completed explicitly.
    ///
    /// `raw_obs` / `raw_next` are the HONEST observations for `External` — never
    /// `rel_obs`, which is a keying trick for tabulars only.
    #[allow(clippy::too_many_arguments)]
    fn observe_one(
        &mut self,
        id: usize,
        k_obs: LocalObservation,
        action: usize,
        reward: f32,
        k_next: LocalObservation,
        done: bool,
        complete_sarsa: bool,
        ctx: &EncodeCtx,
        raw_obs: &LocalObservation,
        raw_next: &LocalObservation,
    ) {
        match &mut self.learners[id] {
            TeamLearner::Baseline(a) => {
                a.observe(&k_obs, action, reward, &k_next, done);
            }
            TeamLearner::Mc(a) => {
                a.record(k_obs, action, reward);
            }
            TeamLearner::Sarsa(a) => {
                if complete_sarsa {
                    a.complete_pending(action);
                }
                a.record(k_obs, action, reward, k_next, done);
            }
            TeamLearner::SarsaLambda(a) => {
                if complete_sarsa {
                    a.complete_pending(action);
                }
                a.record(k_obs, action, reward, k_next, done);
            }
            TeamLearner::QLambda(a) => {
                a.observe(&k_obs, action, reward, &k_next, done);
            }
            TeamLearner::ActorCritic(a) => {
                a.observe(&k_obs, action, reward, &k_next, done);
            }
            TeamLearner::Bc(a) => {
                a.observe(&k_obs, action, reward, &k_next, done);
            }
            TeamLearner::External(a) => {
                if self.relative_keys {
                    let rel_obs_buf = rel_obs(raw_obs);
                    let rel_next_buf = rel_obs(raw_next);
                    let f = encode_features(&rel_obs_buf, ctx);
                    let fnext = encode_features(&rel_next_buf, ctx);
                    a.observe(
                        Percept {
                            obs: &rel_obs_buf,
                            features: &f,
                        },
                        action,
                        reward,
                        Percept {
                            obs: &rel_next_buf,
                            features: &fnext,
                        },
                        done,
                    );
                } else {
                    let f = encode_features(raw_obs, ctx);
                    let fnext = encode_features(raw_next, ctx);
                    a.observe(
                        Percept {
                            obs: raw_obs,
                            features: &f,
                        },
                        action,
                        reward,
                        Percept {
                            obs: raw_next,
                            features: &fnext,
                        },
                        done,
                    );
                }
            }
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.rng_state.next_u32()
    }

    /// Choose one agent's action under masking rules.
    fn choose(
        &mut self,
        env: &Gatherelay,
        id: usize,
        obs: &LocalObservation,
        greedy: bool,
    ) -> usize {
        let legal = env.available_actions(id);
        // It consumed one `next_u32` on EVERY call to pick the substitute.
        // Removing it would shift the whole run's RNG stream, and any
        // before/after comparison would then measure two changes instead of
        // one. This is C5's third refutation, literally: "C5, λ = 0.200
        // constant, RNG STREAM SHIFTED → 0 · 0 · 0".
        //
        // It will go in a commit of its own, whose only subject is the shift —
        // so that the shift is the thing being measured.
        let _ = self.next_u32();
        let ctx = self.encode_ctx;
        let key = if self.relative_keys {
            rel_obs(obs)
        } else {
            obs.clone()
        };
        // Locals, not fields: `self.learners[id]` is borrowed by the match.

        match &mut self.learners[id] {
            TeamLearner::Baseline(a) => {
                if greedy {
                    a.greedy_among(&key, &legal)
                } else {
                    a.decide_among(&key, &legal)
                }
            }
            TeamLearner::Mc(a) => {
                if greedy {
                    a.greedy_among(&key, &legal)
                } else {
                    a.decide_among(&key, &legal)
                }
            }
            TeamLearner::Sarsa(a) => {
                if greedy {
                    a.greedy_among(&key, &legal)
                } else {
                    a.decide_among(&key, &legal)
                }
            }
            TeamLearner::SarsaLambda(a) => {
                if greedy {
                    a.greedy_among(&key, &legal)
                } else {
                    a.decide_among(&key, &legal)
                }
            }
            TeamLearner::External(a) => {
                // The socket is handed BOTH views (see `learners::plug`): the
                // honest observation and its encoding. Which one it keys on is
                // the implementer's choice, and it decides which silicon it can
                // reach — a `Hash + Eq` key is never dispatchable, contiguous
                // floats are.
                let rel_obs_buf;
                let obs_for_encode = if self.relative_keys {
                    rel_obs_buf = rel_obs(obs);
                    &rel_obs_buf
                } else {
                    obs
                };
                let encoded = encode_features(obs_for_encode, &ctx);
                let percept = Percept {
                    obs: obs_for_encode,
                    features: &encoded,
                };
                if greedy {
                    a.greedy(percept, &legal)
                } else {
                    a.decide(percept, &legal)
                }
            }
            TeamLearner::QLambda(a) => {
                if greedy {
                    a.greedy_among(&key, &legal)
                } else {
                    a.decide_among(&key, &legal)
                }
            }
            TeamLearner::ActorCritic(a) => {
                if greedy {
                    a.greedy_among(&key, &legal)
                } else {
                    a.decide_among(&key, &legal)
                }
            }
            TeamLearner::Bc(a) => {
                if greedy {
                    a.greedy_among(&key, &legal)
                } else {
                    a.decide_among(&key, &legal)
                }
            }
        }
    }

    /// The second is more interesting than the first: it is a property of the
    /// policy, not an artefact of the harness. And it halved when the
    /// substitution went (17.77 % → 8.50 % on C1/seed 11) — the agent elected
    /// better as soon as we stopped corrupting what it believed it had done.
    pub fn substitution_rate(&self) -> (u64, u64) {
        (
            self.risen_learning_substitutions,
            self.risen_learning_decisions,
        )
    }

    /// Run one episode; returns the environment's stats. In training mode
    /// (`greedy == false`) every learner observes its own transitions and
    /// MC learners flush their episode buffer at the end.
    /// Scratch path for a sealed episode when no shared directory is set.
    ///
    /// One per TEAM, never one per process: `taught.rs` builds several within
    /// the same binary, and a shared directory would let a dying team erase the
    /// acts of another still alive.
    fn seal_dir(&self) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "gatherelay_seal_{}_{}",
            std::process::id(),
            self.seal_dir_id
        ))
    }

    /// `%TEMP%`, outside any entrusted directory.** Measured:
    /// the single `gatherelay_imp_*` pattern — the imposed-demonstration path,
    /// four days of accumulation, from 25 to 29 July.
    pub fn run_episode(&mut self, env: &mut Gatherelay, greedy: bool) -> Stats {
        self.run_episode_reported(env, greedy).0
    }

    /// The plan is GREEDY (ε=0): a teacher shows what it DOES, not what it
    /// explores. The student (MAPPO) will explore on its own during PPO.
    pub fn capture_plan(&mut self, env: &mut Gatherelay) -> Vec<HashMap<usize, usize>> {
        let mut obs: HashMap<usize, LocalObservation> = env.reset(None);
        let n = self.learners.len();
        let mut plan: Vec<HashMap<usize, usize>> = Vec::new();

        while !env.terminated() && !env.truncated() {
            let mut actions: HashMap<usize, usize> = HashMap::with_capacity(n);
            for id in 0..n {
                let a = self.choose(env, id, &obs[&id], true);
                actions.insert(id, a);
            }
            plan.push(actions.clone());
            let bundle = env.step(&actions);
            obs = bundle.obs;
        }
        plan
    }

    /// [`Self::run_episode`] plus THE ACHIEVABLE of this episode, read after the
    /// reset (Regime II, step 1).
    pub fn run_episode_reported(
        &mut self,
        env: &mut Gatherelay,
        greedy: bool,
    ) -> (Stats, (u32, u32)) {
        self.run_episode_inner(env, greedy, None)
    }

    /// This records the other half. Each agent of each frame carries `answered` —
    /// TRUE on the tick the elder has just replied to that seat, derived from a
    /// RISING EDGE of [`Self::calls`], which is read-only and consumes no RNG.
    pub fn run_episode_recorded(
        &mut self,
        env: &mut Gatherelay,
        frames: &mut Vec<serde_json::Value>,
    ) -> (Stats, (u32, u32)) {
        self.run_episode_inner(env, false, Some(frames))
    }

    pub fn run_episode_greedy_recorded(
        &mut self,
        env: &mut Gatherelay,
        frames: &mut Vec<serde_json::Value>,
    ) -> (Stats, (u32, u32)) {
        self.run_episode_inner(env, true, Some(frames))
    }

    /// The one body both doors share. `frames`, when given, receives the header
    /// and one frame per tick — nothing else about the episode changes.
    fn run_episode_inner(
        &mut self,
        env: &mut Gatherelay,
        greedy: bool,
        mut frames: Option<&mut Vec<serde_json::Value>>,
    ) -> (Stats, (u32, u32)) {
        let mut obs: HashMap<usize, LocalObservation> = env.reset(None);
        let achievable = (env.oracle_far(), env.oracle_total());
        let n = self.learners.len();

        if let Some(f) = frames.as_deref_mut() {
            f.push(gatherelay::envs::gatherelay::record::header(env));
            f.push(env.record_frame());
        }

        while !env.terminated() && !env.truncated() {
            let mut actions: HashMap<usize, usize> = HashMap::with_capacity(n);
            let mut answered: Vec<bool> = Vec::with_capacity(if frames.is_some() { n } else { 0 });
            let mut taught: Vec<bool> = Vec::with_capacity(if frames.is_some() { n } else { 0 });
            for id in 0..n {
                let before = if frames.is_some() {
                    self.calls(id).1
                } else {
                    0
                };
                let a = self.choose(env, id, &obs[&id], greedy);
                if frames.is_some() {
                    answered.push(self.calls(id).1 > before);
                    taught.push(self.last_decision_was_unearned(id));
                }
                actions.insert(id, a);
            }

            // The elder's reply arrives DURING `choose`, hence in the state the last
            // pushed frame still shows. Attaching it to the frame written after
            // `env.step` dated it one tick late: on screen the gatherer moved and
            // THEN the gold fell, as if she had been helped for what she had just
            // done. *An instant marked on the following image tells the reverse of
            // its cause.*
            if let Some(agents) = frames
                .as_deref_mut()
                .and_then(|f| f.last_mut())
                .and_then(|prev| prev.get_mut("agents"))
                .and_then(|v| v.as_array_mut())
            {
                for (k, agent) in agents.iter_mut().enumerate() {
                    if let Some(&a) = answered.get(k) {
                        agent["answered"] = serde_json::json!(a);
                    }
                    if let Some(&l) = taught.get(k) {
                        agent["taught"] = serde_json::json!(l);
                    }
                }
            }

            let bundle = env.step(&actions);

            if let Some(f) = frames.as_deref_mut() {
                f.push(env.record_frame());
            }

            if !greedy || self.learn_on_exam {
                let ctx = self.encode_ctx;
                let rel = self.relative_keys;
                for id in 0..n {
                    let reward = bundle.rewards[&id] as f32;
                    let done = bundle.terminations[&id];
                    let (k_obs, k_next) = if rel {
                        (rel_obs(&obs[&id]), rel_obs(&bundle.obs[&id]))
                    } else {
                        (obs[&id].clone(), bundle.obs[&id].clone())
                    };
                    self.observe_one(
                        id,
                        k_obs,
                        actions[&id],
                        reward,
                        k_next,
                        done,
                        false,
                        &ctx,
                        &obs[&id],
                        &bundle.obs[&id],
                    );
                }
            }
            obs = bundle.obs;
        }

        if !greedy || self.seal_on_exam {
            self.sealed_episodes += 1;
            self.flush_episodes();
        }

        self.episodes_total += 1;
        if env.truncated() && !env.terminated() {
            self.episodes_truncated += 1;
        }

        (env.stats(), achievable)
    }

    pub fn truncation(&self) -> (u64, u64) {
        (self.episodes_truncated, self.episodes_total)
    }

    /// A tutor that always speaks. See [`Self::run_imposed_maybe`] for one that
    /// may ABSTAIN — the two share a body, so a tutor cannot accidentally be
    /// measured against a different imposition path than its own control.
    pub fn run_imposed<F>(&mut self, env: &mut Gatherelay, mut tutor: F) -> Stats
    where
        F: FnMut(Showing) -> usize,
    {
        self.run_imposed_maybe(env, |s| Some(tutor(s))).0
    }

    /// Returns `(Stats, silences)`: the number of steps where the tutor
    /// proposed nothing and the pupil played ITS OWN action.
    ///
    /// # Why abstention is an instrument and not a convenience
    ///
    /// - **falling back on a scripted tutor** would mix TWO masters under a
    ///   single name, and the delta would stop being readable;
    /// - **forcing the least distant act** would propose gestures outside their
    ///   domain, precisely what the abstention margin exists to refuse;
    /// - **staying silent AND COUNTING** lets the pupil play, and turns the
    ///   silence into a quantity.
    ///
    /// An abstained step consumes one draw more than a tutored one — the same
    /// surcharge as an ILLEGAL gesture, which already draws its substitute. An
    /// arm's stream therefore drifts with its silence rate.
    ///
    /// **This is not a defect.** Stream alignment holds BETWEEN TWO VERSIONS OF
    /// THE SAME ARM, never between two arms: an arm and its witness diverge
    /// anyway from the first differing gesture. *Someone will want to "correct"
    /// this one day; this paragraph is here for them.*
    pub fn run_imposed_maybe<F>(&mut self, env: &mut Gatherelay, mut tutor: F) -> (Stats, usize)
    where
        F: FnMut(Showing) -> Option<usize>,
    {
        let mut silences: usize = 0;
        let mut obs: HashMap<usize, LocalObservation> = env.reset(None);
        let ctx = self.encode_ctx;
        let n = self.learners.len();

        while !env.terminated() && !env.truncated() {
            let mut actions: HashMap<usize, usize> = HashMap::with_capacity(n);
            for id in 0..n {
                let rel_obs_buf;
                let obs_for_regard = if self.relative_keys {
                    rel_obs_buf = rel_obs(&obs[&id]);
                    &rel_obs_buf
                } else {
                    &obs[&id]
                };
                let encoded = encode_features(obs_for_regard, &ctx);
                let legal_regard = env.available_actions(id);
                if let TeamLearner::External(a) = &mut self.learners[id] {
                    let _ = a.decide(
                        Percept {
                            obs: obs_for_regard,
                            features: &encoded,
                        },
                        &legal_regard,
                    );
                }
                let legal = env.available_actions(id);
                // It consumed one `next_u32` on EVERY call to pick the substitute.
                // Removing it would shift the whole run's RNG stream, and any
                // before/after comparison would then measure two changes instead of
                // one. This is C5's third refutation, literally: "C5, λ = 0.200
                // constant, RNG STREAM SHIFTED → 0 · 0 · 0".
                //
                // It will go in a commit of its own, whose only subject is the shift —
                // so that the shift is the thing being measured.
                let _ = self.next_u32();
                // The tutor is an OMNISCIENT expert: it sees the true tree
                // positions, ground baskets, teammate positions, and camp
                // direction — regardless of radius_vision. The learner still
                // sees the honest (possibly r=3) observation. Only the
                // tutor's action benefits from the global view.
                let tutor_obs = tutor_view(env, &obs[&id], id);
                let proposed = tutor(Showing {
                    id,
                    tutor_obs: &tutor_obs,
                    obs: &obs[&id],
                    legal: &legal,
                    max_fatigue: ctx.max_fatigue,
                });
                let action = match proposed {
                    // The tutor speaks, and the world allows it.
                    Some(raw) if legal.contains(&raw) => raw,
                    // The tutor speaks, and the world refuses: legal substitution, as
                    // it has always been.
                    Some(_) => legal[(self.next_u32() as usize) % legal.len().max(1)],
                    None => {
                        silences += 1;
                        let own = obs[&id].clone();
                        self.choose(env, id, &own, false)
                    }
                };
                actions.insert(id, action);
            }
            let bundle = env.step(&actions);
            let rel = self.relative_keys;
            for id in 0..n {
                let reward = bundle.rewards[&id] as f32;
                let done = bundle.terminations[&id];
                let (k_obs, k_next) = if rel {
                    (rel_obs(&obs[&id]), rel_obs(&bundle.obs[&id]))
                } else {
                    (obs[&id].clone(), bundle.obs[&id].clone())
                };
                self.observe_one(
                    id,
                    k_obs,
                    actions[&id],
                    reward,
                    k_next,
                    done,
                    true,
                    &ctx,
                    &obs[&id],
                    &bundle.obs[&id],
                );
            }
            obs = bundle.obs;
        }

        self.sealed_episodes += 1;
        self.flush_episodes();
        (env.stats(), silences)
    }

    pub fn run_scripted(&mut self, env: &mut Gatherelay, plan: &[HashMap<usize, usize>]) -> Stats {
        let mut obs: HashMap<usize, LocalObservation> = env.reset(None);
        let ctx = self.encode_ctx;

        for actions in plan {
            if env.terminated() || env.truncated() {
                break;
            }
            let mut ids: Vec<usize> = actions.keys().copied().collect();
            ids.sort_unstable();
            for &id in &ids {
                let rel_obs_buf;
                let obs_for_regard = if self.relative_keys {
                    rel_obs_buf = rel_obs(&obs[&id]);
                    &rel_obs_buf
                } else {
                    &obs[&id]
                };
                let encoded = encode_features(obs_for_regard, &ctx);
                let legal_regard = env.available_actions(id);
                if let TeamLearner::External(a) = &mut self.learners[id] {
                    let _ = a.decide(
                        Percept {
                            obs: obs_for_regard,
                            features: &encoded,
                        },
                        &legal_regard,
                    );
                }
            }
            let bundle = env.step(actions);
            let rel = self.relative_keys;
            for &id in &ids {
                let action = actions[&id];
                let reward = bundle.rewards[&id] as f32;
                let done = bundle.terminations[&id];
                let (k_obs, k_next) = if rel {
                    (rel_obs(&obs[&id]), rel_obs(&bundle.obs[&id]))
                } else {
                    (obs[&id].clone(), bundle.obs[&id].clone())
                };
                self.observe_one(
                    id,
                    k_obs,
                    action,
                    reward,
                    k_next,
                    done,
                    true,
                    &ctx,
                    &obs[&id],
                    &bundle.obs[&id],
                );
            }
            obs = bundle.obs;
        }

        self.sealed_episodes += 1;
        self.flush_episodes();
        env.stats()
    }

    /// This agent's MATURE policy on a given observation — what becomes THE
    /// LESSON when an elder teaches a novice. No legality masking here:
    /// `run_imposed` substitutes a legal action when needed, and counts it.
    ///
    /// `self.learners[0]`, hard-coded. For a caller asking about ONE agent that
    /// is correct. For a caller demonstrating to a TEAM it is not: both seats
    /// receive seat 0's answer, so two agents do the same thing — and **the
    /// relay is precisely two agents doing complementary things.**
    ///
    /// ```text
    /// the teacher ALONE, greedy (run_episode, each seat its own learner)
    ///     near=40  far=1386  relays=381
    /// the same teacher DEMONSTRATING through this method, both seats
    ///     demo_far=0
    /// ```
    pub fn greedy_of(&mut self, obs: &LocalObservation) -> usize {
        let ctx = self.encode_ctx;
        let key = if self.relative_keys {
            rel_obs(obs)
        } else {
            obs.clone()
        };
        match &mut self.learners[0] {
            // Tabular learners only expose `greedy_among` (masked): with no
            // env at hand, return their best action among ALL of them.
            TeamLearner::Baseline(a) => a.greedy_among(&key, &all_actions()),
            TeamLearner::Mc(a) => a.greedy_among(&key, &all_actions()),
            TeamLearner::Sarsa(a) => a.greedy_among(&key, &all_actions()),
            TeamLearner::SarsaLambda(a) => a.greedy_among(&key, &all_actions()),
            TeamLearner::QLambda(a) => a.greedy_among(&key, &all_actions()),
            TeamLearner::ActorCritic(a) => a.greedy_among(&key, &all_actions()),
            TeamLearner::Bc(a) => a.greedy_among(&key, &all_actions()),
            TeamLearner::External(a) => {
                let encoded = encode_features(obs, &ctx);
                a.greedy(
                    Percept {
                        obs,
                        features: &encoded,
                    },
                    &all_actions(),
                )
            }
        }
    }

    /// The mature policy **OF ONE SEAT**, masked by what the world allows.
    ///
    /// *The seat.* [`Self::greedy_of`] and [`Self::greedy_of_legal`] read
    /// `learners[0]` — one agent's table, whoever asks. On a bench whose whole
    /// object is a RELAY, that hands both roles the same policy: the carrier's
    /// answer is given to the receiver, and the gesture cannot complete.
    /// Measured: a SARSA master scoring `far = 2250` alone
    /// demonstrated `far = 0 (RELAYED 0)` when its seat-0 policy was imposed on
    /// both agents. *The master was not weak; it was asked the wrong seat's
    /// question.*
    ///
    /// *The mask.* Unmasked, a tabular learner elects among ALL actions and the
    /// driver substitutes a RANDOM legal one when the choice is illegal — so a
    /// demonstration becomes partly noise, silently.
    pub fn greedy_of_seat(&mut self, id: usize, obs: &LocalObservation, legal: &[usize]) -> usize {
        let ctx = self.encode_ctx;
        let key = if self.relative_keys {
            rel_obs(obs)
        } else {
            obs.clone()
        };
        match &mut self.learners[id] {
            TeamLearner::Baseline(a) => a.greedy_among(&key, legal),
            TeamLearner::Mc(a) => a.greedy_among(&key, legal),
            TeamLearner::Sarsa(a) => a.greedy_among(&key, legal),
            TeamLearner::SarsaLambda(a) => a.greedy_among(&key, legal),
            TeamLearner::QLambda(a) => a.greedy_among(&key, legal),
            TeamLearner::ActorCritic(a) => a.greedy_among(&key, legal),
            TeamLearner::Bc(a) => a.greedy_among(&key, legal),
            TeamLearner::External(a) => {
                let encoded = encode_features(obs, &ctx);
                a.greedy(
                    Percept {
                        obs,
                        features: &encoded,
                    },
                    legal,
                )
            }
        }
    }

    /// The elder's mature policy, asked the way the elder lives: **masked by
    /// what the world actually allows**.
    pub fn greedy_of_legal(&mut self, obs: &LocalObservation, legal: &[usize]) -> usize {
        let ctx = self.encode_ctx;
        match &mut self.learners[0] {
            TeamLearner::External(a) => {
                let encoded = encode_features(obs, &ctx);
                a.greedy(
                    Percept {
                        obs,
                        features: &encoded,
                    },
                    legal,
                )
            }
            _ => self.greedy_of(obs),
        }
    }

    /// Greedy action of one agent from the current env state (recording loop).
    pub fn greedy_from_env(&mut self, env: &Gatherelay, id: usize) -> usize {
        let obs = gatherelay::envs::gatherelay::observation::observe(env, id);
        self.choose(env, id, &obs, true)
    }
}

pub(crate) fn tutor_view(env: &Gatherelay, own: &LocalObservation, id: usize) -> LocalObservation {
    let state = env.state();
    let w = env.config.width as i32;
    let (ax, ay) = (own.position as i32 % w, own.position as i32 / w);
    let rel = |cell: u16| -> (i8, i8) {
        let (cx, cy) = ((cell as i32) % w, (cell as i32) / w);
        ((cx - ax) as i8, (cy - ay) as i8)
    };
    // True trees: inject BOTH near and far trees. The tutor
    // targets the nearest tree with fruit — natural rule.
    // Trees carry the FRACTION they still hold, by their own scale
    // — see `observation::TREE_LEVELS`. The tutor's omniscient view
    // must quantise exactly as the honest one does, or it would
    // arbitrate on a world the learners cannot see.
    let trees: Vec<(i8, i8, u8)> = {
        use gatherelay::envs::gatherelay::observation::tree_level;
        let (ndx, ndy) = rel(state.near_tree);
        let (fdx, fdy) = rel(state.far_tree);
        let lvl = |bears: bool, remaining: u8| {
            if bears { tree_level(remaining) } else { 0 }
        };
        vec![
            (ndx, ndy, lvl(state.tree_fruits[0], env.config.near_value)),
            (fdx, fdy, lvl(state.tree_fruits[1], state.far_yield)),
        ]
    };
    // True ground baskets (all, not just visible).
    let mut baskets: Vec<(i8, i8)> = state
        .ground_baskets
        .iter()
        .enumerate()
        .filter_map(|(c, b)| b.and_then(|_| Some(rel(c as u16))))
        .collect();
    baskets.sort_unstable();
    // True teammate positions.
    let teammates: Vec<(i8, i8)> = state
        .positions
        .iter()
        .enumerate()
        .filter(|&(other, _)| other != id)
        .map(|(_, &cell)| rel(cell))
        .collect();
    let (cx, cy) = (env.config.camp.0 as i32 - ax, env.config.camp.1 as i32 - ay);
    LocalObservation {
        position: own.position,
        carrying: own.carrying,
        visible_trees: trees,
        visible_baskets: baskets,
        visible_teammates: teammates,
        visible_markers: own.visible_markers.clone(),
        camp_dir: (cx.signum() as i8, cy.signum() as i8),
        camp_dist: (cx.unsigned_abs() + cy.unsigned_abs()) as u16,
    }
}
