//! MAPPO — the **CTDE Deep-MARL witness** (Yu et al. 2022): a shared actor
//! (decentralized execution over local features + agent-id) trained with a
//! **centralized critic** that sees the global state, GAE advantages, and the
//! PPO clipped objective. The centralized critic is the ingredient independent
//! learners lack — it credits joint behavior, so the cooperative relay can be
//! learned.
//!
//! Demonstrations bootstrap the actor via behavior cloning (imitation of the
//! scripted relay); PPO then refines. Pure `f32` over [`crate::policies::nn::DeepMlp`].
//!
//! A first, weaker team (shallow `Mlp`, no value normalization) lived here
//! previously. Only [`MappoStrongTeam`] ever entered the benchmark: a
//! contestant is measured at its best, so the weak variant was cut.

use gatherelay::rng::Rng;
use std::collections::HashMap;

use crate::policies::nn::{Activation, DeepMlp};
use gatherelay::envs::gatherelay::observation::{EncodeCtx, FEATURE_DIM, encode_features, observe};
use gatherelay::envs::gatherelay::{Gatherelay, LocalObservation, N_ACTIONS, Stats};
use gatherelay::multi_agent::{AgentId, MultiAgentEnv};

/// Running mean/variance for value normalization (Welford online).
struct ValueNorm {
    mean: f32,
    var: f32,
    count: f32,
}
impl ValueNorm {
    fn new() -> Self {
        Self {
            mean: 0.0,
            var: 1.0,
            count: 0.0,
        }
    }
    fn update(&mut self, returns: &[f32]) {
        for &x in returns {
            self.count += 1.0;
            let delta = x - self.mean;
            self.mean += delta / self.count;
            let delta2 = x - self.mean;
            self.var += delta * delta2;
        }
        if self.count > 1.0 {
            self.var /= self.count;
        }
    }
    fn normalize(&self, x: f32) -> f32 {
        (x - self.mean) / self.var.sqrt().max(1e-8)
    }
}

/// One agent's decision within a tick (strong version — stores critic input).
struct StrongAgentStep {
    input: Vec<f32>,
    action: usize,
    old_logp: f32,
    legal: Vec<usize>,
}
/// One environment tick (strong version — stores augmented critic input).
struct StrongTick {
    critic_in: Vec<f32>,
    reward: f32,
    agents: Vec<StrongAgentStep>,
}
/// One collected episode, **and the way it ended**.
///
/// But `0.0` is only right if the WORLD has ended. When it is the CLOCK that
/// stops the episode — measured at **58–92 % of episodes** depending on the
/// cell — the value of the final state is whatever the critic gives it, and
/// zeroing it teaches "the rest was worth nothing" about a state from which
/// there was still work to do.
struct StrongEpisode {
    ticks: Vec<StrongTick>,
    /// The critic input for the FINAL state — present **only** if the episode
    /// was truncated.
    critic_in_final: Option<Vec<f32>>,
}

/// The regard never trains anything: it shapes what the pupil DOES, and PPO
/// credits what it did (`old_logp` is the biased log-probability — the ratio is
/// taken against the behaviour that actually acted). Same RNG consumption on
/// both paths: one draw per decision, after the bias.
pub type AskHook<'a> = &'a mut dyn FnMut(&[f32], usize, &[usize], &[f32]) -> Option<Vec<f32>>;

fn regarded(probs: &[f32], legal: &[usize], bias: &[f32]) -> Vec<f32> {
    let mut out = probs.to_vec();
    let mut z = 0.0f32;
    for &j in legal {
        let b = bias.get(j).copied().unwrap_or(0.0);
        out[j] = probs[j] * b.exp();
        z += out[j];
    }
    if z > 0.0 && z.is_finite() {
        for &j in legal {
            out[j] /= z;
        }
        out
    } else {
        probs.to_vec()
    }
}

pub struct MappoStrongTeam {
    actor: DeepMlp,
    critic: DeepMlp,
    n_agents: usize,
    gamma: f32,
    lam: f32,
    clip: f32,
    ent: f32,
    epochs: usize,
    rollout: usize,
    max_grad_norm: f32,
    value_norm: ValueNorm,
    buf: Vec<StrongEpisode>,
    rng: Rng,
}

impl MappoStrongTeam {
    pub fn new(env: &Gatherelay, seed: u64) -> Self {
        let n_agents = env.n_agents();
        let actor_in = FEATURE_DIM + n_agents;
        let gdim = env.get_global_state().len();
        let critic_in = gdim + n_agents * FEATURE_DIM;
        Self {
            actor: DeepMlp::new(
                actor_in,
                &[256, 256],
                N_ACTIONS,
                3e-4,
                seed,
                Activation::Tanh,
            ),
            critic: DeepMlp::new(
                critic_in,
                &[256, 256],
                1,
                1e-3,
                seed ^ 0xDEAD,
                Activation::Tanh,
            ),
            n_agents,
            gamma: 0.99,
            lam: 0.95,
            clip: 0.2,
            ent: 0.01,
            epochs: 5,
            rollout: 16,
            max_grad_norm: 1.0,
            value_norm: ValueNorm::new(),
            buf: Vec::new(),
            rng: Rng::seeded(seed),
        }
    }
    pub fn set_epsilon(&mut self, _e: f32) {}

    fn next_f32(&mut self) -> f32 {
        self.rng.next_f32()
    }

    fn actor_input(env: &Gatherelay, id: usize, n_agents: usize, ctx: &EncodeCtx) -> Vec<f32> {
        let mut v = encode_features(&observe(env, id), ctx);
        for a in 0..n_agents {
            v.push(if a == id { 1.0 } else { 0.0 });
        }
        v
    }

    /// Augmented critic input: global state + concat(local obs for each agent).
    fn critic_input(env: &Gatherelay, n_agents: usize, ctx: &EncodeCtx) -> Vec<f32> {
        let mut v = env.get_global_state();
        for id in 0..n_agents {
            let local = encode_features(&observe(env, id), ctx);
            v.extend_from_slice(&local);
        }
        v
    }

    fn act(&mut self, input: &[f32], legal: &[usize], greedy: bool) -> usize {
        self.act_with_probs(input, legal, greedy).0
    }

    /// `act` computed `policy(input, legal)` and THREW IT AWAY; the caller
    /// immediately chained into `logprob(input, legal, a)`, which is
    /// `policy(input, legal)[a].max(1e-8).ln()` — **a second full forward pass, on
    /// the same input, at the same tick.**
    fn act_with_probs(
        &mut self,
        input: &[f32],
        legal: &[usize],
        greedy: bool,
    ) -> (usize, Vec<f32>) {
        let probs = self.actor.policy(input, legal);
        let chosen = Self::pick(&probs, legal, greedy, || self.next_f32());
        (chosen, probs)
    }

    fn pick(probs: &[f32], legal: &[usize], greedy: bool, mut draw: impl FnMut() -> f32) -> usize {
        if greedy {
            let mut best = legal[0];
            let mut bv = f32::NEG_INFINITY;
            for &j in legal {
                if probs[j] > bv {
                    bv = probs[j];
                    best = j;
                }
            }
            return best;
        }
        let r = draw();
        let mut acc = 0.0;
        for &j in legal {
            acc += probs[j];
            if r <= acc {
                return j;
            }
        }
        *legal.last().unwrap()
    }

    pub fn run_episode(&mut self, env: &mut Gatherelay, greedy: bool) -> Stats {
        self.run_episode_reported(env, greedy).0
    }

    /// [`Self::run_episode`] plus THE ACHIEVABLE of this episode, read after the
    /// reset — the same contract as the harness's `IqlTeam`, so the two arms
    /// share one denominator. *A rate printed for some arms and not others
    /// compares nothing.*
    pub fn run_episode_reported(
        &mut self,
        env: &mut Gatherelay,
        greedy: bool,
    ) -> (Stats, (u32, u32)) {
        self.run_episode_inner(env, greedy, None, None)
    }

    pub fn run_episode_asking_greedy(
        &mut self,
        env: &mut Gatherelay,
        hook: AskHook<'_>,
    ) -> (Stats, (u32, u32)) {
        self.run_episode_inner(env, true, Some(hook), None)
    }

    pub fn run_episode_greedy_recorded(
        &mut self,
        env: &mut Gatherelay,
        frames: &mut Vec<serde_json::Value>,
    ) -> (Stats, (u32, u32)) {
        self.run_episode_inner(env, true, None, Some(frames))
    }

    fn run_episode_inner(
        &mut self,
        env: &mut Gatherelay,
        greedy: bool,
        mut hook: Option<AskHook<'_>>,
        mut frames: Option<&mut Vec<serde_json::Value>>,
    ) -> (Stats, (u32, u32)) {
        // Hoisted: `EncodeCtx::from_config` is a pure read of the config, and
        // it was remade on every call — three times per tick.
        let ctx = EncodeCtx::from_config(&env.config);
        env.reset(None);
        if let Some(f) = frames.as_deref_mut() {
            f.push(gatherelay::envs::gatherelay::record::header(env));
            f.push(env.record_frame());
        }
        let achievable = (env.oracle_far(), env.oracle_total());
        let n = self.n_agents;
        let mut episode = StrongEpisode {
            ticks: Vec::new(),
            critic_in_final: None,
        };
        while !env.terminated() && !env.truncated() {
            let cin = Self::critic_input(env, n, &ctx);
            let inputs: Vec<Vec<f32>> = (0..n)
                .map(|id| Self::actor_input(env, id, n, &ctx))
                .collect();
            let legals: Vec<Vec<usize>> = (0..n).map(|id| env.available_actions(id)).collect();
            let mut actions = HashMap::with_capacity(n);
            let mut steps = Vec::with_capacity(n);
            for id in 0..n {
                let (a, probs) = match hook.as_deref_mut() {
                    None => self.act_with_probs(&inputs[id], &legals[id], greedy),
                    Some(h) => {
                        let own = self.actor.policy(&inputs[id], &legals[id]);
                        let probs = match h(&inputs[id], id, &legals[id], &own) {
                            Some(bias) => regarded(&own, &legals[id], &bias),
                            None => own,
                        };
                        let a = Self::pick(&probs, &legals[id], greedy, || self.next_f32());
                        (a, probs)
                    }
                };
                actions.insert(id, a);
                if !greedy {
                    let lp = probs[a].max(1e-8).ln();
                    steps.push(StrongAgentStep {
                        input: inputs[id].clone(),
                        action: a,
                        old_logp: lp,
                        legal: legals[id].clone(),
                    });
                }
            }
            let bundle = env.step(&actions);
            if let Some(f) = frames.as_deref_mut() {
                f.push(env.record_frame());
            }
            if !greedy {
                episode.ticks.push(StrongTick {
                    critic_in: cin,
                    reward: bundle.rewards[&0] as f32,
                    agents: steps,
                });
            }
        }
        if !greedy {
            // If it is the CLOCK that stopped the episode, we keep the critic
            // input for the final state: GAE will bootstrap on it instead of
            // zeroing it. If it is the WORLD that ended — `max_cycles` reached, or
            // nothing left to harvest — `None`, and `V(s_T) = 0` is then RIGHT.
            if env.truncated() && !env.terminated() {
                episode.critic_in_final = Some(Self::critic_input(env, n, &ctx));
            }
            self.buf.push(episode);
            if self.buf.len() >= self.rollout {
                self.update();
                self.buf.clear();
            }
        }
        (env.stats(), achievable)
    }

    /// Behavior-cloning warmup on a scripted demo plan (fixed layout).
    pub fn run_scripted(&mut self, env: &mut Gatherelay, plan: &[HashMap<AgentId, usize>]) {
        // Hoisted: `EncodeCtx::from_config` is a pure read of the config, and
        // it was remade on every call — three times per tick.
        let ctx = EncodeCtx::from_config(&env.config);
        env.reset(None);
        let n = self.n_agents;
        let mut bc: Vec<(Vec<f32>, usize, f32, Vec<usize>)> = Vec::new();
        for actions in plan {
            if env.terminated() || env.truncated() {
                break;
            }
            for id in 0..n {
                let input = Self::actor_input(env, id, n, &ctx);
                let legal = env.available_actions(id);
                if let Some(&a) = actions.get(&id) {
                    bc.push((input, a, 1.0, legal));
                }
            }
            env.step(actions);
        }
        self.actor.train_pg_batch(&bc, self.max_grad_norm);
    }

    /// Behavior-cloning warmup with a reactive tutor (for variable layouts).
    /// The tutor is an OMNISCIENT expert — the SAME privilege the IQL demo
    /// path grants (information parity across models): true trees, ALL
    /// ground baskets, true teammates, true camp. The BC input stays the
    /// HONEST observation — only the tutor's action benefits.
    pub fn run_imposed<F>(&mut self, env: &mut Gatherelay, mut tutor: F) -> Stats
    where
        F: FnMut(usize, &LocalObservation, &LocalObservation, u8, &[usize]) -> usize,
    {
        // Hoisted: `EncodeCtx::from_config` is a pure read of the config, and
        // it was remade on every call — three times per tick.
        let ctx = EncodeCtx::from_config(&env.config);
        env.reset(None);
        let n = self.n_agents;
        let max_fatigue = env.config.max_fatigue();
        let mut bc: Vec<(Vec<f32>, usize, f32, Vec<usize>)> = Vec::new();
        while !env.terminated() && !env.truncated() {
            let mut actions = HashMap::with_capacity(n);
            for id in 0..n {
                let input = Self::actor_input(env, id, n, &ctx);
                let legal = env.available_actions(id);
                let tutor_obs = Self::omniscient_tutor_obs(env, id);
                let honest = observe(env, id);
                let a = tutor(id, &tutor_obs, &honest, max_fatigue, &legal);
                bc.push((input, a, 1.0, legal));
                actions.insert(id, a);
            }
            env.step(&actions);
        }
        let stats = env.stats();
        self.actor.train_pg_batch(&bc, self.max_grad_norm);
        stats
    }

    /// The omniscient view handed to a demo tutor — mirrors byte-for-byte the
    /// construction in `gatherelay-harness::iql::run_imposed`, so every
    /// model's demonstrations come from an EQUALLY informed teacher (the
    /// campaign's parity-of-information lesson, made structural).
    fn omniscient_tutor_obs(env: &Gatherelay, id: usize) -> LocalObservation {
        let honest = observe(env, id);
        let state = env.state();
        let w = env.config.width as i32;
        let (ax, ay) = (honest.position as i32 % w, honest.position as i32 / w);
        let rel = |cell: u16| -> (i8, i8) {
            let (cx, cy) = ((cell as i32) % w, (cell as i32) / w);
            ((cx - ax) as i8, (cy - ay) as i8)
        };
        // Trees carry the FRACTION they still hold, by their own scale — see
        // `crate::envs::gatherelay::observation::TREE_LEVELS`. The omniscient view must quantise exactly
        // as the honest one does, or the tutor would see a world the learners
        // cannot.
        let trees: Vec<(i8, i8, u8)> = {
            let (ndx, ndy) = rel(state.near_tree);
            let (fdx, fdy) = rel(state.far_tree);
            use gatherelay::envs::gatherelay::observation::tree_level;
            let lvl = |bears: bool, remaining: u8| if bears { tree_level(remaining) } else { 0 };
            vec![
                (ndx, ndy, lvl(state.tree_fruits[0], env.config.near_value)),
                (fdx, fdy, lvl(state.tree_fruits[1], state.far_yield)),
            ]
        };
        let mut baskets: Vec<(i8, i8)> = state
            .ground_baskets
            .iter()
            .enumerate()
            .filter_map(|(c, b)| b.map(|_| rel(c as u16)))
            .collect();
        baskets.sort_unstable();
        let teammates: Vec<(i8, i8)> = state
            .positions
            .iter()
            .enumerate()
            .filter(|&(other, _)| other != id)
            .map(|(_, &cell)| rel(cell))
            .collect();
        let (cx, cy) = (env.config.camp.0 as i32 - ax, env.config.camp.1 as i32 - ay);
        LocalObservation {
            position: honest.position,
            carrying: honest.carrying,
            visible_trees: trees,
            visible_baskets: baskets,
            visible_teammates: teammates,
            visible_markers: honest.visible_markers.clone(),
            camp_dir: (cx.signum() as i8, cy.signum() as i8),
            camp_dist: (cx.unsigned_abs() + cy.unsigned_abs()) as u16,
        }
    }

    /// It was computed one line above and handed only to the BC row, never to
    /// the tutor being asked. A hand-written tutor does not care: it proposes
    /// what the world allows by construction. A LEARNED tutor does — unmasked,
    /// it elects among all actions and the driver then substitutes a random legal
    /// one, so **the demonstration becomes partly noise, silently**
    /// (`IqlTeam::greedy_of_seat` carries that measurement).
    pub fn collect_imposed_stats<F>(
        &self,
        env: &mut Gatherelay,
        mut tutor: F,
        bc: &mut Vec<(Vec<f32>, usize, f32, Vec<usize>)>,
        weight: f32,
    ) -> Stats
    where
        F: FnMut(usize, &LocalObservation, &LocalObservation, u8, &[usize]) -> usize,
    {
        // Hoisted: `EncodeCtx::from_config` is a pure read of the config, and
        // it was remade on every call — three times per tick.
        let ctx = EncodeCtx::from_config(&env.config);
        env.reset(None);
        let n = self.n_agents;
        let max_fatigue = env.config.max_fatigue();
        while !env.terminated() && !env.truncated() {
            let mut actions = HashMap::with_capacity(n);
            for id in 0..n {
                let input = Self::actor_input(env, id, n, &ctx);
                let legal = env.available_actions(id);
                // Information parity: the tutor gets the SAME omniscient
                // view as the IQL demo path; the BC input stays honest.
                let tutor_obs = Self::omniscient_tutor_obs(env, id);
                let honest = observe(env, id);
                let a = tutor(id, &tutor_obs, &honest, max_fatigue, &legal);
                bc.push((input, a, weight, legal));
                actions.insert(id, a);
            }
            env.step(&actions);
        }
        env.stats()
    }

    pub fn collect_scripted_stats(
        &self,
        env: &mut Gatherelay,
        plan: &[HashMap<AgentId, usize>],
        bc: &mut Vec<(Vec<f32>, usize, f32, Vec<usize>)>,
        weight: f32,
    ) -> Stats {
        // Hoisted: `EncodeCtx::from_config` is a pure read of the config, and
        // it was remade on every call — three times per tick.
        let ctx = EncodeCtx::from_config(&env.config);
        env.reset(None);
        let n = self.n_agents;
        for actions in plan {
            if env.terminated() || env.truncated() {
                break;
            }
            for id in 0..n {
                let input = Self::actor_input(env, id, n, &ctx);
                let legal = env.available_actions(id);
                if let Some(&a) = actions.get(&id) {
                    bc.push((input, a, weight, legal));
                }
            }
            env.step(actions);
        }
        env.stats()
    }

    /// Returns `(perm, chunks)`: the concatenated shuffle of every epoch, and the
    /// `(base, n)` pair of every minibatch. Both are computed by **this** LCG —
    /// the one three lines below in `train_bc` — because a device that reshuffled
    /// on its own would train on a different sample order, and the two runs would
    /// then differ for a reason nobody could attribute.
    pub fn bc_schedule(&self, n_samples: usize, epochs: usize) -> (Vec<u32>, Vec<u32>) {
        let batch_size = 256usize;
        let mut rng = self.rng.state();
        let mut perm = Vec::with_capacity(n_samples * epochs);
        let mut chunks = Vec::new();

        for _ in 0..epochs {
            // The SAME shuffle as `train_bc` below — same LCG, same constants,
            // same order of swaps. Anything else and the two paths would train on
            // different data.
            let mut idx: Vec<usize> = (0..n_samples).collect();
            for i in (1..idx.len()).rev() {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = (rng >> 33) as usize % (i + 1);
                idx.swap(i, j);
            }

            // `perm.len()` IS the base of this epoch's first chunk — the array is
            // one long concatenation, so the cursor never wraps.
            let mut base = perm.len();
            let mut left = n_samples;
            while left > 0 {
                let n = left.min(batch_size);
                chunks.push(base as u32);
                chunks.push(n as u32);
                base += n;
                left -= n;
            }

            perm.extend(idx.iter().map(|&i| i as u32));
        }
        (perm, chunks)
    }

    /// The actor, for a trainer that lives outside this crate.
    pub fn actor_mut(&mut self) -> &mut DeepMlp {
        &mut self.actor
    }

    pub fn max_grad_norm(&self) -> f32 {
        self.max_grad_norm
    }

    pub fn train_bc(&mut self, bc: &[(Vec<f32>, usize, f32, Vec<usize>)], epochs: usize) {
        if bc.is_empty() {
            return;
        }
        let batch_size = 256;
        let mut rng = self.rng.state();
        for _ in 0..epochs {
            // Shuffle indices for mini-batch training.
            let mut idx: Vec<usize> = (0..bc.len()).collect();
            for i in (1..idx.len()).rev() {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = (rng >> 33) as usize % (i + 1);
                idx.swap(i, j);
            }
            for chunk in idx.chunks(batch_size) {
                self.actor.train_pg_indexed(bc, chunk, self.max_grad_norm);
            }
        }
        // ὑ2 The LCG ADVANCED the shared state, and the xorshift resumes from where it
        // left it. That coupling is the original behaviour, so it is written back — not
        // reseeded, which would restart a stream mid-run.
        self.rng = Rng::from_state(rng);
    }

    /// Fortified PPO update: ValueNorm + value clipping + grad clipping + 5 epochs.
    fn update(&mut self) {
        let mut actor_batch: Vec<crate::policies::nn::PpoSample> = Vec::new();
        let mut critic_batch: Vec<crate::policies::nn::CriticSample> = Vec::new();
        let mut all_returns: Vec<f32> = Vec::new();

        for ep in &self.buf {
            let len = ep.ticks.len();
            let values: Vec<f32> = ep
                .ticks
                .iter()
                .map(|t| self.critic.predict(&t.critic_in)[0])
                .collect();
            let mut adv = vec![0.0f32; len];
            let mut gae = 0.0f32;
            for t in (0..len).rev() {
                let next_v = if t + 1 < len {
                    values[t + 1]
                } else {
                    match &ep.critic_in_final {
                        Some(cin) => self.critic.predict(cin)[0],
                        None => 0.0,
                    }
                };
                let delta = ep.ticks[t].reward + self.gamma * next_v - values[t];
                gae = delta + self.gamma * self.lam * gae;
                adv[t] = gae;
            }
            for t in 0..len {
                let ret = adv[t] + values[t];
                all_returns.push(ret);
                critic_batch.push((
                    ep.ticks[t].critic_in.clone(),
                    values[t],
                    vec![ret],
                    vec![true],
                ));
                for st in &ep.ticks[t].agents {
                    actor_batch.push((
                        st.input.clone(),
                        st.action,
                        st.old_logp,
                        adv[t],
                        st.legal.clone(),
                    ));
                }
            }
        }

        // Update running value statistics.
        self.value_norm.update(&all_returns);

        // Normalize critic targets with ValueNorm.
        for cb in &mut critic_batch {
            cb.2[0] = self.value_norm.normalize(cb.2[0]);
        }

        // Standardize advantages.
        let m = actor_batch.iter().map(|b| b.3).sum::<f32>() / actor_batch.len().max(1) as f32;
        let v = actor_batch
            .iter()
            .map(|b| (b.3 - m) * (b.3 - m))
            .sum::<f32>()
            / actor_batch.len().max(1) as f32;
        let sd = v.sqrt().max(1e-3);
        for b in &mut actor_batch {
            b.3 = (b.3 - m) / sd;
        }

        for _ in 0..self.epochs {
            self.actor
                .train_ppo_batch(&actor_batch, self.clip, self.ent, self.max_grad_norm);
            self.critic
                .train_batch_clipped(&critic_batch, self.clip, self.max_grad_norm);
        }
    }

    pub fn greedy_action(&mut self, env: &Gatherelay, id: usize) -> usize {
        // Hoisted: `EncodeCtx::from_config` is a pure read of the config, and
        // it was remade on every call — three times per tick.
        let ctx = EncodeCtx::from_config(&env.config);
        let input = Self::actor_input(env, id, self.n_agents, &ctx);
        let legal = env.available_actions(id);
        self.act(&input, &legal, true)
    }

    pub fn greedy_action_regarded(
        &mut self,
        env: &Gatherelay,
        id: usize,
        hook: AskHook<'_>,
    ) -> usize {
        let ctx = EncodeCtx::from_config(&env.config);
        let input = Self::actor_input(env, id, self.n_agents, &ctx);
        let legal = env.available_actions(id);
        let own = self.actor.policy(&input, &legal);
        let probs = match hook(&input, id, &legal, &own) {
            Some(bias) => regarded(&own, &legal, &bias),
            None => own,
        };
        Self::pick(&probs, &legal, true, || 0.0)
    }
}

#[cfg(test)]
mod the_regard_of_the_green {
    use super::*;
    use gatherelay::envs::gatherelay::{GatherelayConfig, Preset};

    fn env() -> Gatherelay {
        Gatherelay::new(GatherelayConfig::preset(Preset::Small))
    }

    #[test]
    fn none_is_bit_identical_and_a_regard_decides() {
        let mut e1 = env();
        let mut e2 = env();
        let mut t1 = MappoStrongTeam::new(&e1, 7);
        let mut t2 = MappoStrongTeam::new(&e2, 7);
        let (s1, _) = t1.run_episode_reported(&mut e1, true);
        let mut none = |_: &[f32], _: usize, _: &[usize], _: &[f32]| -> Option<Vec<f32>> { None };
        let (s2, _) = t2.run_episode_asking_greedy(&mut e2, &mut none);
        assert_eq!(
            (s1.banked_near, s1.banked_far, s1.banked_far_relayed),
            (s2.banked_near, s2.banked_far, s2.banked_far_relayed),
            "a silent listener moved the episode"
        );
        // A regard that lifts the LAST legal action by twenty nats: chosen.
        let mut e3 = env();
        let mut t3 = MappoStrongTeam::new(&e3, 7);
        let mut seen: Vec<(usize, usize)> = Vec::new(); // (chosen? we read via hook order)
        let mut lift = |_: &[f32], _id: usize, legal: &[usize], own: &[f32]| -> Option<Vec<f32>> {
            let last = *legal.last().unwrap();
            let mut b = vec![0.0f32; own.len()];
            b[last] = 20.0;
            seen.push((last, own.len()));
            Some(b)
        };
        e3.reset(None);
        let a = t3.greedy_action_regarded(&e3, 0, &mut lift);
        let (last, _) = seen[0];
        assert_eq!(a, last, "the regard lifted {last} and the pupil chose {a}");
        // And `regarded` itself: zero-sum bias, renormalised over legal only.
        let p = regarded(&[0.5, 0.5, 0.0], &[0, 1], &[1.0, -1.0, 0.0]);
        assert!((p[0] + p[1] - 1.0).abs() < 1e-6 && p[0] > p[1] && p[2] == 0.0);
    }
}
