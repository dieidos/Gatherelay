//! What a team reports about each seat: counters and instruments, never a decision.

use super::*;

impl IqlTeam {
    /// Same slot, same shape, same default: only a boxed learner counts them,
    /// because only a boxed learner is wrapped by `Taught<C>`. *The pair travels
    /// together or the share is meaningless.*
    pub fn decisions(&self, id: usize) -> usize {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.decisions(),
            _ => 0,
        }
    }
    /// The EXACT figure, where [`Self::inherited_decisions`] is a lower bound —
    /// see `Learner::unearned_keys`.
    pub fn unearned_keys(&self, id: usize) -> usize {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.unearned_keys(),
            _ => 0,
        }
    }
    pub fn mark_revisits(&self, id: usize) -> (usize, usize, usize) {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.mark_revisits(),
            _ => (0, 0, 0),
        }
    }
    pub fn mark_flips(&self, id: usize) -> (usize, usize) {
        match self.learners.get(id) {
            Some(TeamLearner::External(l)) => l.mark_flips(),
            _ => (0, 0),
        }
    }

    pub fn for_village_with(
        config: &GatherelayConfig,
        seed: u64,
        village: &str,
        external: Option<&ExternalFactory>,
    ) -> Self {
        let kind = LearnerKind::External;
        let mut team = Self::with_external(
            config,
            &vec![kind; config.n_agents],
            seed,
            Some(village),
            external
                .expect("for_village_with needs an ExternalFactory")
                .clone(),
        );
        team.seal_on_exam = true;
        team.learn_on_exam = true;
        team
    }

    /// `factory` receives `(seat, seed)` and returns the learner. The seed is
    /// derived like that of the four other species, without which the lines
    /// would not be comparable.
    pub fn with_external(
        config: &GatherelayConfig,
        kinds: &[LearnerKind],
        seed: u64,
        shared_aimer: Option<&str>,
        factory: ExternalFactory,
    ) -> Self {
        let mut team = Self::new_mixed(
            config,
            &vec![LearnerKind::Baseline; config.n_agents],
            seed,
            shared_aimer,
        );
        team.kinds = kinds.to_vec();
        team.external = Some(factory);
        team.learners = (0..config.n_agents)
            .map(|id| team.spawn_learner(id))
            .collect();
        team
    }

    /// What each seat is. `kinds()[id]` is agent `id`'s species.
    ///
    /// Needed to attribute a mixed team's numbers: `AgentContribution` counts
    /// per AGENT, and an agent means nothing without the species behind it.
    pub fn kinds(&self) -> &[LearnerKind] {
        &self.kinds
    }

    /// Build one fresh learner (used at construction and at every changeover).
    pub(super) fn spawn_learner(&self, id: usize) -> TeamLearner {
        let n_actions = gatherelay::envs::gatherelay::N_ACTIONS;
        let agent_seed = self
            .seed
            .wrapping_add(id as u64)
            .wrapping_add(self.generation.wrapping_mul(0x5851_F42D))
            .wrapping_mul(0x9E37_79B9);
        match self.kinds[id] {
            LearnerKind::Baseline => TeamLearner::Baseline(QAgent::new(n_actions, agent_seed)),
            LearnerKind::Mc => TeamLearner::Mc(McAgent::new(n_actions, agent_seed)),
            LearnerKind::Sarsa => TeamLearner::Sarsa(SarsaAgent::new(n_actions, agent_seed)),
            LearnerKind::QLambda => TeamLearner::QLambda(QLambdaAgent::new(
                n_actions,
                agent_seed,
                crate::bench::config::q_lambda(),
            )),
            LearnerKind::SarsaLambda => TeamLearner::SarsaLambda(SarsaLambdaAgent::new(
                n_actions,
                agent_seed,
                crate::bench::config::sarsa_lambda(),
            )),
            LearnerKind::ActorCritic => {
                TeamLearner::ActorCritic(ActorCriticAgent::new(n_actions, agent_seed))
            }
            LearnerKind::Bc => TeamLearner::Bc(BcAgent::new(n_actions)),
            LearnerKind::External => {
                let factory = self.external.as_ref().unwrap_or_else(|| {
                    panic!(
                        "seat {id} asks for an external learner and none was supplied: \
                         build the team with `IqlTeam::with_external`"
                    )
                });
                TeamLearner::External(factory(id, agent_seed, self.shared_aimer.as_deref()))
            }
        }
    }

    pub fn replace_learner(&mut self, id: usize) {
        self.generation += 1;
        let mut novice = self.spawn_learner(id);
        // Here each family bequeaths in its own currency — a table for the
        // ones that keep a table, sealed episodes for the one that seals. And
        // the tabular legacy is in fact the STRONGER of the two: a perfect
        // copy against a re-derivation.
        match (&self.learners[id], &mut novice) {
            (TeamLearner::Baseline(elder), TeamLearner::Baseline(heir)) => {
                elder.bequeath_to(heir);
                eprintln!(
                    "  [bequest] agent {id}: {} states inherited (tabular)",
                    heir.table_size()
                );
            }
            (TeamLearner::Mc(elder), TeamLearner::Mc(heir)) => {
                elder.bequeath_to(heir);
                eprintln!(
                    "  [bequest] agent {id}: {} states inherited (tabular)",
                    heir.table_size()
                );
            }
            (TeamLearner::Sarsa(elder), TeamLearner::Sarsa(heir)) => {
                elder.bequeath_to(heir);
                eprintln!(
                    "  [bequest] agent {id}: {} states inherited (tabular)",
                    heir.table_size()
                );
            }
            (TeamLearner::SarsaLambda(elder), TeamLearner::SarsaLambda(heir)) => {
                elder.bequeath_to(heir);
                eprintln!(
                    "  [bequest] agent {id}: {} states inherited (tabular)",
                    heir.table_size()
                );
            }
            (TeamLearner::ActorCritic(elder), TeamLearner::ActorCritic(heir)) => {
                elder.bequeath_to(heir);
            }
            (TeamLearner::QLambda(elder), TeamLearner::QLambda(heir)) => {
                elder.bequeath_to(heir);
                eprintln!(
                    "  [bequest] agent {id}: {} states inherited (tabular)",
                    heir.table_size()
                );
            }
            (TeamLearner::Bc(elder), TeamLearner::Bc(heir)) => {
                elder.bequeath_to(heir);
                eprintln!(
                    "  [bequest] agent {id}: {} states inherited (bc)",
                    heir.table_size()
                );
            }
            _ => {}
        }
        // The novice starts at the team's current exploration rate.
        match &mut novice {
            TeamLearner::Baseline(a) => a.set_epsilon(self.epsilon),
            TeamLearner::Mc(a) => a.set_epsilon(self.epsilon),
            TeamLearner::Sarsa(a) => a.set_epsilon(self.epsilon),
            TeamLearner::SarsaLambda(a) => a.set_epsilon(self.epsilon),
            TeamLearner::QLambda(a) => a.set_epsilon(self.epsilon),
            TeamLearner::ActorCritic(a) => a.set_epsilon(self.epsilon),
            TeamLearner::Bc(a) => a.set_epsilon(self.epsilon),
            TeamLearner::External(a) => a.set_epsilon(self.epsilon),
        }
        self.learners[id] = novice;
    }

    pub fn ontology_drift(&self, id: usize) -> f32 {
        match &self.learners[id] {
            TeamLearner::External(a) => a.ontology_drift(),
            _ => 0.0,
        }
    }

    pub fn capacity_converged_signatures(&self, id: usize) -> Vec<Vec<f32>> {
        match &self.learners[id] {
            TeamLearner::External(a) => a.capacity_converged_signatures(),
            _ => Vec::new(),
        }
    }

    pub fn capacity_spans(&self, id: usize) -> Vec<f32> {
        match &self.learners[id] {
            TeamLearner::External(a) => a.capacity_spans(),
            _ => Vec::new(),
        }
    }

    pub fn capacity_overlap(&self, id: usize) -> CoveredOverlap {
        match &self.learners[id] {
            TeamLearner::External(a) => a.capacity_overlap(),
            _ => (Vec::new(), 0, 0),
        }
    }

    pub fn capacity_agreement(&self, id: usize) -> CoveredAgreement {
        match &self.learners[id] {
            TeamLearner::External(a) => a.capacity_agreement(),
            _ => (Vec::new(), 0, 0),
        }
    }

    pub fn table_size(&self, id: usize) -> usize {
        match &self.learners[id] {
            TeamLearner::Baseline(a) => a.q_table_size(),
            TeamLearner::Mc(a) => a.q_table_size(),
            TeamLearner::Sarsa(a) => a.q_table_size(),
            TeamLearner::SarsaLambda(a) => a.q_table_size(),
            TeamLearner::QLambda(a) => a.q_table_size(),
            TeamLearner::ActorCritic(a) => a.q_table_size(),
            TeamLearner::Bc(a) => a.table_size(),
            TeamLearner::External(a) => a.table_size(),
        }
    }

    pub fn greedy_key_stats(&self, id: usize) -> (u64, u64) {
        match &self.learners[id] {
            TeamLearner::External(a) => a.greedy_key_stats(),
            _ => (0, 0),
        }
    }

    pub fn porrected_rate(&self, id: usize) -> (u64, u64) {
        match &self.learners[id] {
            TeamLearner::External(a) => a.porrected_rate(),
            _ => (0, 0),
        }
    }
    pub fn capacity_count(&self, id: usize) -> usize {
        match &self.learners[id] {
            TeamLearner::External(a) => a.capacity_count(),
            _ => 0,
        }
    }
    pub fn victorious_count(&self, id: usize) -> usize {
        match &self.learners[id] {
            TeamLearner::External(a) => a.victorious_count(),
            _ => 0,
        }
    }

    pub fn report_json(&self, id: usize) -> Option<String> {
        match &self.learners[id] {
            TeamLearner::External(a) => a.report_json(),
            _ => None,
        }
    }
    pub fn last_episode_mean_tension(&self, id: usize) -> f32 {
        match &self.learners[id] {
            TeamLearner::External(a) => a.last_episode_mean_tension(),
            _ => 0.0,
        }
    }

    /// Set exploration rate on all learners.
    pub fn set_epsilon(&mut self, eps: f32) {
        self.epsilon = eps;
        for l in &mut self.learners {
            match l {
                TeamLearner::Baseline(a) => a.set_epsilon(eps),
                TeamLearner::Mc(a) => a.set_epsilon(eps),
                TeamLearner::Sarsa(a) => a.set_epsilon(eps),
                TeamLearner::SarsaLambda(a) => a.set_epsilon(eps),
                TeamLearner::QLambda(a) => a.set_epsilon(eps),
                TeamLearner::ActorCritic(a) => a.set_epsilon(eps),
                TeamLearner::Bc(a) => a.set_epsilon(eps),
                TeamLearner::External(a) => a.set_epsilon(eps),
            }
        }
    }

    /// Enable relative keys (A1 fix): tabular learners zero `position` to
    /// generalize across randomized layouts. Only for Generalization cells.
    pub fn with_relative_keys(mut self) -> Self {
        self.relative_keys = true;
        self
    }

    /// `choose()` consumes one `next_u32()` per call (line 930), even in
    /// greedy mode. A probe episode of ~300 steps × 2 agents = ~600 draws
    /// that shift the team's RNG stream. Without restoration, every
    /// subsequent training episode sees a different exploration sequence.
    pub fn rng_checkpoint(&self) -> u64 {
        self.rng_state.state()
    }
}
