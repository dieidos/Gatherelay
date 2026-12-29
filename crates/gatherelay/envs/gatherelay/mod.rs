//! Gatherelay — deterministic multi-agent relay environment.
//!
//! A discrete forest grid with a camp, a near tree (low yield, solo-viable)
//! and a far tree (high yield, solo-impossible). Carrying a basket loses
//! fruit quadratically with the distance carried (`V(d) = V0 * e^(-λ d²)`,
//! integers in state, float only inside `step`), so hauling the far bounty
//! home requires a relay race: `Drop` + `PickUp` resets the carrier fatigue.
//!
//! Strictly discretized: the state is integer-only and derives `Hash + Eq`
//! so it can key a tabular Q-table; the float decay curve never enters the
//! state, only integer fruit counts derived from it at payment time.

pub mod chain;
pub mod descriptor;
pub mod observation;
pub mod record;
pub mod reward;

use std::collections::HashMap;

use crate::multi_agent::{AgentId, MultiAgentEnv, StepBundle};
use crate::rng::Rng;
use crate::spaces::Space;
pub use observation::{EncodeCtx, LocalObservation};
pub use reward::CoopMode;

/// Discrete actions available to every gatherer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Move one cell up (row - 1).
    Up = 0,
    /// Move one cell down (row + 1).
    Down = 1,
    /// Move one cell left (col - 1).
    Left = 2,
    /// Move one cell right (col + 1).
    Right = 3,
    /// Harvest the tree on the current cell.
    Harvest = 4,
    /// Drop the carried basket (on the camp cell: deposit and score).
    Drop = 5,
    /// Pick up a ground basket on the current cell (resets fatigue: relay).
    PickUp = 6,
    /// Leave a marker on the current cell (Shared-Memory mode only).
    Mark = 7,
}

/// Number of discrete actions.
pub const N_ACTIONS: usize = 8;

impl Action {
    /// Decode a raw action index (out-of-range values become a no-op `Mark`).
    pub fn from_index(i: usize) -> Self {
        match i {
            0 => Self::Up,
            1 => Self::Down,
            2 => Self::Left,
            3 => Self::Right,
            4 => Self::Harvest,
            5 => Self::Drop,
            6 => Self::PickUp,
            _ => Self::Mark,
        }
    }
}

/// A basket being carried: only integers live here. The current fruit count
/// is derived as `round(base * e^(-λ d²))` at payment/inspection time.
#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct CarriedBasket {
    /// Fruit count when this carrier picked the basket up.
    pub base: u8,
    /// Distance carried since pickup — capped at `config.max_fatigue()`.
    pub d: u8,
    /// Whether the fruit originally came from the far tree (metrics).
    pub from_far: bool,
    /// Whether this basket has been relayed at least once (cooperation proof).
    pub relayed: bool,
}

/// A basket resting on the ground, waiting for a relay pickup.
///
/// Fatigue belongs to the *carrier*, not the basket: a fresh agent picking it
/// up starts at `d = 0` from the decayed `fruits`, while the **dropper**
/// picking its own basket back up resumes exactly where it left off
/// (`dropper_base`/`dropper_d`) — so solo drop/pickup cycles give no
/// advantage and the two-agent relay stays the only way to flatten the curve.
#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct GroundBasket {
    /// Remaining fruit (fatigue already applied at drop time) — what a
    /// *different* agent starts from.
    pub fruits: u8,
    /// Whether the fruit originally came from the far tree (metrics).
    pub from_far: bool,
    /// Which agent dropped it (relay detection + self-pickup resume).
    pub dropper: u8,
    /// The dropper's carried `base` at drop time (self-pickup resume).
    pub dropper_base: u8,
    /// The dropper's fatigue `d` at drop time (self-pickup resume).
    pub dropper_d: u8,
    /// Whether this basket has been relayed at least once (cooperation proof).
    pub relayed: bool,
}

/// Full environment state — integer-only, hashable (tabular-compatible).
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct GatherelayState {
    /// Cell index per agent.
    pub positions: Vec<u16>,
    /// Carried basket per agent (at most one each).
    pub carried: Vec<Option<CarriedBasket>>,
    /// Ground basket per cell.
    pub ground_baskets: Vec<Option<GroundBasket>>,
    /// Whether each tree still has fruit: `[near, far]`.
    pub tree_fruits: [bool; 2],
    /// Near-tree cell for this episode (varies under `randomize_layout`).
    pub near_tree: u16,
    /// Far-tree cell for this episode (varies under `randomize_layout`).
    pub far_tree: u16,
    /// Marker ("cry") per cell — Shared-Memory mode.
    pub markers: Vec<bool>,
    /// Tick counter.
    pub step: u16,
    /// Number of fruits banked at camp this episode (rebanking counter).
    pub banked_cycles: u8,
    /// Current far-tree yield (diminishes with each regrowth).
    pub far_yield: u8,
    /// How many hand-overs this episode's relay demands. Regime I always
    /// draws the baseline; regime II may draw one more (see
    /// [`Gatherelay::effective_lambda`]). An INTEGER, so the state stays
    /// hashable — the decay rate it implies is derived, never stored.
    pub handovers: u8,
}

/// Episode statistics (verification metrics + chain diagnostics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Ground-basket pickups by a different agent than the dropper.
    pub relays: u32,
    /// Fruit banked at camp originating from the near tree.
    pub banked_near: u32,
    /// Fruit banked at camp originating from the far tree.
    pub banked_far: u32,
    /// Far fruit banked from a basket that was relayed at least once — the
    /// DIRECT cooperation metric (`relays` counts any cross-pickup, even
    /// accidental; this counts relays that actually reached the camp).
    pub banked_far_relayed: u32,
    /// Successful tree harvests (or gleans) — chain diagnostic.
    pub harvests: u32,
    /// Baskets dropped on the ground (relay attempts) — chain diagnostic.
    pub drops: u32,
    /// Ground-basket pickups (any agent, incl. self) — chain diagnostic.
    pub pickups: u32,
}

/// What ONE agent did — the episode counters, decomposed by author.
///
/// [`Stats`] aggregates **by nature**; this decomposes **by author**. The world
/// already knows who does what — `id` is in scope at every counting site — it
/// simply did not write it down. Nothing is carried, nothing is recomputed: an
/// index that was being discarded is kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AgentContribution {
    /// Trees this agent harvested (or gleaned) — WHO SOURCED the fruit.
    pub harvests: u32,
    /// Baskets this agent laid on the ground — relay attempts offered.
    pub drops: u32,
    /// Ground baskets this agent picked up (any dropper, including itself).
    pub pickups: u32,
    /// Pickups from a DIFFERENT agent's basket — WHO CARRIED the chain on.
    pub relays: u32,
    /// Near-tree fruit this agent banked at camp.
    pub banked_near: u32,
    /// Far-tree fruit this agent banked at camp — WHO BROUGHT IT HOME.
    pub banked_far: u32,
    /// Far fruit banked by this agent from a basket that had been relayed.
    pub banked_far_relayed: u32,
    /// This is [`Self::relays`]'s counterpart, and it was missing. `relays` counts
    /// pick-ups from the point of view of WHOEVER PICKS UP; nobody counted what
    /// happens to whoever DROPPED.
    ///
    /// # Why this quantity, and why it is not just one more
    ///
    /// Dropping a full basket is the only gesture that **looks like losing and whose
    /// reward goes to somebody else** — no maximiser finds it alone. Every quantity
    /// on the bench measures what an agent has GAINED; this one measures what was
    /// GIVEN BACK to it. *A drop that pays is an investment; a drop that is picked up
    /// is trust.*
    pub trusted: u32,
}

/// Geometric curriculum presets. Only [`Preset::Full`] keeps the strict
/// dilemma (far tree solo = 0); smaller maps are learning stages where the
/// solo far run stays partially viable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Tutorial,
    /// Far tree at x=6 (7-wide map): solo far ≈ 21 — easy discovery stage.
    Small,
    /// Far tree at x=9 (10-wide map): solo far ≈ 3 — relay strongly favored.
    Medium,
    /// Far tree at x=12 (13-wide map): solo far = 0 — relay indispensable.
    Full,
    /// # Why a rung and not a mechanism
    ///
    /// Ten calibrations of regime II were refuted, and together they say one
    /// thing: **enriching a world hands a credit-based learner more ground to
    /// credit, and a replaying learner nothing new to elect.** Every axis tried
    /// — position, price, calendar, economy, team size — favoured Monte-Carlo
    /// at least as much.
    ///
    /// So stop enriching, and look at where Monte-Carlo is ALREADY blocked. The
    /// canonical matrix answers in one line: it takes C1 and C3 five times out
    /// of five, and C2 and C4 **once**. Those two share neither perception nor
    /// layout — C2 is a fixed layout, C4 a resampled one. They share the
    /// PRESET: `far_x = 12` against 6.
    ///
    /// | far_x | first relayed basket | achievable / episode |
    /// |---|---|---|
    /// | 12 | 24 | 50 |
    /// | **16** | **11** | **27** |
    /// | 20 | 5 | 18 |
    ///
    /// Solo stays 0 at every rung, so the relay stays mandatory. 16 lengthens
    /// the chain by a third and keeps 54 % of the reference — a real
    /// fortification with margin left, rather than the largest number that
    /// still runs.
    Long,
}

impl Preset {
    /// Parse a CLI value (`tutorial` | `small` | `medium` | `full`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "tutorial" => Some(Self::Tutorial),
            "small" => Some(Self::Small),
            "medium" => Some(Self::Medium),
            "full" => Some(Self::Full),
            _ => None,
        }
    }
}

/// Whether gatherers always know the camp direction ("homing instinct") or
/// only when the camp lies inside their vision radius (strict POMDP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CampKnowledge {
    /// `camp_dir` always populated (iteration-2 behaviour).
    Always,
    /// `camp_dir = (0,0)` while the camp is out of the vision radius.
    InVisionOnly,
}

/// How simultaneous actions are ordered within a tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictOrder {
    /// Fixed AgentId order (agent 0 wins every conflict) — fully deterministic.
    AgentId,
    /// Order shuffled each tick by the env RNG — deterministic per seed.
    ///
    /// At **two** agents the shuffle is a single swap decided by
    /// `xorshift(rng) % 2`, i.e. bit 0 of the output. The generator gives
    /// `bit0(out) = bit0(x) ^ bit7(x)`, and `reset` forces `rng_state = s | 1`,
    /// so `bit0 = 1` always. **The winner of an early-tick conflict is therefore
    /// a deterministic function of BIT 7 OF THE SEED.**
    ///
    /// ```text
    /// small seeds 1..12              winner: 000000000000
    /// CANONICAL [11, 42, 97, 123, 777]        00000
    /// bit 7 set [128, 129, 200, 384, …]       11111111
    /// ```
    RandomSeeded,
}

/// Named scenario presets combining the observability/fairness/layout axes.
/// Orthogonal to the geometric [`Preset`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenario {
    /// `Always` + `AgentId` + fixed layout — reproduces iteration-2 results.
    Classic,
    /// `InVisionOnly` + `RandomSeeded` + fixed layout — strict POMDP (default).
    Strict,
    /// `InVisionOnly` + `RandomSeeded` + randomized layout — the full
    /// state-of-the-art generalization test.
    Generalization,
    /// Generalization **plus a variable distance** — regime II, composition.
    ///
    /// Everything of `Generalization`, and the far tree is drawn from a band
    /// one relay-span wide instead of one exact ring. The chain therefore
    /// changes LENGTH between episodes, so a demonstrated gesture can no
    /// longer be replayed as-is: it must be recomposed.
    ///
    /// This is a change of REGIME, not of difficulty — *"qui se ressemble
    /// s'assemble"* gives way to *"les contraires s'attirent"*.
    Composition,
}

impl Scenario {
    /// Parse a CLI value (`classic` | `strict` | `generalization` | `composition`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "classic" => Some(Self::Classic),
            "strict" => Some(Self::Strict),
            "generalization" => Some(Self::Generalization),
            "composition" => Some(Self::Composition),
            _ => None,
        }
    }
}

/// Environment configuration. Defaults satisfy the calibration targets:
/// near tree solo ≈ +5, far tree solo = 0, far tree relayed > 50.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GatherelayConfig {
    /// Grid width (columns).
    pub width: usize,
    /// Grid height (rows).
    pub height: usize,
    /// Number of gatherers.
    pub n_agents: usize,
    /// Camp cell (col, row): spawn point and deposit target.
    pub camp: (usize, usize),
    /// Near tree cell and its yield.
    pub near_tree: (usize, usize),
    /// Fruit on the near tree.
    pub near_value: u8,
    /// Far tree cell and its yield.
    pub far_tree: (usize, usize),
    /// Fruit on the far tree.
    pub far_value: u8,
    /// Decay rate λ of `V(d) = V0 * e^(-λ d²)`.
    pub lambda: f64,
    /// Chebyshev vision radius of the Dec-POMDP local view.
    pub radius_vision: usize,
    /// Reward mode: team-shared or individual (+ markers).
    pub coop_mode: CoopMode,
    /// `available_actions(id)` used `id` only to read `positions[id]` and
    /// `carried[id]`: **no rule distinguished the roles.** The relay was cooperative
    /// through FATIGUE alone — a quantitative constraint, and one every agent could
    /// carry end to end by itself.
    ///
    /// Under this flag: **seat 0 does not DEPOSIT at camp, seat 1 does not HARVEST at
    /// the far tree.** The far fruit therefore has one single path — the carrier
    /// harvests, drops, the banker picks up and deposits — and the relay becomes
    /// STRUCTURAL instead of merely advantageous.
    pub asymmetric_capability: bool,
    /// The counterpart of the previous flag, and the one that creates a **LACK** in
    /// the exact sense the tutor computes it: each seat is blind to a part of the
    /// world the other one sees.
    ///
    /// * seat 0 (**the carrier**) does not see the CAMP;
    /// * seat 1 (**the banker**) does not see the FAR TREE.
    pub asymmetric_perception: bool,
    /// Episode length cap (truncation).
    pub max_steps: u16,
    /// Camp-direction observability (scenario axis).
    pub camp_knowledge: CampKnowledge,
    /// Within-tick agent ordering (scenario axis).
    pub conflict_order: ConflictOrder,
    /// If `true`, tree positions are re-sampled at each reset at the SAME
    /// Manhattan distances from the camp as the configured positions
    /// (calibration-preserving domain randomization).
    pub randomize_layout: bool,
    /// Whether a re-sampled far tree keeps its exact distance from the camp.
    ///
    /// `true` (regime I, "qui se ressemble s'assemble") — the layout moves but
    /// the distance does not, so the relay chain always has the same number of
    /// hand-overs and a demonstrated gesture can be replayed as-is.
    ///
    /// `false` (regime II, "les contraires s'attirent") — the far tree is drawn
    /// from a band one [`Self::relay_span`] wide, so the chain changes length
    /// and the gesture must be RECOMPOSED rather than repeated. Only meaningful
    /// together with `randomize_layout`.
    pub preserve_distance: bool,
    /// Observation granularity of the carried basket (`fruits / fruit_bucket`).
    pub fruit_bucket: u8,
    pub season_cycle: Vec<[bool; 2]>,
    /// Maximum number of fruits banked at camp before the episode terminates.
    /// 0 = disabled (legacy behaviour: terminate when all trees empty).
    pub max_cycles: u8,
}

impl GatherelayConfig {
    /// Hard cap on carried-distance fatigue — always the far-tree distance.
    pub fn max_fatigue(&self) -> u8 {
        self.far_tree.0 as u8
    }

    /// How far one carrier goes before handing over — the length of a relay leg.
    ///
    /// Derived from the world's own economy rather than chosen: a carrier is
    /// worth handing over once the quadratic decay has eaten a meaningful part
    /// of the basket, which happens around `1/√λ` steps (`e^(−λd²)` reaching
    /// `1/e`). It is the natural unit in which a relay chain is counted, and
    /// [`Self::preserve_distance`] uses one span as the band of variation for
    /// regime II — vary by less and a demonstrated gesture still replays; vary
    /// by more and it stops being the same world.
    pub fn relay_span(&self) -> u8 {
        let span = (1.0 / self.lambda.max(1e-6).sqrt()).round();
        (span as u8).clamp(1, self.max_fatigue().max(1))
    }

    /// How many hand-overs the far haul demands at the configured λ: the
    /// horizontal run from camp to far tree, in spans. The unit in which
    /// regime II varies the chain.
    pub fn baseline_handovers(&self) -> u8 {
        let run = self.far_tree.0.abs_diff(self.camp.0).max(1);
        let span = self.relay_span() as usize;
        (run.div_ceil(span) as u8).max(1)
    }
}

impl Default for GatherelayConfig {
    fn default() -> Self {
        // Safe/risky dilemma: near=10 (refuge at d=2, solo ≈ 4.5), far=255 (relay mandatory).
        //   near solo (d=2):  10 * e^(-0.2 * 4) ≈ 4.5  (viable refuge)
        //   far solo (d=far_x): 255 * e^(-0.2 * far_x²) = 0  (relay mandatory)
        //   far relay (d=3 legs): 255 * e^(-0.2 * 9) = 39 (Small) / 7 (Full)
        //   Small (far_x=6): near=4.5, far relay=39, ratio=8.7x
        //   Full  (far_x=12): near=4.5, far relay=7, ratio=1.6x
        Self {
            width: 13,
            height: 4,
            n_agents: 2,
            camp: (0, 1),
            near_tree: (2, 1),
            near_value: 10,
            far_tree: (12, 1),
            far_value: 255,
            lambda: 0.2,
            radius_vision: 3,
            coop_mode: CoopMode::TeamReward,
            asymmetric_capability: false,
            asymmetric_perception: false,
            max_steps: 1000,
            // Default scenario: `strict` (pure POMDP + fair conflict order).
            camp_knowledge: CampKnowledge::InVisionOnly,
            conflict_order: ConflictOrder::RandomSeeded,
            randomize_layout: false,
            preserve_distance: true,
            fruit_bucket: observation::FRUIT_BUCKET,
            season_cycle: Vec::new(),
            max_cycles: 0,
        }
    }
}

impl GatherelayConfig {
    /// Cell index of an `(col, row)` coordinate.
    pub fn cell(&self, col: usize, row: usize) -> u16 {
        (row * self.width + col) as u16
    }

    /// Build a curriculum preset. Only the far-tree distance / map width
    /// change; all other parameters stay identical (near=10 refuge at d=2,
    /// far=255, λ=0.2). The near tree is placed at d=2 from camp — a viable
    /// solo refuge (≈4.5 per fruit). The far tree at d=far_x requires relay.
    pub fn preset(preset: Preset) -> Self {
        let far_x = match preset {
            Preset::Tutorial => 2,
            Preset::Small => 6,
            Preset::Medium => 9,
            Preset::Full => 12,
            Preset::Long => 16,
        };
        Self {
            width: far_x + 1,
            // near_tree at (2, 1): Manhattan = 2 from camp (0,1) — refuge solo.
            // far_tree  at (far_x, 1): Manhattan = far_x from camp — relay only.
            near_tree: (2, 1),
            far_tree: (far_x, 1),
            // near_value=2: survives distance-2 decay (decayed(2,2,0.2)=1)
            // while staying marginal vs far=255. With near_value=10 and
            // max_cycles=10, agents never reached far tree.
            near_value: 2,
            max_steps: 300,
            max_cycles: 10,
            ..Self::default()
        }
    }

    pub fn canon() -> Self {
        Self {
            width: 13,
            height: 4,
            n_agents: 2,
            camp: (0, 1),
            near_tree: (4, 1),
            near_value: 10,
            far_tree: (12, 1),
            far_value: 100,
            lambda: std::f64::consts::LN_2 / 16.0,
            radius_vision: 3,
            coop_mode: CoopMode::TeamReward,
            asymmetric_capability: false,
            asymmetric_perception: false,
            max_steps: 400,
            camp_knowledge: CampKnowledge::InVisionOnly,
            conflict_order: ConflictOrder::RandomSeeded,
            randomize_layout: false,
            preserve_distance: true,
            fruit_bucket: observation::FRUIT_BUCKET,
            season_cycle: Vec::new(),
            max_cycles: 0,
        }
    }

    pub fn canon_preset(preset: Preset) -> Self {
        let (near_x, far_x) = match preset {
            Preset::Tutorial => (1usize, 2usize),
            Preset::Small => (4, 6),
            Preset::Medium => (4, 9),
            Preset::Full => (4, 12),
            Preset::Long => (4, 16),
        };
        Self {
            width: far_x + 1,
            near_tree: (near_x, 1),
            far_tree: (far_x, 1),
            max_steps: (far_x as u16) * 30 + 40,
            ..Self::canon()
        }
    }

    /// Apply a named [`Scenario`] (composable with [`Self::preset`]).
    pub fn with_scenario(mut self, scenario: Scenario) -> Self {
        match scenario {
            Scenario::Classic => {
                self.camp_knowledge = CampKnowledge::Always;
                self.conflict_order = ConflictOrder::AgentId;
                self.randomize_layout = false;
            }
            Scenario::Strict => {
                self.camp_knowledge = CampKnowledge::InVisionOnly;
                self.conflict_order = ConflictOrder::RandomSeeded;
                self.randomize_layout = false;
            }
            Scenario::Generalization => {
                self.camp_knowledge = CampKnowledge::InVisionOnly;
                self.conflict_order = ConflictOrder::RandomSeeded;
                self.randomize_layout = true;
                // Vision stays at 3: an agent must perceive a teammate before
                // it can coordinate with it. The POMDP difficulty comes from
                // InVisionOnly camp knowledge plus a layout resampled each
                // reset — not from blinding the agent.
                self.radius_vision = 3;
            }
            Scenario::Composition => {
                // WITHDRAWN NOTE — everything of Generalization, plus THE PASSAGE:
                // the far tree does not fruit on every cycle, so the world
                // moves under a plan already in flight. A gesture demonstrated
                // for "haul the far tree" stops applying mid-episode, and only
                // RECOMPOSITION survives.
                //
                // `preserve_distance = false` drew one extra hand-over per
                // episode and fed nothing but `effective_lambda`. Traced end to
                // end, that changed NEITHER the geometry, NOR the chain length,
                // NOR the optimal action sequence: only the value delivered.
                // The demonstrated gesture replayed perfectly; it simply paid
                // less. So there was nothing to recompose, and the cell
                // measured a TAX where it had to measure a COMPOSITION.
                //
                // Both other roads are closed, and that is what makes the
                // remaining one necessary rather than chosen: POSITION by the
                // three calibrations recorded in `sample_layout`, PRICE by the
                // refutation above. C5 is now `Preset::Long` and nothing else —
                // a NUMBER (`far_x = 16`), not a mechanism.
                self.camp_knowledge = CampKnowledge::InVisionOnly;
                self.conflict_order = ConflictOrder::RandomSeeded;
                self.randomize_layout = true;
                self.radius_vision = 3;
            }
        }
        self
    }

    pub fn with_seasons(mut self, cycle: Vec<[bool; 2]>) -> Self {
        self.season_cycle = cycle;
        self
    }

    pub fn default_seasons() -> Vec<[bool; 2]> {
        (0..8).map(|d| [true, d == 3 || d == 7]).collect()
    }
}

/// The Gatherelay environment.
pub struct Gatherelay {
    /// Static configuration.
    pub config: GatherelayConfig,
    state: GatherelayState,
    stats: Stats,
    /// Per-agent decomposition of `stats`, one entry per agent.
    ///
    /// A `Vec` rather than a field inside [`Stats`]: `Stats` is `Copy` and
    /// would need a fixed-size array, which would cap the world's agent count
    /// at the type most central to it. Mixed teams aim well beyond four.
    contributions: Vec<AgentContribution>,
    terminated: bool,
    truncated: bool,
    /// Env RNG (layout sampling + conflict-order shuffling). Re-seeded by
    /// `reset(Some(seed))`, advances across `reset(None)` calls so layout
    /// sequences stay deterministic from the initial seed.
    rng_state: u64,
    day: u32,
}

impl Gatherelay {
    /// Build the environment from a configuration.
    pub fn new(config: GatherelayConfig) -> Self {
        assert!(
            config.width * config.height <= u16::MAX as usize,
            "grid too large"
        );
        assert!(config.n_agents <= u8::MAX as usize, "too many agents");
        let mut rng_state = 0x51D1_350C_7871_40E8u64;
        let state = Self::initial_state(&config, &mut rng_state, 0);
        let contributions = vec![AgentContribution::default(); config.n_agents];
        Self {
            config,
            state,
            stats: Stats::default(),
            contributions,
            terminated: false,
            truncated: false,
            rng_state,
            day: 0,
        }
    }

    /// Who did what, this episode — one entry per agent, in agent order.
    ///
    /// The decomposition of [`Self::stats`] by author. See
    /// [`AgentContribution`]: the roles are **complementary, never additive**.
    pub fn contributions(&self) -> &[AgentContribution] {
        &self.contributions
    }

    /// Current season day (diagnostic/recording only — NOT part of any
    /// observation).
    pub fn day(&self) -> u32 {
        self.day
    }

    /// The probe (`WhenStuck`) calls `run_episode` which calls `reset(None)`,
    /// advancing both `rng_state` and `day`. Without restoration, every
    /// subsequent episode (training + exam) sees a SHIFTED RNG stream —
    /// different conflict orders, different layouts under Generalization —
    /// and the taught arm measures a DIFFERENT world than the native arm.
    ///
    /// Measured on C2/SARSA: native = far 2250, taught (probe shifts RNG) =
    /// far 2150. The −100 was the probe's shadow on the exam, not the probe
    /// itself.
    pub fn rng_checkpoint(&self) -> (u64, u32) {
        (self.rng_state, self.day)
    }

    /// Restore an RNG checkpoint taken before the probe — see
    /// [`Self::rng_checkpoint`].
    pub fn restore_rng(&mut self, checkpoint: (u64, u32)) {
        self.rng_state = checkpoint.0;
        self.day = checkpoint.1;
    }

    fn initial_state(config: &GatherelayConfig, rng: &mut u64, day: u32) -> GatherelayState {
        let n_cells = config.width * config.height;
        let camp = config.cell(config.camp.0, config.camp.1);

        let (near_tree, far_tree) = if config.randomize_layout {
            Self::sample_layout(config, rng)
        } else {
            (
                config.cell(config.near_tree.0, config.near_tree.1),
                config.cell(config.far_tree.0, config.far_tree.1),
            )
        };

        let tree_fruits = if config.season_cycle.is_empty() {
            [true, true]
        } else {
            config.season_cycle[day as usize % config.season_cycle.len()]
        };

        GatherelayState {
            positions: vec![camp; config.n_agents],
            carried: vec![None; config.n_agents],
            ground_baskets: vec![None; n_cells],
            tree_fruits,
            near_tree,
            far_tree,
            markers: vec![false; n_cells],
            step: 0,
            banked_cycles: 0,
            far_yield: config.far_value,
            // Monte-Carlo is the instrument — it holds C4 at 1/5, so a C5 it
            // takes 5/5 is a C5 that got EASIER. Attempts 1–3 moved the world
            // geometrically and all three opened easier positions (see
            // `sample_layout`). Attempt 4 moves nothing at all: the layout is
            // asserted identical to C4 draw for draw, and only the relay's
            // reach varies. MC took it 5/5 anyway, with far scores TWELVE
            // TIMES C4's.
            //
            // Three probes, and they exonerate every suspect in turn:
            //
            //   C4, λ = 0.200 constant              far =   0 ·  86 ·   0
            //   C5, λ = 0.200 constant, RNG shifted far =   0 ·   0 ·   0
            //   C4, λ = 0.272 constant (harsher)    far =   0 ·   0 ·   0
            //   C5, λ ∈ {0.200, 0.272} per episode  far = 205 · 191 · 396
            //
            // Neither λ is winnable on its own. THEIR MIXTURE IS. The harsh
            // episodes kill the solo far haul outright, so the only behaviour
            // that survives them is the relay; the soft episodes then let that
            // behaviour bank. C5 was not measuring composition — it was
            // running a CURRICULUM, and a curriculum is easier than either of
            // its levels.
            //
            // REGIME II — composition, and this is the whole of it: the world
            // does not move (see `sample_layout`, where three geometric
            // calibrations were refuted), the RELAY'S REACH does. One extra
            // hand-over is one more composition to make, drawn per episode.
            // Monotone by construction: never fewer than the baseline, so C5
            // cannot be easier than C4 on any draw — and since no cell moves,
            // no easier position can open, which is exactly how the three
            // geometric attempts failed.
            handovers: config.baseline_handovers()
                + if config.preserve_distance {
                    0
                } else {
                    // A HIGH bit, not `% 2`: this xorshift ends on a left
                    // shift, so its bit 0 is just the input's bit 0 xor one
                    // intermediate bit — and `reset` seeds with `s | 1`, which
                    // pins that input bit. Drawn on bit 0 the extra hand-over
                    // came out constant across forty seeds.
                    ((xorshift(rng) >> 16) & 1) as u8
                },
        }
    }

    /// Sample tree cells at the SAME Manhattan distances from the camp as
    /// the configured positions (calibration-preserving randomization).
    fn sample_layout(config: &GatherelayConfig, rng: &mut u64) -> (u16, u16) {
        let camp = (config.camp.0 as i32, config.camp.1 as i32);
        let manhattan = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs() + (a.1 - b.1).abs();
        let d_near = manhattan(camp, (config.near_tree.0 as i32, config.near_tree.1 as i32));
        let d_far = manhattan(camp, (config.far_tree.0 as i32, config.far_tree.1 as i32));

        let candidates = |d: i32, exclude: Option<u16>| -> Vec<u16> {
            let mut cells = Vec::new();
            for y in 0..config.height as i32 {
                for x in 0..config.width as i32 {
                    let cell = config.cell(x as usize, y as usize);
                    if manhattan(camp, (x, y)) == d && (x, y) != camp && Some(cell) != exclude {
                        cells.push(cell);
                    }
                }
            }
            cells
        };

        let near_set = candidates(d_near, None);
        let near = near_set[(xorshift(rng) as usize) % near_set.len().max(1)];

        // ═══ THE RECORD: SIX REFUTATIONS, ONE LIST ═══
        //
        // It is kept in one place so that a seventh is not spent on a road
        // already walked — and the first three nearly bought a fourth on
        //, from someone who had just read this file.
        //
        // Monte-Carlo is the instrument for the first four: it holds C4 at 1/5,
        // so a C5 it takes 5/5 is a C5 that got EASIER, whatever the intention.
        // For the last two the instrument is cheaper still — the world alone.
        //
        //   8. THE CROSSING, FULLY EQUIPPED — the refuge regrowing against the
        //      far tree halving (a linear law against a geometric one), the
        //      observation carrying an ABSOLUTE logarithmic fruit level so both
        //      scales are readable, and a tutor arbitrating on worth-per-step
        //      so the choice is DEMONSTRATED. Every precondition the seventh
        //      refutation named, met. Seed 11:
        //        a demonstration-led learner: near= 30 far= 41  rate 1.6 %
        //        Monte-Carlo               : near=244 far=116  rate 4.6 %
        //      The broad harvester wins by a wider margin than before.
        //
        // ═══ WHAT THE TEN TEACH TOGETHER ═══
        //
        // Every one of them varies a DIFFICULTY. But composition is not a
        // difficulty, it is a STRUCTURE — and this world has only one gesture
        // worth making. Read the economy: `near_value = 2` at Manhattan 2 is
        // ONE fruit, once, never regrowing; the far tree is everything else.
        // The near is a TOKEN, there so the dual criterion's `near > 0` means
        // something — not a choice.

        // The ring itself is C4's, unchanged — a ring with no free cell falls
        // back inward so the episode is always playable.
        let mut far_set = candidates(d_far, Some(near));
        let mut d_try = d_far;
        while far_set.is_empty() && d_try > d_near + 1 {
            d_try -= 1;
            far_set = candidates(d_try, Some(near));
        }
        if far_set.is_empty() {
            far_set = candidates(d_far, Some(near));
        }
        let far = far_set[(xorshift(rng) as usize) % far_set.len().max(1)];
        (near, far)
    }

    /// Read-only access to the full state (CTDE / recording / tests).
    pub fn state(&self) -> &GatherelayState {
        &self.state
    }

    /// This reference ignores max_steps and may exceed what fits in one episode.
    /// Call it at the START of an episode: `far_yield` decreases as the episode
    /// banks, so reading it afterwards would measure what is LEFT rather than what
    /// was there.
    pub fn oracle_far(&self) -> u32 {
        let far = self.state.far_tree as usize;
        let (fx, fy) = (far % self.config.width, far / self.config.width);
        let d = manhattan((fx, fy), self.config.camp);
        let budget = if self.config.max_cycles > 0 {
            self.config.max_cycles
        } else {
            8
        };
        let mut yield_ = self.state.far_yield;
        let mut total = 0u32;
        for _ in 0..budget {
            if yield_ == 0 {
                break;
            }
            total += u32::from(oracle_value(yield_, d, self.config.lambda));
            yield_ /= 2;
        }
        total
    }

    /// # Two rates, and never a threshold
    ///
    /// The near tree does NOT regrow: it counts once, and it is saturated for all
    /// five models (`near = 50` everywhere). Read beside the far rate it therefore
    /// discriminates nothing **on its own** — but it shows the TRADE-OFF: a model
    /// that spends its steps at the refuge has fewer left for the chain, and the far
    /// rate alone cannot see that.
    pub fn oracle_total(&self) -> u32 {
        let near = self.state.near_tree as usize;
        let (nx, ny) = (near % self.config.width, near / self.config.width);
        let d_near = manhattan((nx, ny), self.config.camp);
        // The near tree is a SOLO refuge: it is carried, never relayed. Pricing it
        // at the relay's rate would overstate what it is actually worth.
        let near_value = u32::from(decayed(self.config.near_value, d_near, self.config.lambda));
        near_value + self.oracle_far()
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Whether the episode reached a terminal state (all fruit banked or lost).
    pub fn terminated(&self) -> bool {
        self.terminated
    }

    /// Whether the episode hit the step cap.
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// Remaining fruit of a carried basket: `round(base * e^(-λ d²))`.
    /// The only place the float curve exists; the result is an integer.
    /// The decay rate THIS episode runs at.
    ///
    /// `config.lambda · (n' / n₀)²` where `n₀` is the hand-overs the far haul
    /// demands at the configured λ and `n'` is what this episode drew. The
    /// square is not a choice: the relay span is `1/√λ`, so demanding `n'`
    /// hand-overs over the same run means a span of `n₀/n'` times the
    /// original, hence a λ of `(n'/n₀)²` times it.
    ///
    /// At `n' = n₀` the factor is exactly `1.0` and the multiplication is
    /// exact in f64 — so C1 through C4, which never draw, are bit-identical
    /// to what they were before this existed.
    ///
    /// This was regime II's mechanism. It is INERT **now**:
    /// `preserve_distance` is now true everywhere, so `n' = n₀` and the factor
    /// is always exactly 1.0.
    ///
    /// Traced end to end, the extra hand-over fed nothing but this function,
    /// and this function feeds nothing but `basket_fruits`. `sample_layout`
    /// places the trees at the same Manhattan distances whatever happens. So
    /// the geometry, the chain length and **the optimal action sequence were
    /// identical to C4** — only the value delivered fell.
    ///
    /// Two further defects came with it, and they are why the record is kept:
    ///
    /// * the ORACLE read `config.lambda` while the world decayed at this one,
    ///   so on that cell alone the instrument measured a different world than
    ///   the one running — and it could never return an absurd value, so
    ///   nothing would have flagged it;
    /// * the extra draw SHIFTED THE RNG STREAM, so the cell was not "C4 but
    ///   harder", it was a different sequence of worlds. That is precisely the
    ///   shift the third probe of the fourth attempt had guarded against.
    pub fn effective_lambda(&self) -> f64 {
        let n0 = self.config.baseline_handovers().max(1) as f64;
        let n = self.state.handovers.max(1) as f64;
        let ratio = n / n0;
        self.config.lambda * ratio * ratio
    }

    pub fn basket_fruits(&self, basket: &CarriedBasket) -> u8 {
        decayed(basket.base, basket.d, self.effective_lambda())
    }

    /// Legal actions of `id` in the current state ("action masking").
    /// Moves are always legal; interaction actions only where they can have
    /// an effect; `Mark` only in Shared-Memory mode.
    pub fn available_actions(&self, id: AgentId) -> Vec<usize> {
        let pos = self.state.positions[id] as usize;
        let near = self.state.near_tree as usize;
        let far = self.state.far_tree as usize;
        let hands_free = self.state.carried[id].is_none();

        let mut legal = vec![
            Action::Up as usize,
            Action::Down as usize,
            Action::Left as usize,
            Action::Right as usize,
        ];

        let (carrier, banker) = if self.config.asymmetric_capability {
            (id.is_multiple_of(2), !id.is_multiple_of(2))
        } else {
            // Without the flag, everyone is both — the historical regime.
            (true, true)
        };

        let on_near_tree = pos == near && self.state.tree_fruits[0];
        let on_far_tree = pos == far && self.state.tree_fruits[1];
        // The banker does not harvest at the FAR tree: far fruit can therefore only
        // enter the world through the carrier's hand.
        let on_fruit_tree = on_near_tree || (on_far_tree && carrier);
        if hands_free && on_fruit_tree {
            legal.push(Action::Harvest as usize);
        }
        let camp_cell = self.config.cell(self.config.camp.0, self.config.camp.1) as usize;
        if !hands_free && (banker || pos != camp_cell) {
            legal.push(Action::Drop as usize);
        }
        if hands_free && self.state.ground_baskets[pos].is_some() {
            legal.push(Action::PickUp as usize);
        }
        if self.config.coop_mode == CoopMode::SharedMemory {
            legal.push(Action::Mark as usize);
        }
        legal
    }

    fn cell_xy(&self, cell: u16) -> (usize, usize) {
        let w = self.config.width;
        ((cell as usize) % w, (cell as usize) / w)
    }

    /// Apply one agent's action against the evolving state. Agents are
    /// processed in `AgentId` order within a tick (deterministic conflicts).
    fn apply_action(&mut self, id: AgentId, action: Action, rewards: &mut [f64]) {
        let camp_cell = self.config.cell(self.config.camp.0, self.config.camp.1);
        let pos = self.state.positions[id];
        let (x, y) = self.cell_xy(pos);

        match action {
            Action::Up | Action::Down | Action::Left | Action::Right => {
                let (nx, ny) = match action {
                    Action::Up => (x, y.saturating_sub(1)),
                    Action::Down => (x, (y + 1).min(self.config.height - 1)),
                    Action::Left => (x.saturating_sub(1), y),
                    Action::Right => ((x + 1).min(self.config.width - 1), y),
                    _ => unreachable!(),
                };
                let new_cell = self.config.cell(nx, ny);
                if new_cell != pos {
                    self.state.positions[id] = new_cell;
                    // Carrying: fatigue increments (capped) and fruit falls.
                    if let Some(mut basket) = self.state.carried[id] {
                        let before = decayed(basket.base, basket.d, self.effective_lambda());
                        basket.d = (basket.d + 1).min(self.config.max_fatigue());
                        let after = decayed(basket.base, basket.d, self.effective_lambda());
                        let _ = before.saturating_sub(after); // the lost fruit vanishes
                        self.state.carried[id] = Some(basket);
                    }
                }
            }
            Action::Harvest => {
                if self.state.carried[id].is_some() {
                    return; // hands full
                }
                let near = self.state.near_tree;
                let far = self.state.far_tree;
                if pos == near && self.state.tree_fruits[0] {
                    self.state.tree_fruits[0] = false;
                    self.stats.harvests += 1;
                    self.contributions[id].harvests += 1;
                    self.state.carried[id] = Some(CarriedBasket {
                        base: self.config.near_value,
                        d: 0,
                        from_far: false,
                        relayed: false,
                    });
                } else if pos == far && self.state.tree_fruits[1] {
                    self.state.tree_fruits[1] = false;
                    self.stats.harvests += 1;
                    self.contributions[id].harvests += 1;
                    self.state.carried[id] = Some(CarriedBasket {
                        base: self.state.far_yield,
                        d: 0,
                        from_far: true,
                        relayed: false,
                    });
                }
            }
            Action::Drop => {
                let Some(basket) = self.state.carried[id] else {
                    return;
                };
                let fruits = self.basket_fruits(&basket);
                self.state.carried[id] = None;
                if pos == camp_cell {
                    // Deposit: the only reward event (sparse-pure).
                    if basket.from_far {
                        self.stats.banked_far += u32::from(fruits);
                        self.contributions[id].banked_far += u32::from(fruits);
                        if basket.relayed {
                            self.stats.banked_far_relayed += u32::from(fruits);
                            self.contributions[id].banked_far_relayed += u32::from(fruits);
                        }
                        // Regrow the far tree with diminishing yield — each
                        // cycle is less profitable, forcing diversity.
                        if self.config.max_cycles > 0 {
                            self.state.tree_fruits[1] = true;
                            self.state.far_yield /= 2;
                        }
                    } else {
                        self.stats.banked_near += u32::from(fruits);
                        self.contributions[id].banked_near += u32::from(fruits);
                        // Near tree does NOT regrow: after the easy refuge is
                        // spent, agents must venture to the far tree (relay).
                    }
                    if self.config.max_cycles > 0 {
                        self.state.banked_cycles += 1;
                    }
                    reward::distribute(self.config.coop_mode, f64::from(fruits), id, rewards);
                } else if fruits > 0 && self.state.ground_baskets[pos as usize].is_none() {
                    self.stats.drops += 1;
                    self.contributions[id].drops += 1;
                    self.state.ground_baskets[pos as usize] = Some(GroundBasket {
                        fruits,
                        from_far: basket.from_far,
                        dropper: id as u8,
                        dropper_base: basket.base,
                        dropper_d: basket.d,
                        relayed: basket.relayed,
                    });
                }
                // Dropping an empty basket destroys it (nothing to relay).
            }
            Action::PickUp => {
                if self.state.carried[id].is_some() {
                    return;
                }
                let Some(ground) = self.state.ground_baskets[pos as usize] else {
                    return;
                };
                self.state.ground_baskets[pos as usize] = None;
                self.stats.pickups += 1;
                self.contributions[id].pickups += 1;
                self.state.carried[id] = if ground.dropper as usize != id {
                    // Relay: a FRESH carrier — fatigue restarts from zero on
                    // the decayed fruit value. This is the only way to
                    // flatten the loss curve (cooperation enforcer).
                    self.stats.relays += 1;
                    self.contributions[id].relays += 1;
                    self.contributions[ground.dropper as usize].trusted += 1;
                    Some(CarriedBasket {
                        base: ground.fruits,
                        d: 0,
                        from_far: ground.from_far,
                        relayed: true,
                    })
                } else {
                    // Self-pickup: fatigue belongs to the carrier — resume
                    // exactly where the dropper left off (solo drop/pickup
                    // cycles give no advantage).
                    Some(CarriedBasket {
                        base: ground.dropper_base,
                        d: ground.dropper_d,
                        from_far: ground.from_far,
                        relayed: ground.relayed,
                    })
                };
            }
            Action::Mark => {
                if self.config.coop_mode == CoopMode::SharedMemory {
                    self.state.markers[pos as usize] = true;
                }
            }
        }
    }

    fn check_termination(&mut self) {
        if self.config.max_cycles > 0 && self.state.banked_cycles >= self.config.max_cycles {
            self.terminated = true;
            return;
        }
        let nothing_on_trees = !self.state.tree_fruits[0] && !self.state.tree_fruits[1];
        let nothing_carried = self.state.carried.iter().all(Option::is_none);
        let nothing_on_ground = self.state.ground_baskets.iter().all(Option::is_none);
        if nothing_on_trees && nothing_carried && nothing_on_ground {
            self.terminated = true;
        }
        if self.state.step >= self.config.max_steps {
            self.truncated = true;
        }
    }
}

/// `round(base * e^(-λ d²))` — the fatigue curve, evaluated to an integer.
fn decayed(base: u8, d: u8, lambda: f64) -> u8 {
    let v = f64::from(base) * (-lambda * f64::from(d) * f64::from(d)).exp();
    v.round() as u8
}

/// Reference yield for one basket over the Manhattan distance to camp.
/// Apply decay and integer rounding after each one-cell leg. This models
/// fresh carriers without accounting for positioning or the episode horizon.
///
/// For the first C1 basket, a one-step relay delivers 77 fruit. A single
/// six-step leg delivers zero under the same decay rule.
pub fn oracle_value(base: u8, distance: u8, lambda: f64) -> u8 {
    // Zero distance: nothing to lose. Also the guard that makes the loop total.
    if distance == 0 {
        return base;
    }
    // The tutor's relay: `distance` legs of ONE cell, each starting fresh from
    // what the previous leg delivered.
    (0..distance).fold(base, |v, _| decayed(v, 1, lambda))
}

/// The far tree REGROWS after each banking, with its yield HALVED
/// (`far_yield /= 2`), so an episode is not one basket: it is a decreasing
/// sequence, until the yield reaches zero or the cycle budget runs out.
///
/// # This model was CHECKED against three measured scores, and it explains them
///
/// On C1 (far at distance 6, `far_value = 255`, `λ = 0.2`, exam of 50):
///
/// | | measured | of the reference |
/// |---|---|---|
/// | SARSA | **7 700** | **100 %** — the perfect relay, every episode |
/// | a third learner, external to this crate | **7 385** | **95.9 %** |
/// | Monte-Carlo | **3 850** | **50 %** — consistent with one cycle per episode |
///
/// The near tree does not regrow, so it contributes once and is not counted here:
/// this horizon-free reference denominates `banked_far_relayed`, which is what the dual criterion
/// reads.
pub fn oracle_episode_far(config: &GatherelayConfig) -> u32 {
    let d = manhattan(config.far_tree, config.camp);
    let budget = if config.max_cycles > 0 {
        config.max_cycles
    } else {
        // No cycle cap: the halving alone ends the sequence, and `far_value` is
        // a `u8`, so eight halvings exhaust any starting yield.
        8
    };
    let mut yield_ = config.far_value;
    let mut total = 0u32;
    for _ in 0..budget {
        if yield_ == 0 {
            break;
        }
        total += u32::from(oracle_value(yield_, d, config.lambda));
        yield_ /= 2;
    }
    total
}

/// Manhattan distance — the world's only metric, and the one the decay reads.
fn manhattan(a: (usize, usize), b: (usize, usize)) -> u8 {
    (a.0.abs_diff(b.0) + a.1.abs_diff(b.1)) as u8
}

/// Xorshift step over an external state (env RNG).
fn xorshift(state: &mut u64) -> u32 {
    let mut rng = Rng::from_state(*state);
    let drawn = rng.next_u32();
    *state = rng.state();
    drawn
}

impl MultiAgentEnv for Gatherelay {
    type Obs = LocalObservation;

    fn reset(&mut self, seed: Option<u64>) -> HashMap<AgentId, LocalObservation> {
        if let Some(s) = seed {
            self.rng_state = s | 1; // xorshift state must be non-zero
            self.day = 0; // re-seeding restarts the hidden season calendar
        }
        let mut rng = self.rng_state;
        self.state = Self::initial_state(&self.config, &mut rng, self.day);
        self.rng_state = rng;
        self.day = self.day.wrapping_add(1); // next reset = next day
        self.stats = Stats::default();
        self.contributions.clear();
        self.contributions
            .resize(self.config.n_agents, AgentContribution::default());
        self.terminated = false;
        self.truncated = false;
        (0..self.config.n_agents)
            .map(|id| (id, observation::observe(self, id)))
            .collect()
    }

    fn step(&mut self, actions: &HashMap<AgentId, usize>) -> StepBundle<LocalObservation> {
        let mut rewards = vec![0.0f64; self.config.n_agents];

        // Within-tick agent ordering (scenario axis): fixed AgentId order, or
        // a per-tick Fisher-Yates shuffle from the seeded env RNG.
        let mut order: Vec<usize> = (0..self.config.n_agents).collect();
        if self.config.conflict_order == ConflictOrder::RandomSeeded {
            for i in (1..order.len()).rev() {
                let j = (xorshift(&mut self.rng_state) as usize) % (i + 1);
                order.swap(i, j);
            }
        }
        for id in order {
            if let Some(&raw) = actions.get(&id) {
                self.apply_action(id, Action::from_index(raw), &mut rewards);
            }
        }
        // A library must not panic on a caller that over-calls it. It saturates:
        // `truncated` has been true for a long while, the exact step beyond the
        // cap means nothing any more, and the counter simply stops lying by
        // wrapping back to zero.
        self.state.step = self.state.step.saturating_add(1);
        self.check_termination();

        StepBundle {
            obs: (0..self.config.n_agents)
                .map(|id| (id, observation::observe(self, id)))
                .collect(),
            rewards: rewards.into_iter().enumerate().collect(),
            // `check_termination` has always distinguished them; HERE is where
            // they were merged into a single `dones`, and it was that merge
            // which then arrived in a parameter named `terminated`. See
            // `multi_agent::StepBundle::truncations` for what it cost, and
            // `docs/ENVIRONMENT.md#versions-of-the-world` for the version that records it.
            terminations: (0..self.config.n_agents)
                .map(|id| (id, self.terminated))
                .collect(),
            truncations: (0..self.config.n_agents)
                .map(|id| (id, self.truncated))
                .collect(),
        }
    }

    fn get_global_state(&self) -> Vec<f32> {
        reward::global_state(self)
    }

    fn n_agents(&self) -> usize {
        self.config.n_agents
    }

    fn n_actions(&self) -> usize {
        N_ACTIONS
    }

    fn observation_space(&self, _agent: AgentId) -> Space {
        Space::interval(
            observation::FEATURE_LOW,
            observation::FEATURE_HIGH,
            observation::FEATURE_DIM,
        )
    }

    fn legal_actions(&self, agent: AgentId) -> Vec<usize> {
        self.available_actions(agent)
    }

    fn record_frame(&self) -> serde_json::Value {
        record::frame(self)
    }
}

#[cfg(test)]
mod playthroughs;
#[cfg(test)]
mod spaces_are_honest;
#[cfg(test)]
mod tests;
