//! The bench runs whole arms: a model trains, then sits an exam, and a single
//! line comes out. An arena where a language model plays needs the other grain:
//! *look, act, look again*. This module is that grain, and it is the **only**
//! place the arena's rules live. The Worker, the browser page, the Python CLI and
//! the local MCP server call it; none of them recomputes a score, a verdict, a
//! stop or a refusal. *A bridge that computes is a second implementation.*
//!
//! # What it refuses to do
//!
//! - **An illegal action is REFUSED, never substituted.** The bench removed a
//!   legal-action substitution once and the arm moved by +54 %.
//! - **A seat sees its own view.** [`Game::observe`] returns one [`WireObs`];
//!   [`Game::observe_both`] is the union of the two local views, never the global
//!   state. The global frame goes to the viewer, not to a player.
//! - **No rate is clamped.** [`Score`] carries raw numerators and denominators: an
//!   instrument that cannot show an absurd value fails invisibly (rule 16).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::agent_protocol::{ACTION_NAMES, WireObs};
use crate::envs::gatherelay::{
    CampKnowledge, ConflictOrder, Gatherelay, GatherelayConfig, Preset, Scenario, Stats, record,
};
use crate::multi_agent::MultiAgentEnv;

/// The longest plan one call may carry. A plan is a RESOLUTION of the conversation,
/// not a budget: one episode is 300 to 400 ticks, and a chat client stops after a
/// few dozen tool calls, so one tick per call cannot be played at all.
pub const PLAN_MAX: usize = 20;

/// The two seats of every cell.
pub const SEATS: usize = 2;

// ─────────────────────────────────────────────────────────────────────────────
// The cells
// ─────────────────────────────────────────────────────────────────────────────

/// WHERE they play. The 2×2 is an axis pair (reach × visibility); C5 is C4's
/// world with a longer chain. The harness's `bench::cells::Cell` reads its
/// world from here and keeps only the learners' budgets, which are not the
/// world's business.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Cell {
    #[serde(rename = "C1")]
    C1NearClear,
    #[serde(rename = "C2")]
    C2FarClear,
    #[serde(rename = "C3")]
    C3NearForest,
    #[serde(rename = "C4")]
    C4FarForest,
    #[serde(rename = "C5")]
    C5Composition,
    #[serde(rename = "C1R")]
    C1RisenLearning,
    #[serde(rename = "C2R")]
    C2RisenLearning,
}

impl Cell {
    /// The five cells, in the order every column of the matrix follows.
    pub const ALL: [Cell; 5] = [
        Cell::C1NearClear,
        Cell::C2FarClear,
        Cell::C3NearForest,
        Cell::C4FarForest,
        Cell::C5Composition,
    ];

    /// The worlds that are not columns of the matrix, each the twin of a cell.
    pub const VARIANTS: [Cell; 2] = [Cell::C1RisenLearning, Cell::C2RisenLearning];

    /// `"C1"` … `"C5"`, and the variants (`"C1R"`, `"C2R"`), case-insensitive.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_uppercase().as_str() {
            "C1" => Some(Cell::C1NearClear),
            "C2" => Some(Cell::C2FarClear),
            "C3" => Some(Cell::C3NearForest),
            "C4" => Some(Cell::C4FarForest),
            "C5" => Some(Cell::C5Composition),
            "C1R" => Some(Cell::C1RisenLearning),
            "C2R" => Some(Cell::C2RisenLearning),
            _ => None,
        }
    }

    /// `"C1"` … `"C5"`.
    pub fn id(self) -> &'static str {
        match self {
            Cell::C1NearClear => "C1",
            Cell::C2FarClear => "C2",
            Cell::C3NearForest => "C3",
            Cell::C4FarForest => "C4",
            Cell::C5Composition => "C5",
            Cell::C1RisenLearning => "C1R",
            Cell::C2RisenLearning => "C2R",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Cell::C1NearClear => "Near+Clear",
            Cell::C2FarClear => "Far+Clear",
            Cell::C3NearForest => "Near+Forest",
            Cell::C4FarForest => "Far+Forest",
            Cell::C5Composition => "Far+Long",
            Cell::C1RisenLearning => "Near+Clear, local camp visibility and seeded conflict order",
            Cell::C2RisenLearning => "Far+Clear, local camp visibility and seeded conflict order",
        }
    }

    pub fn preset(self) -> Preset {
        match self {
            Cell::C1NearClear | Cell::C1RisenLearning | Cell::C3NearForest => Preset::Small,
            Cell::C2FarClear | Cell::C2RisenLearning | Cell::C4FarForest => Preset::Full,
            Cell::C5Composition => Preset::Long,
        }
    }

    pub fn scenario(self) -> Scenario {
        match self {
            Cell::C1NearClear
            | Cell::C1RisenLearning
            | Cell::C2FarClear
            | Cell::C2RisenLearning => Scenario::Classic,
            Cell::C3NearForest | Cell::C4FarForest => Scenario::Generalization,
            Cell::C5Composition => Scenario::Composition,
        }
    }

    pub fn config(self) -> GatherelayConfig {
        let mut c = GatherelayConfig::preset(self.preset()).with_scenario(self.scenario());
        if matches!(self, Cell::C1RisenLearning | Cell::C2RisenLearning) {
            // the two overrides of `risen_learning_classic`, and nothing else: the layout stays fixed
            c.camp_knowledge = CampKnowledge::InVisionOnly;
            c.conflict_order = ConflictOrder::RandomSeeded;
        }
        c
    }

    pub fn seed_draws_world(self) -> bool {
        let c = self.config();
        c.randomize_layout || c.conflict_order == ConflictOrder::RandomSeeded
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// The verdict, and the order
// ─────────────────────────────────────────────────────────────────────────────

pub fn verdict(near: u32, far_relayed: u32) -> bool {
    near > 0 && far_relayed > 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reading {
    Helped,
    Unchanged,
    Hurt,
}

pub fn teaching_reading(witness_verdict: bool, taught_verdict: bool) -> Reading {
    match (witness_verdict, taught_verdict) {
        (false, true) => Reading::Helped,
        (true, false) => Reading::Hurt,
        _ => Reading::Unchanged,
    }
}

/// For each threshold `τ`, the fraction of arms that reach at least `τ`. A model
/// dominates another if its curve is at or above everywhere; two curves that cross
/// are INCOMPARABLE, never separated by whichever τ we happened to pick.
pub mod profiles {
    use std::cmp::Ordering;

    /// The threshold grid is a RESOLUTION (rule 7): one site, never an argument.
    pub const TAUS: [f64; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

    pub fn profile(scores: &[f64]) -> Vec<f64> {
        if scores.is_empty() {
            return Vec::new();
        }
        let n = scores.len() as f64;
        TAUS.iter()
            .map(|&t| scores.iter().filter(|&&s| s >= t).count() as f64 / n)
            .collect()
    }

    pub fn dominates(a: &[f64], b: &[f64]) -> Option<Ordering> {
        if a.is_empty() || b.is_empty() || a.len() != b.len() {
            return None;
        }
        let mut above = false;
        let mut below = false;
        for (x, y) in a.iter().zip(b.iter()) {
            if x > y {
                above = true;
            }
            if x < y {
                below = true;
            }
        }
        match (above, below) {
            (true, true) => None, // they cross
            (true, false) => Some(Ordering::Greater),
            (false, true) => Some(Ordering::Less),
            (false, false) => Some(Ordering::Equal),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// The nonce
// ─────────────────────────────────────────────────────────────────────────────

/// Why a nonce could not be drawn. The judge publishes the refusal; it never
/// falls back to a canonical seed, which would be a seed the contestant could tune.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonceRefused {
    /// No candidate in the bounded search had anything to bank: a cell nobody can
    /// bank measures nothing.
    NothingReachable { cell: Cell, tried: u32 },
}

/// The canonical seeds — public, for developing and reproducing.
pub const CANONICAL_SEEDS: [u64; 5] = [11, 42, 97, 123, 777];

/// The draw is a pure function of `entropy` (splitmix64): the same entropy gives
/// the same nonce, which is what makes a published nonce re-checkable. A
/// candidate whose world banks nothing (`oracle_far == 0`) or that collides with a
/// canonical seed is skipped, deterministically.
pub fn draw_nonce(entropy: u64, cell: Cell) -> Result<u64, NonceRefused> {
    const TRIES: u32 = 64;
    let mut state = entropy;
    for _ in 0..TRIES {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let candidate = z ^ (z >> 31);
        if CANONICAL_SEEDS.contains(&candidate) {
            continue;
        }
        if Game::new(cell, candidate).oracle_far > 0 {
            return Ok(candidate);
        }
    }
    Err(NonceRefused::NothingReachable { cell, tried: TRIES })
}

// ─────────────────────────────────────────────────────────────────────────────
// One game
// ─────────────────────────────────────────────────────────────────────────────

/// What one seat sees, and may do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeatView {
    pub seat: usize,
    pub step: u16,
    pub obs: WireObs,
    /// The legal actions, BY NAME ([`ACTION_NAMES`]). Never empty.
    pub legal: Vec<String>,
    pub done: bool,
}

/// Something the world did during a tick — the moments a plan stops at.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Event {
    Harvest,
    Drop,
    PickUp,
    Relay,
    BankedNear { fruit: u32 },
    BankedFar { fruit: u32, relayed: u32 },
    Ended { truncated: bool },
}

/// Why the world refused a move. It is said, never repaired.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "refused", rename_all = "snake_case")]
pub enum Refusal {
    /// The game is over; nothing more can be played.
    Over,
    /// An action name the world does not know.
    UnknownAction { seat: usize, action: String },
    /// A known action that is not legal for that seat at that tick.
    Illegal {
        seat: usize,
        action: String,
        legal: Vec<String>,
    },
    /// An empty plan, or one longer than [`PLAN_MAX`].
    PlanLength { len: usize, max: usize },
    /// A seat index outside `0..SEATS`.
    NoSuchSeat { seat: usize },
}

/// The outcome of a plan: the ticks actually played, what happened, and why it
/// stopped. A refusal in the middle keeps the ticks played before it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanOutcome {
    pub ticks: usize,
    pub events: Vec<Event>,
    pub refusal: Option<Refusal>,
    pub done: bool,
}

/// The score of a game — raw counts, never a clamped rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Score {
    pub near: u32,
    pub far: u32,
    pub far_relayed: u32,
    pub relays: u32,
    /// The tutor's relay, read from the live state at the start of the episode.
    pub oracle_far: u32,
    pub oracle_total: u32,
    pub verdict: bool,
}

impl Score {
    /// `far_relayed / oracle_far`, as a pair. The caller divides if it wants to;
    /// nobody here bounds it.
    pub fn relayed_rate(&self) -> (u32, u32) {
        (self.far_relayed, self.oracle_far)
    }

    /// `(near + far) / oracle_total`, as a pair.
    pub fn total_rate(&self) -> (u32, u32) {
        (self.near + self.far, self.oracle_total)
    }

    pub fn rates(&self) -> (Option<f64>, Option<f64>) {
        let ratio = |(n, d): (u32, u32)| (d > 0).then(|| f64::from(n) / f64::from(d));
        (ratio(self.relayed_rate()), ratio(self.total_rate()))
    }
}

/// How the controls are held — the two tracks of the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Track {
    /// Two contexts, one per seat, no channel — as every seat of the bench.
    Duo,
    /// One controller holding both seats — the ARC-AGI-3 shape.
    Coordinated,
}

/// One episode of one cell, played one tick at a time.
pub struct Game {
    cell: Cell,
    seed: u64,
    env: Gatherelay,
    obs: HashMap<usize, crate::envs::gatherelay::LocalObservation>,
    header: serde_json::Value,
    frames: Vec<serde_json::Value>,
    oracle_far: u32,
    oracle_total: u32,
    done: bool,
    /// 🃏 The bench's tutor, in the shadow: fed every seat's local view at every tick,
    /// it never plays — it only answers [`Game::joker`].
    tutor: crate::tutor::RelayTutor,
}

impl Game {
    /// A fresh episode of `cell` on `seed`. The oracle is read NOW, at the start:
    /// the far yield decreases as the episode banks.
    pub fn new(cell: Cell, seed: u64) -> Self {
        let mut env = Gatherelay::new(cell.config());
        let obs = env.reset(Some(seed));
        let header = record::header(&env);
        let first = record::frame(&env);
        let oracle_far = env.oracle_far();
        let oracle_total = env.oracle_total();
        Game {
            cell,
            seed,
            env,
            obs,
            header,
            frames: vec![first],
            oracle_far,
            oracle_total,
            done: false,
            tutor: crate::tutor::RelayTutor::new(),
        }
    }

    pub fn cell(&self) -> Cell {
        self.cell
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn done(&self) -> bool {
        self.done
    }

    pub fn step_index(&self) -> u16 {
        self.env.state().step
    }

    fn legal_names(&self, seat: usize) -> Vec<String> {
        self.env
            .available_actions(seat)
            .into_iter()
            .map(|a| ACTION_NAMES[a].to_string())
            .collect()
    }

    /// What `seat` sees — its own local view, and only that.
    pub fn observe(&self, seat: usize) -> Result<SeatView, Refusal> {
        if seat >= SEATS {
            return Err(Refusal::NoSuchSeat { seat });
        }
        Ok(SeatView {
            seat,
            step: self.step_index(),
            obs: WireObs::from(&self.obs[&seat]),
            legal: self.legal_names(seat),
            done: self.done,
        })
    }

    /// 🃏 **A JOKER** — the gesture the bench's tutor would make for `seat` now, on that
    /// seat's local view only. Asking moves nothing: a copy of the shadow tutor answers,
    /// after the seats before `seat` (the order the bench asks in). The caller counts it.
    pub fn joker(&self, seat: usize) -> Result<String, Refusal> {
        if seat >= SEATS {
            return Err(Refusal::NoSuchSeat { seat });
        }
        if self.done {
            return Err(Refusal::Over);
        }
        let mut tutor = self.tutor.clone();
        let action = (0..=seat)
            .map(|s| tutor.action(s, &self.obs[&s], 0))
            .last()
            .expect("seat 0 exists");
        let name = ACTION_NAMES[action].to_string();
        if !self.env.available_actions(seat).contains(&action) {
            return Err(Refusal::Illegal {
                seat,
                action: name,
                legal: self.legal_names(seat),
            });
        }
        Ok(name)
    }

    /// The union of the two local views — never the global state.
    pub fn observe_both(&self) -> [SeatView; SEATS] {
        [
            self.observe(0).expect("seat 0 exists"),
            self.observe(1).expect("seat 1 exists"),
        ]
    }

    fn decode(&self, seat: usize, name: &str) -> Result<usize, Refusal> {
        let Some(index) = ACTION_NAMES.iter().position(|n| *n == name) else {
            return Err(Refusal::UnknownAction {
                seat,
                action: name.to_string(),
            });
        };
        if !self.env.available_actions(seat).contains(&index) {
            return Err(Refusal::Illegal {
                seat,
                action: name.to_string(),
                legal: self.legal_names(seat),
            });
        }
        Ok(index)
    }

    /// One tick, both seats. Validated in full before anything moves: a refusal
    /// leaves the world exactly where it was.
    pub fn step(&mut self, joint: [&str; SEATS]) -> Result<Vec<Event>, Refusal> {
        if self.done {
            return Err(Refusal::Over);
        }
        let a0 = self.decode(0, joint[0])?;
        let a1 = self.decode(1, joint[1])?;
        Ok(self.advance_parallel([a0, a1]))
    }

    /// Replay indices already executed by the Parallel API, including masked moves.
    /// The environment handles each seat independently, unlike strict joint play.
    pub fn advance_parallel(&mut self, joint: [usize; SEATS]) -> Vec<Event> {
        let before = self.env.stats();
        let actions: HashMap<usize, usize> = joint.into_iter().enumerate().collect();
        for seat in 0..SEATS {
            self.tutor.action(seat, &self.obs[&seat], 0);
        }
        let bundle = self.env.step(&actions);
        self.obs = bundle.obs;
        self.frames.push(record::frame(&self.env));
        let after = self.env.stats();
        let mut events = diff(&before, &after);
        // A game always runs to `max_steps` (2026-11-11). The world may terminate before — nothing left on a tree, in a
        // basket or on the ground — and the gatherers then walk an empty world: the score can no longer move, but the
        // game's length, its calls and its cost are the same for every seat, never cut short by a loss.
        if self.env.state().step >= self.env.config.max_steps {
            self.done = true;
            events.push(Event::Ended { truncated: true });
        }
        events
    }

    /// `plans[s]` is seat `s`'s own list of actions. In the duo track each seat
    /// wrote its list without seeing the other's; in the coordinated track one
    /// controller wrote both. Either way the series stops when EITHER list runs
    /// out — a seat with nothing left to do cannot be made to stand still in its
    /// name.
    pub fn run_plans(&mut self, plans: [&[String]; SEATS]) -> PlanOutcome {
        let len = plans[0].len().min(plans[1].len());
        let longest = plans[0].len().max(plans[1].len());
        if len == 0 || longest > PLAN_MAX {
            return PlanOutcome {
                ticks: 0,
                events: Vec::new(),
                refusal: Some(Refusal::PlanLength {
                    len: if len == 0 { 0 } else { longest },
                    max: PLAN_MAX,
                }),
                done: self.done,
            };
        }
        let mut ticks = 0;
        for (a0, a1) in plans[0].iter().zip(plans[1].iter()) {
            match self.step([a0.as_str(), a1.as_str()]) {
                Ok(events) => {
                    ticks += 1;
                    if !events.is_empty() {
                        return PlanOutcome {
                            ticks,
                            events,
                            refusal: None,
                            done: self.done,
                        };
                    }
                }
                Err(refusal) => {
                    return PlanOutcome {
                        ticks,
                        events: Vec::new(),
                        refusal: Some(refusal),
                        done: self.done,
                    };
                }
            }
        }
        PlanOutcome {
            ticks,
            events: Vec::new(),
            refusal: None,
            done: self.done,
        }
    }

    pub fn header(&self) -> &serde_json::Value {
        &self.header
    }

    /// The latest frame — what the viewer draws now.
    pub fn frame(&self) -> &serde_json::Value {
        self.frames
            .last()
            .expect("a game always holds its first frame")
    }

    pub fn score(&self) -> Score {
        let s = self.env.stats();
        Score {
            near: s.banked_near,
            far: s.banked_far,
            far_relayed: s.banked_far_relayed,
            relays: s.relays,
            oracle_far: self.oracle_far,
            oracle_total: self.oracle_total,
            verdict: verdict(s.banked_near, s.banked_far_relayed),
        }
    }

    /// `[header, frame…]` — the format `cargo viz` reads, unchanged.
    pub fn replay(&self) -> serde_json::Value {
        let mut header = self.header.clone();
        if let Some(h) = header.as_object_mut() {
            h.insert("seed".into(), self.seed.into());
            h.insert("cell".into(), self.cell.id().into());
        }
        let mut all = Vec::with_capacity(self.frames.len() + 1);
        all.push(header);
        all.extend(self.frames.iter().cloned());
        serde_json::Value::Array(all)
    }
}

fn diff(before: &Stats, after: &Stats) -> Vec<Event> {
    let mut events = Vec::new();
    if after.harvests > before.harvests {
        events.push(Event::Harvest);
    }
    if after.drops > before.drops {
        events.push(Event::Drop);
    }
    if after.pickups > before.pickups {
        events.push(Event::PickUp);
    }
    if after.relays > before.relays {
        events.push(Event::Relay);
    }
    if after.banked_near > before.banked_near {
        events.push(Event::BankedNear {
            fruit: after.banked_near - before.banked_near,
        });
    }
    if after.banked_far > before.banked_far {
        events.push(Event::BankedFar {
            fruit: after.banked_far - before.banked_far,
            relayed: after.banked_far_relayed - before.banked_far_relayed,
        });
    }
    events
}

pub mod duo;

#[cfg(test)]
mod tests;
