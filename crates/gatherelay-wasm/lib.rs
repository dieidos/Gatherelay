//! The arena's Worker (one Durable Object per game) and its browser page load
//! this one artefact. Every export parses its arguments, calls `play`, and
//! serialises what `play` answered — as a JSON string, so the JavaScript side
//! never mirrors a Rust type it could drift from.

use gatherelay::play::{self, Cell, Game};
use wasm_bindgen::prelude::*;

fn cell(id: &str) -> Result<Cell, JsError> {
    Cell::parse(id).ok_or_else(|| JsError::new(&format!("unknown cell `{id}` (C1…C5, C1R, C2R)")))
}

fn seed(s: &str) -> Result<u64, JsError> {
    s.parse::<u64>()
        .map_err(|_| JsError::new(&format!("a seed is a decimal u64, got `{s}`")))
}

fn json<T: serde::Serialize + ?Sized>(v: &T) -> String {
    serde_json::to_string(v).expect("play's types always serialise")
}

/// One game — a thin handle on `play::Game`.
#[wasm_bindgen]
pub struct WasmGame {
    inner: Game,
}

#[wasm_bindgen]
impl WasmGame {
    #[wasm_bindgen(constructor)]
    pub fn new(cell_id: &str, seed_dec: &str) -> Result<WasmGame, JsError> {
        Ok(WasmGame {
            inner: Game::new(cell(cell_id)?, seed(seed_dec)?),
        })
    }

    pub fn cell(&self) -> String {
        self.inner.cell().id().to_string()
    }

    pub fn seed(&self) -> String {
        self.inner.seed().to_string()
    }

    pub fn done(&self) -> bool {
        self.inner.done()
    }

    /// `SeatView` as JSON, or a `Refusal` as JSON in the error.
    pub fn observe(&self, seat: usize) -> Result<String, JsError> {
        self.inner
            .observe(seat)
            .map(|v| json(&v))
            .map_err(|r| JsError::new(&json(&r)))
    }

    pub fn observe_both(&self) -> String {
        json(&self.inner.observe_both())
    }

    /// 🃏 The tutor's gesture for `seat`, on its local view, as an action name; a
    /// `Refusal` as JSON in the error. Asking moves nothing; the caller counts it.
    pub fn joker(&self, seat: usize) -> Result<String, JsError> {
        self.inner.joker(seat).map_err(|r| JsError::new(&json(&r)))
    }

    /// One joint tick. `Ok(events)` or `Err(refusal)`, both as JSON — a refusal is
    /// an answer, not an exception, so it travels as data.
    pub fn step(&mut self, a0: &str, a1: &str) -> String {
        match self.inner.step([a0, a1]) {
            Ok(events) => format!(r#"{{"ok":true,"events":{}}}"#, json(&events)),
            Err(r) => format!(r#"{{"ok":false,"refusal":{}}}"#, json(&r)),
        }
    }

    /// `plans_json` = `[[seat 0 actions…], [seat 1 actions…]]` → `PlanOutcome` JSON.
    pub fn run_plans(&mut self, plans_json: &str) -> Result<String, JsError> {
        let plans: [Vec<String>; 2] = serde_json::from_str(plans_json)
            .map_err(|e| JsError::new(&format!("plans must be [[...],[...]]: {e}")))?;
        Ok(json(&self.inner.run_plans([&plans[0], &plans[1]])))
    }

    pub fn score(&self) -> String {
        json(&self.inner.score())
    }

    pub fn header(&self) -> String {
        json(self.inner.header())
    }

    pub fn frame(&self) -> String {
        json(self.inner.frame())
    }

    /// `[header, frame…]` — what `cargo viz` reads.
    pub fn replay(&self) -> String {
        json(&self.inner.replay())
    }
}

/// The verdict at its one site.
#[wasm_bindgen]
pub fn verdict(near: u32, far_relayed: u32) -> bool {
    play::verdict(near, far_relayed)
}

/// `helped` / `unchanged` / `hurt` — a taught game read against its witness, at its one site.
#[wasm_bindgen]
pub fn teaching_reading(witness_verdict: bool, taught_verdict: bool) -> String {
    let r = play::teaching_reading(witness_verdict, taught_verdict);
    serde_json::to_value(r)
        .expect("a Reading serialises")
        .as_str()
        .expect("a unit variant")
        .to_owned()
}

/// `scores_json` = `[0.0 …]` → the profile over `TAUS`, as JSON.
#[wasm_bindgen]
pub fn profile(scores_json: &str) -> Result<String, JsError> {
    let scores: Vec<f64> =
        serde_json::from_str(scores_json).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(json(&play::profiles::profile(&scores)))
}

/// `score_json` (a `play::Score`) → `{"relayed": r|null, "total": t|null}` — the two
/// rates of a profile, computed at their one site.
#[wasm_bindgen]
pub fn rates(score_json: &str) -> Result<String, JsError> {
    let s: play::Score =
        serde_json::from_str(score_json).map_err(|e| JsError::new(&e.to_string()))?;
    let (relayed, total) = s.rates();
    Ok(json(
        &serde_json::json!({ "relayed": relayed, "total": total }),
    ))
}

/// `"greater" | "less" | "equal" | "incomparable"`.
#[wasm_bindgen]
pub fn dominates(a_json: &str, b_json: &str) -> Result<String, JsError> {
    let a: Vec<f64> = serde_json::from_str(a_json).map_err(|e| JsError::new(&e.to_string()))?;
    let b: Vec<f64> = serde_json::from_str(b_json).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(match play::profiles::dominates(&a, &b) {
        Some(std::cmp::Ordering::Greater) => "greater",
        Some(std::cmp::Ordering::Less) => "less",
        Some(std::cmp::Ordering::Equal) => "equal",
        None => "incomparable",
    }
    .to_string())
}

/// The nonce for `cell` from `entropy_dec` (a decimal u64), as a decimal string.
#[wasm_bindgen]
pub fn draw_nonce(entropy_dec: &str, cell_id: &str) -> Result<String, JsError> {
    play::draw_nonce(seed(entropy_dec)?, cell(cell_id)?)
        .map(|n| n.to_string())
        .map_err(|r| JsError::new(&json(&r)))
}

/// The cells, with what the instrument must say about each.
#[wasm_bindgen]
pub fn cells() -> String {
    let rows: Vec<_> = Cell::ALL
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.id(),
                "name": c.name(),
                "seed_draws_world": c.seed_draws_world(),
            })
        })
        .collect();
    json(&rows)
}

/// The variant worlds (`Cell::VARIANTS`): playable, never a column of the matrix.
#[wasm_bindgen]
pub fn variants() -> String {
    let rows: Vec<_> = Cell::VARIANTS
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.id(),
                "name": c.name(),
                "seed_draws_world": c.seed_draws_world(),
            })
        })
        .collect();
    json(&rows)
}

/// The four numbers a reading carries, minus the suite's (the bench owns it).
#[wasm_bindgen]
pub fn versions() -> String {
    json(&serde_json::json!({
        "semantics": gatherelay::SEMANTICS,
        "agent_protocol": gatherelay::agent_protocol::AGENT_PROTOCOL,
        "crate": env!("CARGO_PKG_VERSION"),
        "plan_max": play::PLAN_MAX,
        "canonical_seeds": play::CANONICAL_SEEDS,
        "actions": gatherelay::agent_protocol::ACTION_NAMES,
    }))
}

fn parsed<T: serde::de::DeserializeOwned>(what: &str, s: &str) -> Result<T, JsError> {
    serde_json::from_str(s).map_err(|e| JsError::new(&format!("{what}: {e}")))
}

/// The duo harness as a state machine: `next(input_json)` takes what it asked for and
/// answers what it needs next (`views`, `asks`, `joker`, `play`, `end`), with its log
/// lines. The page carries prompts to the player's model and plans to the world — the
/// decisions about WHEN to ask, WHAT to ask and what to play are all made here.
#[wasm_bindgen]
pub struct WasmDuo {
    inner: play::duo::Duo,
}

#[wasm_bindgen]
impl WasmDuo {
    /// `rules_json` = `arena_rules.json` whole; `settings_json` = the declared settings.
    /// `dry`: no model, the first legal action.
    #[wasm_bindgen(constructor)]
    pub fn new(
        rules_json: &str,
        settings_json: &str,
        lesson_text: &str,
        team_plan: &str,
        dry: bool,
    ) -> Result<WasmDuo, JsError> {
        let rules: play::duo::Rules = parsed("rules", rules_json)?;
        let s: play::duo::Settings = parsed("settings", settings_json)?;
        play::duo::Duo::new(&rules, &s, lesson_text, team_plan, dry)
            .map(|inner| WasmDuo { inner })
            .map_err(|e| JsError::new(&e))
    }

    #[wasm_bindgen(js_name = withPlans)]
    pub fn with_plans(
        rules_json: &str,
        settings_json: &str,
        lesson_text: &str,
        plans_json: &str,
        dry: bool,
    ) -> Result<WasmDuo, JsError> {
        let rules: play::duo::Rules = parsed("rules", rules_json)?;
        let s: play::duo::Settings = parsed("settings", settings_json)?;
        let plans: [String; play::SEATS] = parsed("plans", plans_json)?;
        play::duo::Duo::with_plans(&rules, &s, lesson_text, [&plans[0], &plans[1]], dry)
            .map(|inner| WasmDuo { inner })
            .map_err(|e| JsError::new(&e))
    }

    pub fn next(&mut self, input_json: &str) -> Result<String, JsError> {
        let input: play::duo::Input = parsed("input", input_json)?;
        self.inner
            .next(input)
            .map(|n| json(&n))
            .map_err(|e| JsError::new(&e))
    }

    pub fn stats(&self) -> String {
        json(&self.inner.stats())
    }
}

/// One model seat beside a human (family 7): `decide(view, note)` →
/// `{"plan":[…]}` | `{"ask":{"system","user"}}` | `{"spent":true}`; `answer(text)` → the
/// plan as JSON, or `null`.
#[wasm_bindgen]
pub struct WasmSeat {
    inner: play::duo::Seat,
}

#[wasm_bindgen]
impl WasmSeat {
    #[wasm_bindgen(constructor)]
    pub fn new(
        rules_json: &str,
        settings_json: &str,
        lesson_text: &str,
        team_plan: &str,
        seat: usize,
        dry: bool,
    ) -> Result<WasmSeat, JsError> {
        let rules: play::duo::Rules = parsed("rules", rules_json)?;
        let s: play::duo::Settings = parsed("settings", settings_json)?;
        s.check().map_err(|e| JsError::new(&e))?;
        Ok(WasmSeat {
            inner: play::duo::Seat::new(&rules, &s, lesson_text, team_plan, seat, dry),
        })
    }

    pub fn decide(&mut self, view_json: &str, note: Option<String>) -> Result<String, JsError> {
        let view: play::SeatView = parsed("view", view_json)?;
        Ok(match self.inner.decide(&view, note.as_deref()) {
            play::duo::Decision::Plan(p) => json(&serde_json::json!({ "plan": p })),
            play::duo::Decision::Ask(user) => {
                json(&serde_json::json!({ "ask": { "system": self.inner.system(), "user": user } }))
            }
            play::duo::Decision::Spent => r#"{"spent":true}"#.to_string(),
        })
    }

    pub fn answer(&mut self, text: &str) -> String {
        json(&self.inner.answer(text))
    }
}

/// The team plan's prompt `{system, user}` — written from the rules alone.
#[wasm_bindgen]
pub fn team_plan_prompt(
    rules_json: &str,
    settings_json: &str,
    lesson_text: &str,
) -> Result<String, JsError> {
    let rules: play::duo::Rules = parsed("rules", rules_json)?;
    let s: play::duo::Settings = parsed("settings", settings_json)?;
    Ok(json(&play::duo::team_plan_prompt(&rules, &s, lesson_text)))
}

#[wasm_bindgen]
pub fn own_plan_prompt(
    rules_json: &str,
    settings_json: &str,
    lesson_text: &str,
    seat: usize,
) -> Result<String, JsError> {
    let rules: play::duo::Rules = parsed("rules", rules_json)?;
    let s: play::duo::Settings = parsed("settings", settings_json)?;
    Ok(json(&play::duo::own_plan_prompt(
        &rules,
        &s,
        lesson_text,
        seat,
    )))
}
