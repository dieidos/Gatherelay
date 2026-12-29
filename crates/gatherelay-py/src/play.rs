//! The same envelope as `gatherelay-wasm`: every method parses, calls `play`, and returns
//! JSON text that the Python layer turns into dicts. No rule of the game is written here;
//! the cross-language golden (`tests/test_golden.py`) compares this binding's bytes with
//! the native example's and the wasm package's.

use gatherelay::play::{self, Cell, Game as PlayGame, duo};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn cell(id: &str) -> PyResult<Cell> {
    Cell::parse(id).ok_or_else(|| PyValueError::new_err(format!("unknown cell `{id}` (C1 to C5)")))
}

fn json<T: serde::Serialize + ?Sized>(v: &T) -> String {
    serde_json::to_string(v).expect("play's types always serialise")
}

#[pyclass(name = "_Game", module = "gatherelay", unsendable)]
pub struct Game {
    inner: PlayGame,
}

#[pymethods]
impl Game {
    #[new]
    fn new(cell_id: &str, seed: u64) -> PyResult<Self> {
        Ok(Game {
            inner: PlayGame::new(cell(cell_id)?, seed),
        })
    }
    fn cell(&self) -> &'static str {
        self.inner.cell().id()
    }
    fn seed(&self) -> u64 {
        self.inner.seed()
    }
    fn done(&self) -> bool {
        self.inner.done()
    }
    /// `SeatView` JSON; a `Refusal` raises `ValueError` carrying its JSON.
    fn observe(&self, seat: usize) -> PyResult<String> {
        self.inner
            .observe(seat)
            .map(|v| json(&v))
            .map_err(|r| PyValueError::new_err(json(&r)))
    }
    fn observe_both(&self) -> String {
        json(&self.inner.observe_both())
    }
    fn _advance_parallel(&mut self, left: usize, right: usize) {
        self.inner.advance_parallel([left, right]);
    }

    /// 🃏 The tutor's gesture for `seat` on its local view; a `Refusal` raises
    /// `ValueError` carrying its JSON. Asking moves nothing; the caller counts it.
    fn joker(&self, seat: usize) -> PyResult<String> {
        self.inner
            .joker(seat)
            .map_err(|r| PyValueError::new_err(json(&r)))
    }
    /// `{"ok":true,"events":[…]}` or `{"ok":false,"refusal":{…}}` — a refusal is data.
    fn step(&mut self, a0: &str, a1: &str) -> String {
        match self.inner.step([a0, a1]) {
            Ok(e) => format!(r#"{{"ok":true,"events":{}}}"#, json(&e)),
            Err(r) => format!(r#"{{"ok":false,"refusal":{}}}"#, json(&r)),
        }
    }
    fn run_plans(&mut self, plans_json: &str) -> PyResult<String> {
        let plans: [Vec<String>; 2] = serde_json::from_str(plans_json)
            .map_err(|e| PyValueError::new_err(format!("plans must be [[...],[...]]: {e}")))?;
        Ok(json(&self.inner.run_plans([&plans[0], &plans[1]])))
    }
    fn score(&self) -> String {
        json(&self.inner.score())
    }
    fn replay(&self) -> String {
        json(&self.inner.replay())
    }
}

#[pyfunction]
fn draw_nonce(entropy: u64, cell_id: &str) -> PyResult<u64> {
    play::draw_nonce(entropy, cell(cell_id)?).map_err(|r| PyValueError::new_err(json(&r)))
}

#[pyfunction]
fn rates(score_json: &str) -> PyResult<(Option<f64>, Option<f64>)> {
    let s: play::Score =
        serde_json::from_str(score_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(s.rates())
}

/// The verdict at its one site: near banked AND far banked through a relay.
#[pyfunction]
fn verdict(near: u32, far_relayed: u32) -> bool {
    play::verdict(near, far_relayed)
}

/// `helped` / `unchanged` / `hurt` — a taught game read against its witness, at its one site.
#[pyfunction]
fn teaching_reading(witness_verdict: bool, taught_verdict: bool) -> String {
    let r = play::teaching_reading(witness_verdict, taught_verdict);
    serde_json::to_value(r)
        .expect("a Reading serialises")
        .as_str()
        .expect("a unit variant")
        .to_owned()
}

#[pyfunction]
fn cells() -> String {
    json(&Cell::ALL.iter().map(|c| serde_json::json!({"id": c.id(), "name": c.name(), "seed_draws_world": c.seed_draws_world()})).collect::<Vec<_>>())
}

#[pyfunction]
fn versions() -> String {
    json(&serde_json::json!({
        "semantics": gatherelay::SEMANTICS,
        "agent_protocol": gatherelay::agent_protocol::AGENT_PROTOCOL,
        "crate": env!("CARGO_PKG_VERSION"),
        "plan_max": play::PLAN_MAX,
        "canonical_seeds": play::CANONICAL_SEEDS,
        "actions": gatherelay::agent_protocol::ACTION_NAMES,
    }))
}

fn parsed<T: serde::de::DeserializeOwned>(what: &str, s: &str) -> PyResult<T> {
    serde_json::from_str(s).map_err(|e| PyValueError::new_err(format!("{what}: {e}")))
}

#[pyfunction]
#[pyo3(signature = (game, rules_json, settings_json, lesson_text, team_plan, dry, ask, record, log, seat_plans=None))]
#[allow(clippy::too_many_arguments)]
fn play_duo(
    mut game: PyRefMut<'_, Game>,
    rules_json: &str,
    settings_json: &str,
    lesson_text: &str,
    team_plan: &str,
    dry: bool,
    ask: Bound<'_, PyAny>,
    record: Bound<'_, PyAny>,
    log: Bound<'_, PyAny>,
    seat_plans: Option<(String, String)>,
) -> PyResult<String> {
    let rules: duo::Rules = parsed("rules", rules_json)?;
    let s: duo::Settings = parsed("settings", settings_json)?;
    let failed: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    // Every seat of one decision at once: Python asks them together, as the page does.
    let ask_model = |asks: &[duo::Ask]| {
        if failed.borrow().is_some() {
            return Err("stopped".into());
        }
        let batch: Vec<(usize, &str, &str)> = asks
            .iter()
            .map(|a| (a.seat, a.system.as_str(), a.user.as_str()))
            .collect();
        match ask.call1((batch,)).and_then(|t| t.extract::<Vec<String>>()) {
            Ok(t) => Ok(t),
            Err(e) => {
                *failed.borrow_mut() = Some(e);
                Err("the model's call raised".into())
            }
        }
    };
    let record_series = |plans: &[Vec<String>; 2], outcome: &play::PlanOutcome| {
        if failed.borrow().is_none()
            && let Err(e) = record.call1((json(plans), json(outcome)))
        {
            *failed.borrow_mut() = Some(e);
        }
    };
    let log_line = |line: &str| {
        if failed.borrow().is_none()
            && let Err(e) = log.call1((line,))
        {
            *failed.borrow_mut() = Some(e);
        }
    };
    let out = match &seat_plans {
        Some((p0, p1)) => duo::play_local_with_plans_together(
            &mut game.inner,
            &rules,
            &s,
            lesson_text,
            [p0.as_str(), p1.as_str()],
            dry,
            ask_model,
            record_series,
            log_line,
        ),
        None => duo::play_local_together(
            &mut game.inner,
            &rules,
            &s,
            lesson_text,
            team_plan,
            dry,
            ask_model,
            record_series,
            log_line,
        ),
    };
    if let Some(e) = failed.into_inner() {
        return Err(e);
    }
    out.map(|o| json(&o)).map_err(PyValueError::new_err)
}

/// The team plan's prompt `{system, user}` as JSON — written from the rules alone.
#[pyfunction]
fn team_plan_prompt(rules_json: &str, settings_json: &str, lesson_text: &str) -> PyResult<String> {
    let rules: duo::Rules = parsed("rules", rules_json)?;
    let s: duo::Settings = parsed("settings", settings_json)?;
    Ok(json(&duo::team_plan_prompt(&rules, &s, lesson_text)))
}

#[pyfunction]
fn own_plan_prompt(
    rules_json: &str,
    settings_json: &str,
    lesson_text: &str,
    seat: usize,
) -> PyResult<String> {
    let rules: duo::Rules = parsed("rules", rules_json)?;
    let s: duo::Settings = parsed("settings", settings_json)?;
    Ok(json(&duo::own_plan_prompt(&rules, &s, lesson_text, seat)))
}

/// Checks declared settings against the harness's bounds; raises `ValueError` with the reason.
#[pyfunction]
fn check_settings(settings_json: &str) -> PyResult<()> {
    let s: duo::Settings = parsed("settings", settings_json)?;
    s.check().map_err(PyValueError::new_err)
}

/// One model seat beside a human (family 7): `decide(view_json, note)` →
/// `{"plan":[…]}` | `{"ask":{"system","user"}}` | `{"spent":true}`; `answer(text)` →
/// the plan as JSON, or `null`.
#[pyclass(name = "_Seat", module = "gatherelay", unsendable)]
pub struct Seat {
    inner: duo::Seat,
}

#[pymethods]
impl Seat {
    #[new]
    #[pyo3(signature = (rules_json, settings_json, lesson_text, team_plan, seat, dry))]
    fn new(
        rules_json: &str,
        settings_json: &str,
        lesson_text: &str,
        team_plan: &str,
        seat: usize,
        dry: bool,
    ) -> PyResult<Self> {
        let rules: duo::Rules = parsed("rules", rules_json)?;
        let s: duo::Settings = parsed("settings", settings_json)?;
        s.check().map_err(PyValueError::new_err)?;
        Ok(Seat {
            inner: duo::Seat::new(&rules, &s, lesson_text, team_plan, seat, dry),
        })
    }

    #[pyo3(signature = (view_json, note=None))]
    fn decide(&mut self, view_json: &str, note: Option<&str>) -> PyResult<String> {
        let view: play::SeatView = parsed("view", view_json)?;
        Ok(match self.inner.decide(&view, note) {
            duo::Decision::Plan(p) => json(&serde_json::json!({ "plan": p })),
            duo::Decision::Ask(user) => {
                json(&serde_json::json!({ "ask": { "system": self.inner.system(), "user": user } }))
            }
            duo::Decision::Spent => r#"{"spent":true}"#.to_string(),
        })
    }

    fn answer(&mut self, text: &str) -> String {
        json(&self.inner.answer(text))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Game>()?;
    m.add_class::<Seat>()?;
    m.add_function(wrap_pyfunction!(play_duo, m)?)?;
    m.add_function(wrap_pyfunction!(team_plan_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(own_plan_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(check_settings, m)?)?;
    m.add_function(wrap_pyfunction!(draw_nonce, m)?)?;
    m.add_function(wrap_pyfunction!(rates, m)?)?;
    m.add_function(wrap_pyfunction!(teaching_reading, m)?)?;
    m.add_function(wrap_pyfunction!(verdict, m)?)?;
    m.add_function(wrap_pyfunction!(cells, m)?)?;
    m.add_function(wrap_pyfunction!(versions, m)?)?;
    Ok(())
}
