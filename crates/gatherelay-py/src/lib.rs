//! That is the same arbitration this corpus already made for MCP — per-decision
//! refused at ~2.7 M calls, per-run accepted at ~25. **The granularity that saved
//! the MCP saves the binding.**
//!
//! | Decision | Why |
//! |---|---|
//! | **the Parallel API, never AEC** | AEC crosses once **per agent per tick**; Parallel crosses once **per tick**, with a dict of actions |
//! | [`VecGatherelay`] on top | EnvPool's shape — C++ worlds behind a Python API, stepped in BATCHES: 1 M Atari frames/s on 256 cores, ×14.9 against `gym.vector_env`. The factor is taken here, not in the bridge |
//!
//! `observation_space` and `action_space` are built from what the Rust
//! environment declares — [`gatherelay::spaces::Space`] — and handed to
//! `gymnasium.spaces`. **One source, two surfaces.** Redeclaring them here would
//! give two numbers that must agree and nothing making them, which is the
//! defect this repository spends most of its guards on.

mod play;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::HashMap;

use gatherelay::SEMANTICS;
use gatherelay::envs::gatherelay::observation::encode_features;
use gatherelay::envs::gatherelay::{EncodeCtx, Gatherelay, GatherelayConfig, Preset};
use gatherelay::multi_agent::{AgentId, MultiAgentEnv};
use gatherelay::spaces::Space;

/// The agent-name convention PettingZoo expects: `"<role>_<index>"`.
fn agent_name(id: AgentId) -> String {
    format!("gatherer_{id}")
}

/// The inverse. Returns `None` rather than panicking: a name that is not ours is
/// a caller error, and a `KeyError` says so where a panic would abort.
fn agent_id(name: &str) -> Option<AgentId> {
    name.strip_prefix("gatherer_")?.parse().ok()
}

fn preset_from_str(name: &str) -> PyResult<Preset> {
    match name.to_ascii_lowercase().as_str() {
        "tutorial" => Ok(Preset::Tutorial),
        "small" => Ok(Preset::Small),
        "medium" => Ok(Preset::Medium),
        "full" => Ok(Preset::Full),
        "long" => Ok(Preset::Long),
        other => Err(PyValueError::new_err(format!(
            "unknown preset `{other}` — one of: tutorial, small, medium, full, long"
        ))),
    }
}

/// Translate a declared Rust space into the `gymnasium.spaces` object Python
/// tooling expects.
fn to_gym_space(py: Python<'_>, space: &Space) -> PyResult<Py<PyAny>> {
    let spaces = py.import("gymnasium")?.getattr("spaces")?;
    match space {
        Space::Discrete { n } => Ok(spaces.call_method1("Discrete", (*n,))?.unbind()),
        Space::Interval { low, high, dims } => {
            let np = py.import("numpy")?;
            let f32_dtype = np.getattr("float32")?;
            let shape = PyTuple::new(py, dims.iter().copied())?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("low", *low)?;
            kwargs.set_item("high", *high)?;
            kwargs.set_item("shape", shape)?;
            kwargs.set_item("dtype", f32_dtype)?;
            Ok(spaces.call_method("Box", (), Some(&kwargs))?.unbind())
        }
    }
}

#[pyclass(name = "GatherelayParallelEnv", module = "gatherelay")]
pub struct GatherelayParallelEnv {
    env: Gatherelay,
    /// Kept so [`Self::set_max_cycles`] can rebuild the world rather than
    /// count ticks beside it — see that setter.
    config: GatherelayConfig,
    ctx: EncodeCtx,
    /// The agents still playing. PettingZoo requires this to SHRINK as agents
    /// finish, and to be empty once the episode is over.
    live: Vec<String>,
    all: Vec<String>,
    max_cycles: usize,
    started: bool,
    space_cache: HashMap<(AgentId, bool), Py<PyAny>>,
}

impl GatherelayParallelEnv {
    fn obs_dict(
        &self,
        py: Python<'_>,
        obs: &HashMap<AgentId, <Gatherelay as MultiAgentEnv>::Obs>,
    ) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        let mut ids: Vec<&AgentId> = obs.keys().collect();
        ids.sort_unstable();
        for id in ids {
            let features = encode_features(&obs[id], &self.ctx);
            out.set_item(agent_name(*id), features.into_pyarray(py))?;
        }
        Ok(out.unbind())
    }

    /// The translated space for this agent, built once and handed out by
    /// reference — see [`Self::space_cache`].
    fn cached_space(&mut self, py: Python<'_>, id: AgentId, action: bool) -> PyResult<Py<PyAny>> {
        if let Some(cached) = self.space_cache.get(&(id, action)) {
            return Ok(cached.clone_ref(py));
        }
        let declared = if action {
            self.env.action_space(id)
        } else {
            self.env.observation_space(id)
        };
        let built = to_gym_space(py, &declared)?;
        let handed = built.clone_ref(py);
        self.space_cache.insert((id, action), built);
        Ok(handed)
    }

    /// The per-agent `info`, carrying the legal-action mask.
    fn info_dict(&self, py: Python<'_>, ids: &[AgentId]) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        let n = self.env.n_actions();
        for id in ids {
            let mut mask = vec![0i8; n];
            for a in self.env.legal_actions(*id) {
                if a < n {
                    mask[a] = 1;
                }
            }
            let info = PyDict::new(py);
            info.set_item("action_mask", mask.into_pyarray(py))?;
            out.set_item(agent_name(*id), info)?;
        }
        Ok(out.unbind())
    }
}

#[pymethods]
impl GatherelayParallelEnv {
    /// `preset` is one of tutorial, small, medium, full, long. `cell` is a cell of the bench, such as `C1`.
    #[new]
    #[pyo3(signature = (preset = None, max_cycles = None, cell = None))]
    fn new(preset: Option<&str>, max_cycles: Option<usize>, cell: Option<&str>) -> PyResult<Self> {
        let config = match (preset, cell) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("choose `preset` or `cell`, not both"));
            }
            (_, Some(id)) => gatherelay::play::Cell::parse(id)
                .ok_or_else(|| PyValueError::new_err(format!("unknown cell `{id}`")))?
                .config(),
            (preset, None) => GatherelayConfig::preset(preset_from_str(preset.unwrap_or("small"))?),
        };
        let ctx = EncodeCtx::from_config(&config);
        let mut config = config;
        if let Some(m) = max_cycles {
            config.max_steps = m.min(u16::MAX as usize) as u16;
        }
        let declared = config.max_steps as usize;
        let env = Gatherelay::new(config.clone());
        let all: Vec<String> = (0..env.n_agents()).map(agent_name).collect();
        Ok(Self {
            env,
            config,
            ctx,
            live: Vec::new(),
            all,
            max_cycles: declared,
            started: false,
            space_cache: HashMap::new(),
        })
    }

    /// Every agent the environment could ever produce. Immutable.
    #[getter]
    fn possible_agents(&self) -> Vec<String> {
        self.all.clone()
    }

    /// The agents still playing. **Empty once the episode is over** — the
    /// property `parallel_api_test` drives the loop on.
    #[getter]
    fn agents(&self) -> Vec<String> {
        self.live.clone()
    }

    #[getter]
    fn num_agents(&self) -> usize {
        self.live.len()
    }

    #[getter]
    fn max_num_agents(&self) -> usize {
        self.all.len()
    }

    /// PettingZoo reads `metadata["name"]` and `metadata["render_modes"]`.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("render_modes", PyList::new(py, ["ansi"])?)?;
        d.set_item("name", SEMANTICS)?;
        d.set_item("is_parallelizable", true)?;
        Ok(d.unbind())
    }

    /// The world's semantics version — `env.version` in PGX's sense.
    #[getter]
    fn semantics(&self) -> &'static str {
        SEMANTICS
    }

    /// PettingZoo's tooling asks for it; there is no wrapper here.
    #[getter]
    fn unwrapped(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn observation_space(&mut self, py: Python<'_>, agent: &str) -> PyResult<Py<PyAny>> {
        let id = agent_id(agent).ok_or_else(|| PyKeyError::new_err(agent.to_string()))?;
        self.cached_space(py, id, false)
    }

    fn action_space(&mut self, py: Python<'_>, agent: &str) -> PyResult<Py<PyAny>> {
        let id = agent_id(agent).ok_or_else(|| PyKeyError::new_err(agent.to_string()))?;
        self.cached_space(py, id, true)
    }

    #[pyo3(signature = (seed = None, options = None))]
    fn reset(
        &mut self,
        py: Python<'_>,
        seed: Option<u64>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<(Py<PyDict>, Py<PyDict>)> {
        let _ = options;
        let obs = py.detach(|| self.env.reset(seed));
        self.live = self.all.clone();
        self.started = true;
        let ids: Vec<AgentId> = (0..self.env.n_agents()).collect();
        Ok((self.obs_dict(py, &obs)?, self.info_dict(py, &ids)?))
    }

    /// One tick for every live agent, in **one** crossing.
    #[allow(clippy::type_complexity)]
    fn step(
        &mut self,
        py: Python<'_>,
        actions: &Bound<'_, PyDict>,
    ) -> PyResult<(Py<PyDict>, Py<PyDict>, Py<PyDict>, Py<PyDict>, Py<PyDict>)> {
        if !self.started {
            return Err(PyRuntimeError::new_err(
                "`step` before `reset` — the world has no state to advance",
            ));
        }

        if self.live.is_empty() {
            return Ok((
                PyDict::new(py).unbind(),
                PyDict::new(py).unbind(),
                PyDict::new(py).unbind(),
                PyDict::new(py).unbind(),
                PyDict::new(py).unbind(),
            ));
        }

        let mut chosen: HashMap<AgentId, usize> = HashMap::new();
        for (key, value) in actions.iter() {
            let name: String = key.extract()?;
            let id = agent_id(&name).ok_or_else(|| PyKeyError::new_err(name.clone()))?;
            chosen.insert(id, value.extract::<usize>()?);
        }
        // A missing agent defaults to action 0 (up), subject to the normal mask.
        for id in 0..self.env.n_agents() {
            chosen.entry(id).or_insert(0);
        }

        let bundle = py.detach(|| self.env.step(&chosen));

        let ids: Vec<AgentId> = (0..self.env.n_agents()).collect();
        let obs = self.obs_dict(py, &bundle.obs)?;
        let rewards = PyDict::new(py);
        let terminations = PyDict::new(py);
        let truncations = PyDict::new(py);
        for id in &ids {
            rewards.set_item(
                agent_name(*id),
                bundle.rewards.get(id).copied().unwrap_or(0.0),
            )?;
            terminations.set_item(
                agent_name(*id),
                bundle.terminations.get(id).copied().unwrap_or(false),
            )?;
            truncations.set_item(
                agent_name(*id),
                bundle.truncations.get(id).copied().unwrap_or(false),
            )?;
        }
        let infos = self.info_dict(py, &ids)?;

        self.live
            .retain(|name| agent_id(name).is_some_and(|id| !bundle.over(id)));

        Ok((
            obs,
            rewards.unbind(),
            terminations.unbind(),
            truncations.unbind(),
            infos,
        ))
    }

    /// `ansi` only — the native window belongs to the Rust `play` binary, and a
    /// wheel that dragged a windowing stack in would lose the property the
    /// minimal crate exists for.
    fn render(&self) -> String {
        format!(
            "{SEMANTICS} · {} agents · {} actions",
            self.env.n_agents(),
            self.env.n_actions()
        )
    }

    fn close(&mut self) {}

    /// The centralised-critic view. **Actors must never be fed this** — it is
    /// the whole point of the Dec-POMDP the world implements.
    fn state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.env.get_global_state().into_pyarray(py)
    }

    /// The declared episode bound, in ticks.
    #[getter]
    fn max_cycles(&self) -> usize {
        self.max_cycles
    }

    #[setter]
    fn set_max_cycles(&mut self, value: usize) -> PyResult<()> {
        if value == 0 {
            return Err(PyValueError::new_err(
                "a bound of zero is an episode that never runs, not a short one",
            ));
        }
        self.config.max_steps = value.min(u16::MAX as usize) as u16;
        self.max_cycles = self.config.max_steps as usize;
        self.ctx = EncodeCtx::from_config(&self.config);
        self.env = Gatherelay::new(self.config.clone());
        self.started = false;
        // The shape does not depend on the bound, but a cache that outlives the
        // thing it describes is how a stale object survives a rebuild.
        self.space_cache.clear();
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "GatherelayParallelEnv({SEMANTICS}, agents={}, live={})",
            self.all.len(),
            self.live.len()
        )
    }
}

/// The Parallel API above already collapses per-agent crossings into one per
/// tick. This collapses per-WORLD crossings too: a caller steps `n` independent
/// environments with a single numpy buffer of actions and receives one stacked
/// buffer back.
#[pyclass(name = "VecGatherelay", module = "gatherelay")]
pub struct VecGatherelay {
    worlds: Vec<Gatherelay>,
    ctx: EncodeCtx,
    n_agents: usize,
    feature_dim: usize,
}

#[pymethods]
impl VecGatherelay {
    #[new]
    #[pyo3(signature = (n, preset = "small"))]
    fn new(n: usize, preset: &str) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err(
                "a vector of zero worlds measures nothing",
            ));
        }
        let config = GatherelayConfig::preset(preset_from_str(preset)?);
        let ctx = EncodeCtx::from_config(&config);
        let worlds: Vec<Gatherelay> = (0..n).map(|_| Gatherelay::new(config.clone())).collect();
        let n_agents = worlds[0].n_agents();
        let feature_dim = match worlds[0].observation_space(0) {
            Space::Interval { dims, .. } => dims.iter().product(),
            Space::Discrete { .. } => 1,
        };
        Ok(Self {
            worlds,
            ctx,
            n_agents,
            feature_dim,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.worlds.len()
    }

    /// One seed per world, `base_seed + i`.
    fn reset<'py>(&mut self, py: Python<'py>, base_seed: u64) -> Bound<'py, PyArray1<f32>> {
        let ctx = &self.ctx;
        let flat = py.detach(|| {
            let mut flat = Vec::with_capacity(self.worlds.len() * self.n_agents * self.feature_dim);
            for (i, w) in self.worlds.iter_mut().enumerate() {
                let obs = w.reset(Some(base_seed.wrapping_add(i as u64)));
                for id in 0..self.n_agents {
                    flat.extend(encode_features(&obs[&id], ctx));
                }
            }
            flat
        });
        flat.into_pyarray(py)
    }

    /// `actions` is `num_envs * n_agents` indices, world-major. Returns the
    /// stacked observations only. Experimental, without rewards, flags or masks.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let expected = self.worlds.len() * self.n_agents;
        let view = actions.as_array();
        if view.len() != expected {
            return Err(PyValueError::new_err(format!(
                "expected {expected} actions ({} worlds × {} agents), got {}",
                self.worlds.len(),
                self.n_agents,
                view.len()
            )));
        }
        let count = self.worlds[0].n_actions() as i64;
        if view.iter().any(|a| !(0..count).contains(a)) {
            return Err(PyValueError::new_err("action index out of range"));
        }
        let flat_actions: Vec<usize> = view.iter().map(|a| *a as usize).collect();

        let ctx = &self.ctx;
        let n_agents = self.n_agents;
        let flat = py.detach(|| {
            let mut flat = Vec::with_capacity(self.worlds.len() * n_agents * self.feature_dim);
            for (i, w) in self.worlds.iter_mut().enumerate() {
                let chosen: HashMap<AgentId, usize> = (0..n_agents)
                    .map(|id| (id, flat_actions[i * n_agents + id]))
                    .collect();
                let bundle = w.step(&chosen);
                for id in 0..n_agents {
                    flat.extend(encode_features(&bundle.obs[&id], ctx));
                }
            }
            flat
        });
        Ok(flat.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "VecGatherelay(num_envs={}, agents={})",
            self.worlds.len(),
            self.n_agents
        )
    }
}

/// Runs the bench's `cooperation` command in this process. It may exit the process.
#[pyfunction]
fn run_cooperation(args: Vec<String>) {
    gatherelay_harness::cli::run(args);
}

#[pymodule]
fn gatherelay_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GatherelayParallelEnv>()?;
    m.add_class::<VecGatherelay>()?;
    m.add("SEMANTICS", SEMANTICS)?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(run_cooperation, m)?)?;
    play::register(m)?;
    Ok(())
}
