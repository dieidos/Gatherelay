//! Reward distribution modes and the centralized-critic state flow.

use super::Gatherelay;
use crate::multi_agent::AgentId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoopMode {
    /// Strict team reward: every deposit is credited identically to all
    /// agents, whoever banked it (credit-assignment by construction).
    TeamReward,
    /// Individual (selfish) reward, but agents can leave markers ("cries")
    /// readable by the others — opportunistic cooperation.
    SharedMemory,
}

/// Credit `value` (a camp deposit by `depositor`) according to the mode.
pub fn distribute(mode: CoopMode, value: f64, depositor: AgentId, rewards: &mut [f64]) {
    match mode {
        CoopMode::TeamReward => {
            for r in rewards.iter_mut() {
                *r += value;
            }
        }
        CoopMode::SharedMemory => {
            rewards[depositor] += value;
        }
    }
}

/// Centralized flow (CTDE "coach"): the whole state flattened to `Vec<f32>`.
/// Layout (fixed length for a given config):
/// `[per agent: x/w, y/h, carrying, fruits/255, d/max] ++
///  [per cell: basket fruits/255, marker, ground fruits/255] ++
///  [near x/w, y/h, far x/w, y/h] ++
///  [near_has_fruit, far_has_fruit, step/max_steps]`
/// Tree coordinates are included because `randomize_layout` makes them
/// per-episode information the critic must see.
pub fn global_state(env: &Gatherelay) -> Vec<f32> {
    let config = &env.config;
    let state = env.state();
    let w = config.width as f32;
    let h = config.height as f32;
    let max_d = f32::from(config.max_fatigue().max(1));
    let n_cells = config.width * config.height;

    let mut v = Vec::with_capacity(config.n_agents * 5 + n_cells * 3 + 3);

    for id in 0..config.n_agents {
        let cell = state.positions[id];
        let x = (cell as usize % config.width) as f32;
        let y = (cell as usize / config.width) as f32;
        v.push(x / w);
        v.push(y / h);
        match state.carried[id] {
            Some(b) => {
                v.push(1.0);
                v.push(f32::from(env.basket_fruits(&b)) / 255.0);
                v.push(f32::from(b.d) / max_d);
            }
            None => {
                v.push(0.0);
                v.push(0.0);
                v.push(0.0);
            }
        }
    }

    for cell in 0..n_cells {
        v.push(state.ground_baskets[cell].map_or(0.0, |b| f32::from(b.fruits) / 255.0));
        v.push(if state.markers[cell] { 1.0 } else { 0.0 });
    }

    for tree in [state.near_tree, state.far_tree] {
        v.push((tree as usize % config.width) as f32 / w);
        v.push((tree as usize / config.width) as f32 / h);
    }
    v.push(if state.tree_fruits[0] { 1.0 } else { 0.0 });
    v.push(if state.tree_fruits[1] { 1.0 } else { 0.0 });
    v.push(f32::from(state.step) / f32::from(config.max_steps.max(1)));
    v
}
