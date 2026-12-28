//! Opt-in JSON recording for post-mortem replay.

use serde_json::json;

use super::Gatherelay;

/// Serialize the current state as one replay frame.
pub fn frame(env: &Gatherelay) -> serde_json::Value {
    let config = &env.config;
    let state = env.state();
    let stats = env.stats();

    json!({
        "step": state.step,
        "agents": (0..config.n_agents).map(|id| {
            let cell = state.positions[id] as usize;
            json!({
                "id": id,
                "x": cell % config.width,
                "y": cell / config.width,
                "basket": state.carried[id].map(|b| json!({
                    "fruits": env.basket_fruits(&b),
                    "distance": b.d,
                    "from_far": b.from_far,
                })),
            })
        }).collect::<Vec<_>>(),
        "ground_baskets": state.ground_baskets.iter().enumerate()
            .filter_map(|(cell, b)| b.map(|b| json!({
                "x": cell % config.width,
                "y": cell / config.width,
                "fruits": b.fruits,
                "from_far": b.from_far,
            })))
            .collect::<Vec<_>>(),
        "markers": state.markers.iter().enumerate()
            .filter(|&(_cell, &m)| m).map(|(cell, &_m)| json!({
                "x": cell % config.width,
                "y": cell / config.width,
            }))
            .collect::<Vec<_>>(),
        "trees": {
            "near": {
                "x": state.near_tree as usize % config.width,
                "y": state.near_tree as usize / config.width,
                "has_fruit": state.tree_fruits[0],
            },
            "far": {
                "x": state.far_tree as usize % config.width,
                "y": state.far_tree as usize / config.width,
                "has_fruit": state.tree_fruits[1],
            },
        },
        "banked": { "near": stats.banked_near, "far": stats.banked_far, "far_relayed": stats.banked_far_relayed },
        "relays": stats.relays,
    })
}

/// Header frame describing the static layout (written once per recording).
///
/// Tree POSITIONS are read from the STATE, not from the config: under
/// `randomize_layout` the episode runs on cells sampled at the same Manhattan
/// distance from camp, so the configured coordinates are not where the trees
/// stand. Taking them from the config made the player draw each tree on its
/// canonical cell while the agents harvested the real one — a row above or
/// below it, since those are the only other cells at that distance. The
/// recorder is called after `reset`, and the layout is frozen for the whole
/// recording, so the state's positions describe the episode exactly.
pub fn header(env: &Gatherelay) -> serde_json::Value {
    let config = &env.config;
    let state = env.state();
    let w = config.width;
    json!({
        "width": config.width,
        "height": config.height,
        "n_agents": config.n_agents,
        "camp": { "x": config.camp.0, "y": config.camp.1 },
        "near_tree": {
            "x": state.near_tree as usize % w,
            "y": state.near_tree as usize / w,
            "value": config.near_value,
        },
        "far_tree": {
            "x": state.far_tree as usize % w,
            "y": state.far_tree as usize / w,
            "value": config.far_value,
        },
        "max_steps": config.max_steps,
    })
}
