//! ASCII rendering of an episode — the terminal view of a greedy exam.
//!
//! Strictly a spectator: nothing here is called on the training path, and
//! `--trace` is the only way in. Split out of `cooperation.rs` because it is
//! the one part of the bench that has nothing to do with measuring.

use gatherelay::envs::gatherelay::{Gatherelay, GatherelayConfig};
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay_learners::policies::mappo::MappoStrongTeam;
use std::thread;
use std::time::Duration;

use crate::iql::IqlTeam;

// ── ASCII trace ────────────────────────────────────────────────────────────

pub(crate) fn cell_to_xy(config: &GatherelayConfig, cell: u16) -> (usize, usize) {
    let idx = cell as usize;

    (idx % config.width, idx / config.width)
}

pub(crate) fn render_grid(env: &Gatherelay, config: &GatherelayConfig) -> String {
    let state = env.state();

    let w = config.width;

    let h = config.height;

    let (camp_x, camp_y) = config.camp;

    let (near_x, near_y) = cell_to_xy(config, state.near_tree);

    let (far_x, far_y) = cell_to_xy(config, state.far_tree);

    let mut agent_at = std::collections::HashMap::new();

    for (i, &pos) in state.positions.iter().enumerate() {
        agent_at.insert(cell_to_xy(config, pos), i);
    }

    let mut basket_at = std::collections::HashSet::new();

    for (cell_idx, gb) in state.ground_baskets.iter().enumerate() {
        if gb.is_some() {
            basket_at.insert((cell_idx % w, cell_idx / w));
        }
    }

    let mut out = String::new();

    out.push_str(&format!("  +{}+\n", "-".repeat(w * 2 + 1)));

    for row in 0..h {
        out.push_str("  |");

        for col in 0..w {
            let (x, y) = (col, row);

            let display = if let Some(&id) = agent_at.get(&(x, y)) {
                if id == 0 { "1" } else { "2" }
            } else if (x, y) == (camp_x, camp_y) {
                "C"
            } else if (x, y) == (near_x, near_y) {
                if state.tree_fruits[0] { "n" } else { "." }
            } else if (x, y) == (far_x, far_y) {
                if state.tree_fruits[1] { "F" } else { "." }
            } else if basket_at.contains(&(x, y)) {
                "B"
            } else {
                "."
            };

            out.push_str(&format!(" {}", display));
        }

        out.push_str(" |\n");
    }

    out.push_str(&format!("  +{}+\n", "-".repeat(w * 2 + 1)));

    let carrying: Vec<String> = state
        .carried
        .iter()
        .enumerate()
        .map(|(i, c)| match c {
            Some(cb) => format!("A{}:carry(far={},d={})", i, cb.from_far, cb.d),

            None => format!("A{}:empty", i),
        })
        .collect();

    out.push_str(&format!(
        "  t{} | {} | near={} far={}\n",
        state.step,
        carrying.join("  "),
        state.tree_fruits[0],
        state.tree_fruits[1]
    ));

    out
}

pub(crate) fn trace_episode_iql(
    team: &mut IqlTeam,
    env: &mut Gatherelay,
    config: &GatherelayConfig,
) {
    env.reset(None);

    print!("\x1b[2J\x1b[H");

    print!("{}", render_grid(env, config));

    use std::io::Write;

    std::io::stdout().flush().unwrap();

    thread::sleep(Duration::from_millis(80));

    let n = env.n_agents();

    while !env.terminated() && !env.truncated() {
        let actions = (0..n)
            .map(|id| (id, team.greedy_from_env(env, id)))
            .collect();

        env.step(&actions);

        print!("\x1b[2J\x1b[H");

        print!("{}", render_grid(env, config));

        std::io::stdout().flush().unwrap();

        thread::sleep(Duration::from_millis(80));
    }
}

pub(crate) fn trace_episode_mappo(
    team: &mut MappoStrongTeam,
    env: &mut Gatherelay,
    config: &GatherelayConfig,
) {
    env.reset(None);

    print!("\x1b[2J\x1b[H");

    print!("{}", render_grid(env, config));

    use std::io::Write;

    std::io::stdout().flush().unwrap();

    thread::sleep(Duration::from_millis(80));

    let n = env.n_agents();

    while !env.terminated() && !env.truncated() {
        let actions = (0..n).map(|id| (id, team.greedy_action(env, id))).collect();

        env.step(&actions);

        print!("\x1b[2J\x1b[H");

        print!("{}", render_grid(env, config));

        std::io::stdout().flush().unwrap();

        thread::sleep(Duration::from_millis(80));
    }
}
