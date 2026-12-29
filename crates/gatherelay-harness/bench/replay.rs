//! Replay recording — writing an episode to disk for the viewer.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use gatherelay::envs::gatherelay::Gatherelay;
use gatherelay::envs::gatherelay::record;
use gatherelay::multi_agent::MultiAgentEnv;
use gatherelay_learners::policies::mappo::MappoStrongTeam;

use super::{Cell, Model, REPLAY_DIR};
use crate::iql::IqlTeam;

// ── Where the replays go ───────────────────────────────────────────────────

/// The one place a caller may redirect the replay directory — set once, read by
/// every recorder in this process.
///
/// A `OnceLock`, not an environment variable: an env var is read at a distance
/// and can be set by anyone; this is set by the binary that runs, once, and a
/// second call is refused rather than silently rerouting the files already
/// written.
static REPLAY_DIR_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

/// Redirect every replay this process writes to `dir`. Refused (returns the
/// directory already in force) if it was set once before.
pub fn set_replay_dir(dir: impl Into<PathBuf>) -> Result<(), PathBuf> {
    REPLAY_DIR_OVERRIDE
        .set(dir.into())
        .map_err(|_| REPLAY_DIR_OVERRIDE.get().cloned().unwrap_or_default())
}

/// The directory replays are written to and announced from — the override if
/// one was set, else [`REPLAY_DIR`].
pub(crate) fn replay_dir() -> PathBuf {
    REPLAY_DIR_OVERRIDE
        .get()
        .cloned()
        .unwrap_or_else(|| PathBuf::from(REPLAY_DIR))
}

// ── Replay recording ───────────────────────────────────────────────────────

pub(crate) fn record_greedy_iql(
    team: &mut IqlTeam,
    env: &mut Gatherelay,
    _exam_seed: u64,
) -> Vec<serde_json::Value> {
    let n = env.n_agents();

    let mut best_frames = Vec::new();

    let mut best_score = -1i64;

    let saved_randomize = env.config.randomize_layout;

    for _ in 0..16 {
        // Sample a layout (random or canonical depending on cell type).
        env.config.randomize_layout = saved_randomize;
        env.reset(None);
        // Freeze the sampled layout for deterministic step-by-step replay.
        env.config.randomize_layout = false;

        let mut frames = vec![record::header(env)];

        frames.push(env.record_frame());

        while !env.terminated() && !env.truncated() {
            let mut provenance: Vec<bool> = Vec::with_capacity(n);
            let actions = (0..n)
                .map(|id| {
                    let a = team.greedy_from_env(env, id);
                    // The frame carries ONE flag because the aura draws one thing:
                    // *the teacher's hand passed through this decision*. Which
                    // channel it passed by is the arm's business, and the arm says
                    // it — the file name carries the assist's slug, and
                    // `TaughtReport` prints both counts with their denominator.
                    provenance.push(
                        team.last_decision_was_unearned(id) || team.last_decision_was_consulted(id),
                    );
                    (id, a)
                })
                .collect();

            env.step(&actions);

            let mut frame = env.record_frame();
            // Enrich agents with `consulted` — whether this decision stood on
            // knowledge the student did not reach alone: a key a lesson wrote and
            // its experience never reached, OR a key a master answered on. False
            // for native arms (no Taught wrapper).
            if let Some(agents) = frame.get_mut("agents").and_then(|v| v.as_array_mut()) {
                for (k, agent) in agents.iter_mut().enumerate() {
                    if k < provenance.len() {
                        agent["consulted"] = serde_json::json!(provenance[k]);
                    }
                }
            }
            frames.push(frame);
        }

        let last = frames.last().cloned().unwrap_or(serde_json::Value::Null);

        let far = last["banked"]["far"].as_i64().unwrap_or(0);

        let near = last["banked"]["near"].as_i64().unwrap_or(0);

        let relayed = last["banked"]["far_relayed"].as_i64().unwrap_or(0);

        // Prefer relayed far over non-relayed far for the replay selection.
        let score = relayed * 1_000_000 + far * 1000 + near;

        if score > best_score {
            best_score = score;

            best_frames = frames;
        }
    }

    env.config.randomize_layout = saved_randomize;

    best_frames
}

pub(crate) fn record_greedy_mappo(
    team: &mut MappoStrongTeam,
    env: &mut Gatherelay,
    exam_seed: u64,
) -> Vec<serde_json::Value> {
    record_greedy_mappo_with(team, env, exam_seed, None)
}

pub(crate) fn record_greedy_mappo_with(
    team: &mut MappoStrongTeam,
    env: &mut Gatherelay,
    _exam_seed: u64,
    mut hook: Option<gatherelay_learners::policies::mappo::AskHook<'_>>,
) -> Vec<serde_json::Value> {
    let n = env.n_agents();

    let mut best_frames = Vec::new();

    let mut best_score = -1i64;

    // For Generalization cells, sample a random layout so MAPPO's feedforward
    // policy faces the same conditions as the exam. For Classic cells, the
    // canonical layout is used.
    let saved_randomize = env.config.randomize_layout;

    for _ in 0..16 {
        env.config.randomize_layout = saved_randomize;
        env.reset(None);
        env.config.randomize_layout = false;

        let mut frames = vec![record::header(env)];

        frames.push(env.record_frame());

        while !env.terminated() && !env.truncated() {
            let actions = (0..n)
                .map(|id| {
                    let a = match hook.as_deref_mut() {
                        None => team.greedy_action(env, id),
                        Some(h) => team.greedy_action_regarded(env, id, h),
                    };
                    (id, a)
                })
                .collect();

            env.step(&actions);

            frames.push(env.record_frame());
        }

        let last = frames.last().cloned().unwrap_or(serde_json::Value::Null);

        let far = last["banked"]["far"].as_i64().unwrap_or(0);

        let near = last["banked"]["near"].as_i64().unwrap_or(0);

        let relayed = last["banked"]["far_relayed"].as_i64().unwrap_or(0);

        let score = relayed * 1_000_000 + far * 1000 + near;

        if score > best_score {
            best_score = score;

            best_frames = frames;
        }
    }

    env.config.randomize_layout = saved_randomize;

    best_frames
}

pub(crate) fn save_replay(
    model: Model,
    cell: Cell,
    seed: u64,
    frames: &[serde_json::Value],
    suffix: Option<&str>,
) {
    let dir: PathBuf = replay_dir();
    let dir: &Path = &dir;

    let _ = fs::create_dir_all(dir);

    let fname = match suffix {
        Some(s) => format!(
            "{}_{}_{}_{}.json",
            model.slug(),
            cell.preset_slug(),
            cell.scenario_slug(),
            s
        ),
        None => format!(
            "{}_{}_{}.json",
            model.slug(),
            cell.preset_slug(),
            cell.scenario_slug()
        ),
    };

    let path = dir.join(&fname);

    let mut frames = frames.to_vec();
    if let Some(header) = frames.first_mut() {
        header["seed"] = serde_json::json!(seed);
    }
    stamp_verdict(&mut frames);

    let json = serde_json::to_string(&serde_json::Value::Array(frames)).unwrap_or_default();

    let _ = fs::write(&path, json.as_bytes());

    eprintln!("  replay: {} (seed {seed})", path.display());
}

fn stamp_verdict(frames: &mut [serde_json::Value]) {
    let n = |v: &serde_json::Value| v.as_u64().unwrap_or(0) as u32;
    let last = frames.last().cloned().unwrap_or(serde_json::Value::Null);
    let Some(header) = frames.first_mut() else {
        return;
    };
    let (near, far_relayed) = match header.get("exam") {
        Some(ex) => (n(&ex["near"]), n(&ex["far_relayed"])),
        None => (
            n(&last["banked"]["near"]),
            n(&last["banked"]["far_relayed"]),
        ),
    };
    header["verdict"] = serde_json::json!(gatherelay::play::verdict(near, far_relayed));
}

#[cfg(test)]
mod verdict_tests {
    use super::stamp_verdict;
    use serde_json::json;

    #[test]
    fn the_gallery_film_carries_play_s_verdict_on_what_its_banner_shows() {
        let far_alone = json!({"banked": {"near": 0, "far": 40, "far_relayed": 0}});
        let mut f = vec![json!({"cell": "C1"}), far_alone.clone()];
        stamp_verdict(&mut f);
        assert_eq!(f[0]["verdict"], false, "far fruit alone is not a win");
        let both = json!({"banked": {"near": 3, "far": 40, "far_relayed": 12}});
        let mut f = vec![json!({}), both];
        stamp_verdict(&mut f);
        assert_eq!(f[0]["verdict"], true);
        let mut f = vec![
            json!({"exam": {"near": 0, "far": 0, "far_relayed": 0}}),
            json!({"banked": {"near": 3, "far": 4, "far_relayed": 4}}),
        ];
        stamp_verdict(&mut f);
        assert_eq!(
            f[0]["verdict"], false,
            "the exam is judged, never the film's episode"
        );
    }
}
