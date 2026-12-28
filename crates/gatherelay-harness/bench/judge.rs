//! The per-ARM judge (`tests/judge.rs`) confronts isolated figures: `far` on one
//! model, one cell, one seed. This one confronts the **matrix** — the form this
//! bench publishes its results in: *a cell is WON by a majority of seeds.*
//!
//! **5 judgeable models × 5 cells × 5 seeds = 125 arms.** The repository's
//! yardstick: `gate_c1_mappo_regime` — 5 seeds, ONE cell, ONE model — costs
//! **60 minutes**. This judge therefore counts in **hours**, which is why its job
//! is `workflow_dispatch` and never `push`.

use super::cells::ALL_CELLS;
use super::config::BenchConfig;
use super::models::{ALL_MODELS, Model};

/// What the judge found, when it has nothing to object to.
#[derive(Debug)]
pub struct Finding {
    /// Cells confronted and in agreement.
    pub agreements: usize,
    /// Cells declared `?` — a HOLE, never a failure.
    pub holes: usize,
    /// Arms actually replayed.
    pub arms: usize,
}

/// A disagreement between the announcement and the recomputation, named on both
/// sides.
#[derive(Debug)]
pub struct Mismatch {
    pub model: &'static str,
    pub cell: &'static str,
    pub announced: bool,
    pub measured: bool,
    /// Wins over the campaign's seeds.
    pub wins: usize,
    pub seeds: usize,
}

impl std::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} × {}: announced {}, recomputed {} ({}/{} seeds)",
            self.model,
            self.cell,
            if self.announced { "WON" } else { "lost" },
            if self.measured { "WON" } else { "lost" },
            self.wins,
            self.seeds
        )
    }
}

/// Why the judge could not judge.
#[derive(Debug)]
pub enum Refusal {
    /// The announcement file does not exist — nothing to judge.
    NothingToJudge,
    /// It exists and does not parse. **Never ignored**: `target.tsv` spent its
    /// infancy being refused in silence, and nobody knew.
    Unreadable(String),
    /// *An arm you cannot verify and skip leaves the announcement on file with
    /// nothing saying it was never confronted.*
    RireNotJudgeable,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NothingToJudge => write!(f, "no announced matrix — nothing to recompute"),
            Self::Unreadable(e) => write!(f, "announced matrix UNREADABLE: {e}"),
            Self::RireNotJudgeable => write!(
                f,
                "the matrix announces a `risen-learning` row: this repository does not contain the \
                 engine's learner (D-10) and cannot recompute it. Put `?` across the whole \
                 row — a DECLARED hole — or have that model judged by the repository that \
                 owns it"
            ),
        }
    }
}

/// `announced` is a file from `bench/targets/`, shaped like `target.tsv`: one row
/// per model of `ALL_MODELS`, one column per cell, `1` / `0` / `?`.
///
/// Returns `Ok` when everything agrees, `Err` with **all** mismatches otherwise —
/// *we do not stop at the first: a judge returning a single mismatch makes the
/// campaign be re-run as many times as there are mismatches.*
pub fn judge_matrix(announced: &str) -> Result<Result<Finding, Vec<Mismatch>>, Refusal> {
    let matrix = match super::targets::TargetMatrix::load(announced) {
        None => return Err(Refusal::NothingToJudge),
        Some(Err(e)) => return Err(Refusal::Unreadable(e)),
        Some(Ok(m)) => m,
    };

    if let Some(mi) = ALL_MODELS.iter().position(|m| *m == Model::RisenLearning)
        && (0..ALL_CELLS.len()).any(|ci| matrix.is_announced(mi, ci))
    {
        return Err(Refusal::RireNotJudgeable);
    }

    let config = BenchConfig::campaign();
    let threshold = config.majority();
    let seeds = config.seeds.clone();

    let mut mismatches: Vec<Mismatch> = Vec::new();
    let mut agreements = 0usize;
    let mut holes = 0usize;
    let mut arms = 0usize;

    for (mi, &model) in ALL_MODELS.iter().enumerate() {
        if model == Model::RisenLearning {
            continue; // rejected above if announced; otherwise nothing to judge
        }
        for (ci, &cell) in ALL_CELLS.iter().enumerate() {
            let Some(announced_won) = matrix.announces(mi, ci) else {
                // `?` — a DECLARED HOLE. It is counted apart and never reads as a
                // missed prediction.
                holes += 1;
                continue;
            };

            let mut wins = 0usize;
            for &seed in &seeds {
                let reading = super::run_arm(model, cell, seed);
                arms += 1;
                if reading.contains("\"win\":true") {
                    wins += 1;
                }
            }
            let measured_won = wins >= threshold;

            if measured_won == announced_won {
                agreements += 1;
            } else {
                mismatches.push(Mismatch {
                    model: model.slug(),
                    cell: cell.name(),
                    announced: announced_won,
                    measured: measured_won,
                    wins,
                    seeds: seeds.len(),
                });
            }
        }
    }

    if mismatches.is_empty() {
        Ok(Ok(Finding {
            agreements,
            holes,
            arms,
        }))
    } else {
        Ok(Err(mismatches))
    }
}
