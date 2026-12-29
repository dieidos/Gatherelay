//! The bench's PROTOCOL — every constant that says how the measurement is
//! conducted, and nothing that says what is measured.
//!
//! These lived at the top of `cooperation.rs`, above the types they configure.
//! Gathered here because they are the material of one future object: the spec's
//! `BenchConfig`, whose job is to be PRINTED at the head of every report — *a
//! published number always carries the Regard that produced it.* A `BenchConfig`
//! assembled from constants scattered across a 950-line file would have to
//! reach into that file's private middle; assembled from this one, it reads its
//! own module.

/// Three things already version independently here, and the one that mattered
/// least was the only one anybody could see:
///
/// ```text
/// the package     `version.workspace`      what cargo resolves
/// the WORLD       `Gatherelay-v1`          the rule under which a figure was taken
/// the INSTRUMENT  — nothing, until this —  what MEASURED it
/// ```
///
/// Two versions of the WORLD do not compare, and a directory holding both is
/// refused. Two versions of the INSTRUMENT *do* — comparing them is the only way
/// to see what a change of instrument did. The reader shows them side by side and
/// marks the older one stale.
pub(crate) const BENCH_VERSION: &str = "Gatherelay-Bench-v1";

// ── Tunable constants ──────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BenchConfig {
    /// The seeds this run visits. A cell is won by a MAJORITY of them.
    pub seeds: Vec<u64>,
    /// Greedy exam episodes per arm.
    pub exam: usize,
    /// Whether replays are recorded (the visualisation profile does; a campaign
    /// does not — writing 100 replay files to compare five numbers is waste).
    pub record_replays: bool,
    /// What this profile is FOR, printed with the numbers.
    pub purpose: &'static str,
}

impl BenchConfig {
    /// These are the five seeds of every published figure. They live here now
    /// rather than in a test's argument list, so that the source states what the
    /// campaign is instead of a caller happening to pass it.
    pub fn campaign() -> Self {
        Self {
            seeds: vec![11, 42, 97, 123, 777],
            exam: exam_episodes(),
            record_replays: false,
            purpose: "published campaign — a cell is won by a majority of 5 seeds",
        }
    }

    pub fn extended() -> Self {
        Self {
            seeds: vec![
                11, 42, 97, 123, 777, // the published five, first and unchanged
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
            ],
            exam: exam_episodes(),
            record_replays: false,
            purpose: "extended reading — 15 seeds, BESIDE the campaign; publishes nothing",
        }
    }

    /// Seed 11 is the reference seed for every control run in these two
    /// repositories: *bit-identical or the change is refused.* One seed is the
    /// right number here — a replay is watched, not averaged.
    pub fn viz() -> Self {
        Self {
            seeds: vec![11],
            exam: exam_episodes(),
            record_replays: true,
            purpose: "visualisation — 1 seed, replays recorded; decides nothing",
        }
    }

    /// The majority threshold, DERIVED from the seed count rather than decreed,
    /// so it follows any n: 3 of 5, 1 of 1.
    pub fn majority(&self) -> usize {
        self.seeds.len().div_ceil(2)
    }

    pub fn filmed_seed(&self) -> u64 {
        *self.seeds.first().unwrap_or(&11)
    }

    /// Print the Regard. Called at the head of every report.
    pub fn announce(&self) {
        eprintln!(
            "  REGARD: {} seed(s) {:?} · exam x{} · majority {}/{} · {}",
            self.seeds.len(),
            self.seeds,
            self.exam,
            self.majority(),
            self.seeds.len(),
            self.purpose,
        );
    }
}

// Greedy exam episodes. Raised from 10 to 50, because 10 was
// measured to LOSE REAL SUCCESSES, not merely to be imprecise:
//
//   C4 seed=42, exam=10 -> far=0   (.)      judged incapable
//   C4 seed=42, exam=50 -> far=131 (W)      relays perfectly well
//
// Redrawn cells reuse a finite set of layouts. The verdict requires both near
// delivery and a far relay. At ten draws it depended on whether one of
// them happened to suit the sealed gesture — so the instrument could not tell
// incapacity from bad luck. The canon had already said as much: "at 10, a modest
// improvement is strictly invisible — the granularity is worth a whole success".
pub(crate) const EXAM: usize = 50;

/// Greedy exam episodes, swept with `GATHER_EXAM`.
pub(crate) fn exam_episodes() -> usize {
    gatherelay::hatch::number("GATHER_EXAM", EXAM)
}

pub(crate) const REPLAY_DIR: &str = "target/replays/cooperation";

pub(crate) const RISEN_LEARNING_DEMOS: usize = 3;

pub(crate) const RISEN_LEARNING_DEMOS_GEN: usize = 200;

pub(crate) const RISEN_LEARNING_EPISODES_GEN: usize = 100;

pub(crate) fn risen_learning_episodes_gen() -> usize {
    gatherelay::hatch::number("GATHER_RISEN_EPISODES", RISEN_LEARNING_EPISODES_GEN)
}

pub(crate) const RISEN_LEARNING_EPS: f32 = 0.8;

/// Q's optimism on unseen (state, action) pairs — see the call site in
/// `run_iql`. Overridable with `GATHER_Q0` for the calibration sweep.
///
/// The hatch was here from the start, documented *"for the calibration
/// sweep"*, and **the sweep had never been run**. Five cells × five canonical
/// seeds × {Q, SARSA}, `--assist none`, greedy exam, `near/far`:
///
/// ```text
///  cell  learner  q0        11         42         97        123        777
///  C1    Q       1.0      0/0        0/0        0/0        0/0        0/0
///  C1    Q       0.0    100/7700   100/7700   100/7700   100/7700   100/7700
///  C1    SARSA   both   100/7700   100/3850   100/7700   100/3850   100/7700
///  C2    Q       1.0      0/0        0/0        0/0        0/0        0/0
///  C2    Q       0.0    100/2150   100/2150   100/0      100/0      100/2150
///  C2    SARSA   both   100/2150   100/2150   100/0      100/2150   100/2150
///  C3    Q       1.0      0/0        0/0        0/0        0/0        0/0
///  C3    Q       0.0      0/0        0/0        0/0        0/0        0/0
///  C3    SARSA   both     0/0        0/0        0/0        0/0        0/0
///  C4    Q       1.0      0/0        0/0        0/0        0/0        0/0
///  C4    Q       0.0     34/0       66/0       56/0       48/0       64/0
///  C4    SARSA   both    40/0       50/0       22/0       50/0       48/0
///  C5    Q       1.0      0/0        0/0        0/0        0/0        0/0
///  C5    Q       0.0     58/0       72/0       62/0       58/0       38/0
///  C5    SARSA   both    38/0       68/0       26/0       38/0       34/0
/// ```
///
/// **The control holds: SARSA is BIT-IDENTICAL at 1.0 and at 0.0 on all 25
/// (cell, seed) pairs** — it builds its table with `init_q = 0.0` and never
/// reads this constant. The lever moves Q and nothing else, which is what makes
/// the rest of the table readable.
pub(crate) const Q_OPTIMISTIC_INIT: f32 = 1.0;

pub(crate) fn q_optimistic_init() -> f32 {
    gatherelay::hatch::number("GATHER_Q0", Q_OPTIMISTIC_INIT)
}

/// The other half of the mechanism above, and the half that had **no hatch at
/// all**. `greedy_among` walked `legal` with a strict `>` from `legal[0]`, and
/// `available_actions` always opens `legal` with the four movements — so every
/// tie at the exam elected a step. Fifty lines above it, in the same struct,
/// `decide_among` breaks ties AT RANDOM and carries a measurement to justify it
/// (*"observed empirically on FrozenLake"*). **Two opposite rules for one
/// question, and the unmeasured one sat on the path that produces the published
/// numbers.**
///
/// `first` (default) keeps that rule: absent this variable every arm renders
/// bit-identical. `hash` cuts the tie by hashing the state — deterministic, so
/// the exam stays reproducible, but no longer always the same rank.
pub(crate) fn tie_break() -> gatherelay_learners::policies::baseline::TieBreak {
    use gatherelay_learners::policies::baseline::TieBreak;
    match std::env::var("GATHER_TIE_BREAK").as_deref() {
        Ok("hash") | Ok("state_hash") => TieBreak::StateHash,
        Ok(other) if !other.is_empty() && other != "first" => {
            panic!(
                "GATHER_TIE_BREAK={other} unknown — expected: first (default) | hash.\n   \
                 A silent fallback would run the OLD rule under the new one's name."
            )
        }
        _ => TieBreak::First,
    }
}

/// This one value separates a arm that banks nothing from one that reaches the
/// world's optimum. Measured on C1/seed 11, same table, same key, same ε, same
/// seed: `GATHER_Q_KIND=baseline` banks **far = 0**, `qlambda` at 0.5 banks
/// **far = 7700** — the ceiling SARSA and MAPPO also reach. TD(0) carries a
/// deposit back one state per update; the relay chain is twelve segments long
/// and outruns it. *Q was never the weaker learner; it could not carry the
/// credit that far.*
///
/// **Default 0.5** — the best of three swept values (0.5: 4/4 seeds at
/// optimum, 0.75: 3/4, 0.9: 2/4). A higher λ was the *worse* setting; keeping
/// it would have been a bar tailored *against* the witness, not for it.
pub(crate) const Q_LAMBDA: f32 = 0.5;

pub(crate) fn q_lambda() -> f32 {
    gatherelay::hatch::number("GATHER_Q_LAMBDA", Q_LAMBDA)
}

/// ```text
///            C1                          C3
/// λ = 0.9    7700 sur 5/5                979 · 1059 · 712 · 1338 · 1329
/// λ = 0.5    7700 sur 4/5, 0 en 777    1386 · 462 · 2002 · 2156 · 462
/// ```
pub(crate) const SARSA_LAMBDA: f32 = 0.9;

pub(crate) fn sarsa_lambda() -> f32 {
    gatherelay::hatch::number("GATHER_SARSA_LAMBDA", SARSA_LAMBDA)
}

/// RL episodes for the tabular pair, swept with `GATHER_TAB_EPISODES`: the
/// exploration noise is what the cliff-walking separation needs (Q's
/// off-policy `max` propagates an optimistic continuation through a noisy
/// long chain; SARSA's on-policy value stays with what it actually does).
pub(crate) fn tabular_episodes(default: usize) -> usize {
    gatherelay::hatch::number("GATHER_TAB_EPISODES", default)
}

pub(crate) const TABULAR_DEMOS: usize = 60;

pub(crate) fn tabular_demos(default: usize) -> usize {
    gatherelay::hatch::number("GATHER_TAB_DEMOS", default)
}

/// That predicate returns `true` on C3·C4·C5 and `false` on C1·C2, and its name
/// says it chooses a tutor. Read at its nine call sites, it chooses **five** things
/// (see `BENCHMARK.md` §3) — this one, the key, among them. All five therefore vary
/// together across the whole grid, and **no cell can separate them**.
///
/// ```text
/// GATHER_REL_KEYS=1   relative keys forced
/// GATHER_REL_KEYS=0   relative keys forbidden
/// absent              the cell's own behaviour, BIT-IDENTICAL
/// ```
pub(crate) fn relative_keys(default: bool) -> bool {
    match std::env::var("GATHER_REL_KEYS") {
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => {
                eprintln!(
                    "  GATHER_REL_KEYS={other} not recognised (expected 1 or 0): the cell decides, as if the variable were absent"
                );
                default
            }
        },
        Err(_) => default,
    }
}

pub(crate) const TABULAR_EPISODES: usize = 20;

pub(crate) const TABULAR_EPS: f32 = 0.05;

/// Exploration rate of the tabular pair, swept with `GATHER_TAB_EPS`. This is
/// THE variable of the cliff-walking separation: with too little noise the
/// two learners never leave the demonstrated trajectory, where off-policy
/// `max` and on-policy backup agree exactly — twins. Noise is what lets
/// SARSA discover that its own relay breaks, and retreat to the near refuge.
pub(crate) fn tabular_eps(default: f32) -> f32 {
    gatherelay::hatch::number("GATHER_TAB_EPS", default)
}

pub(crate) const MAPPO_DEMOS: usize = 200;

// PPO budgets actually used by `run_mappo` (the former `MAPPO_EPISODES`
// constant was displayed but never read — a lying instrument).
pub(crate) const MAPPO_PPO_CLASSIC: usize = 20; // few episodes: avoid eroding the BC policy
pub(crate) const MAPPO_PPO_GEN: usize = 100; // exploration across randomized layouts

#[cfg(test)]
mod version_tests {
    use super::BENCH_VERSION;

    #[test]
    fn the_bench_version_is_named_and_integer_suffixed() {
        assert!(
            BENCH_VERSION.starts_with("Gatherelay-Bench-v"),
            "must be named `Gatherelay-Bench-v<n>`: {BENCH_VERSION}"
        );
        let n = BENCH_VERSION.trim_start_matches("Gatherelay-Bench-v");
        assert!(
            n.parse::<u32>().is_ok(),
            "the suffix must be an INTEGER — `-v1`, never `-v1.2`: {BENCH_VERSION}"
        );
        // And it must not be mistaken for the world's, which is a different thing.
        assert_ne!(
            BENCH_VERSION,
            gatherelay::SEMANTICS,
            "the instrument's version is not the world's"
        );
    }
}
