# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Three things have separate versions:

| | Where | Meaning |
|---|---|---|
| The package | `version` in `crates/gatherelay-py/Cargo.toml` | the API you build against |
| The world | `Gatherelay-vN`, `crates/gatherelay/semantics.rs` | the rules; stamped in every reading |
| The instrument | `Gatherelay-Bench-vN`, `crates/gatherelay-harness/bench/config.rs` | the bench; moving it re-measures or marks figures stale |

## [Unreleased]

## 0.1.2 · 2026-12-29

- `play` exits with status 1 on refusal, exhausted duo budget or interruption. A voluntary human quit still returns 0.
- Freeze state and rewards after the last tick. Keep a win visible when a later budget stop ends play.

- Keep concurrent MCP tools on the game thread and validate requests.
- Match parallel replay and score to the executed moves, including masked actions. Expose state.
- Distinguish budget stops, use independent viewer files and fix legacy verdicts.
- Record requested and transmitted effort separately. C5 has no demonstrations.
- Validate seeds and endpoints, skip damaged reports and clarify call budgets.

## 0.1.1 · Python replay history and model support

- Browse local games across folders, models, cells and repeated seeds with `gatherelay viz`.
  Interrupted games stay on disk and are excluded from the history.
- Use the Responses API for Astra on OpenAI and surface provider errors in duo mode.

The PyPI description now follows the repository README, including the relay animation,
diagrams and charts. The simulator, benchmark protocol and archived results are unchanged.

## 0.1.0 · First public release

The package targets `Gatherelay-v1` and `Gatherelay-Bench-v1`.

#### Interpretation of D1

- Documented the [conflicting tutor actions](RESEARCH.md#two-ticks-at-camp), reversed cloning
  predictions, optimistic Q initialisation and unpaired evaluation layouts.
- Relabelled the historical `MAPPO` series as neural BC + brief PPO and documented its update
  budget and critic limitations. The algorithm, raw records and verdicts are unchanged.
- Added the earlier external integration failure and interrupted campaign to [arena evidence](ARENA.md).

#### Scope of the archive

- Restored the original [D1 manifest](../bench/results/D1_v1/MANIFEST.json) and 25 behavioural-cloning
  records withdrawn on 2026-11-11. The [history](REPRODUCIBILITY.md#archive-history) preserves both manifests.
- Separated [arena evidence](ARENA.md) from D1 and corrected the external campaign labels.
  SARSA(λ) remains a historical report outside the five-method archive.
- The Python exam defaults to C1–C5 and compares submissions with the five open D1 methods.
- The wheel configuration includes the D1 manifest and excludes the separate external reference directory.
- Model-provider SDKs are optional via the `llm` extra.
- Mixed benchmark versions are refused. External single trials require `--json`.
- Arena games run to tick 300 even when the score can no longer change. Benchmark episodes can end earlier.
  The [energy sample](../bench/results/risen_learning_metering/C1-C4_300_2026-11-11/METERING.tsv)
  uses the arena horizon.

#### Included in the candidate

- The [research questions](RESEARCH.md), [observation contract](ENVIRONMENT.md#observations),
  [reproducibility guide](REPRODUCIBILITY.md) and [evaluation protocol](BENCHMARK.md).
- A recorded tutor replay, per-seed figures, a [PettingZoo example](../examples/first_agent.py),
  an [external learner](../examples/custom_learner.py) and a [read-only notebook](../examples/explore_results.ipynb).
- The Gatherelay world, its `Learner` socket, its wire protocol and its conformance checks.
- Q-learning, SARSA, Monte-Carlo, SARSA(λ), Q(λ), actor-critic, neural BC + brief PPO and tabular behavioural cloning.
- The bench, its judges and the canonical campaign D1.
- The Python package: the PettingZoo Parallel API and the `gatherelay` command.
