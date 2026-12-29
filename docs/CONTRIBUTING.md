# Contributing to Gatherelay

Gatherelay is a benchmark before it is a library, so what matters most here is what a measurement must satisfy to be
citable.

Contributions are licensed under MIT OR Apache-2.0, as the project is, unless you state otherwise.

For external results, state whether the policy stayed frozen throughout the exam and
whether agents exchanged information outside the declared observations. Disclose any
exceptions. The process protocol does not enforce these conditions.

## Build it

```bash
git clone https://github.com/dieidos/Gatherelay
cd Gatherelay
cargo build --release
cargo test --workspace --release
```

Use Rust 1.92 or newer for the workspace. The `gatherelay` crate alone supports Rust 1.87.

For Python, use an activated Python 3.10+ virtual environment.

```bash
pip install maturin
maturin develop --manifest-path crates/gatherelay-py/Cargo.toml --extras test
pytest crates/gatherelay-py/tests
```

## Enter a learner

Start with [the example learner](../examples/custom_learner.py). From the repository root in an
activated Python environment, run the following after installing the package.

```bash
gatherelay exam --agent "python examples/custom_learner.py" --cells C1 --seeds 11
```

The example credits the action reported by `observe`, which may differ from the action proposed
during a demonstration. It uses no exploration and freezes its table during the exam.
The [Python adapter](../crates/gatherelay-py/python/gatherelay/seat.py) handles JSON and acknowledgements.
Keep stdout for protocol replies and write diagnostics to stderr.

Omitting the filters selects C1–C5 and the five canonical seeds. The scorecard is local and unsigned.
C5 is exploratory. For paths containing spaces use a [JSON argument vector](ENVIRONMENT.md#external-command-contract).
A single seed is useful for integration only.

| Route | What you write |
|---|---|
| Python | a learner class, examined with `gatherelay exam` |
| Rust, compiled with ours | `Learner` plus an empty `impl Instrumented`, three methods carry no default |
| Any language | a program that speaks the wire protocol, handed to `--agent` |

```bash
cargo cooperation --model external --cell C1 --seed 11 --json --agent "python my_agent.py"
```

[The environment guide](ENVIRONMENT.md#four-ways-in) describes all of these. `crates/gatherelay-harness/examples/external_seat.rs` shows the Rust wiring,
and `crates/gatherelay-harness/bin/wire_agent.rs` the protocol.

Check your agent against the contract on your machine with `gatherelay::conformance`. It checks a contract, never a
performance.

Run the arm whose answer you already know before you run the rest. A proof arm catches a defective agent that a review
misses, and a row of zeros looks perfectly plausible.

## Announce a result

**We accept only results reproduced by the evaluation harness.**

| File | What it declares |
|---|---|
| `bench/claims.tsv` | shipped models: `model cell seed far` |
| `bench/claims-external.tsv` | your own process, with its command |
| `bench/claims-manager.tsv` | algorithmic managers |

The `judge` job replays each line with the network cut, and a disagreement fails the pull request. Read each file's
header for what it accepts. On C3 to C5, the judge also draws fresh seeds and publishes them.

The fork judge targets the `fork-submissions` environment. Required reviewers are configured in
GitHub settings. Other CI jobs can run separately. A pull request without claims needs no score.

No public table is open yet: an accepted result stays in `bench/claims*.tsv` and in the CI's log until it opens.

## The rule that outranks the others

**`gatherelay` must never depend on a learning engine.** An environment that knows which learner drives it is not a
benchmark. CI checks this on every push.

## If your change touches a measurement

- **The witness must stay bit-identical.** A refactor that moves a number is not a refactor.

  ```bash
  cargo test -p gatherelay-harness --test gate --release -- --ignored --exact gate_c1_seed11_stability --nocapture
  ```

  It expects `Q 0`, `SARSA 7700`, `MC 3850` on C1 and seed 11.
- **Neural BC + brief PPO (archive ID `MAPPO`) uses a regime check.** The `regime-mappo` job runs on demand.
- **Never rewrite a row in `bench/targets/`.** Add a row, or declare a hole (`?`).
- **Freeze the binary of a campaign,** with the `measure` profile, and run it directly, not through `cargo run`:

  ```bash
  cargo build --profile measure -p gatherelay-harness --bin cooperation
  ```

- **Never quote a rate on a single deterministic run.** Five identical executions are one result written five times.
- **One commit, one measurable change.** Two optimisations in a commit can never be attributed again.
- **Mark what you derived.** A number calculated rather than observed must say so until a run replaces it.

See the [reporting checklist](REPRODUCIBILITY.md#reporting-a-new-result) and [measurement rules](BENCHMARK.md#rules-of-measurement).

## Before you open a pull request

```bash
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --release
```

CI reads `.github/workflows/`. If a local check and CI disagree, check that you tested a clean clone of your commit.
