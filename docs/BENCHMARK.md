# Gatherelay benchmark

**D1 · Gatherelay-v1 · Gatherelay-Bench-v1 · CPU**

How often does a trained team pass the exam, and how much fruit does it recover?
D1 separates those questions. Monte-Carlo passed every trial on both six-step levels,
yet its relay share fell from **90% on C1 to 19.6% on C3**.

[Research questions](RESEARCH.md) · [Protocol](#protocol) · [Results](#results) · [Limits](#limits-of-the-comparison) · [Reproducibility](REPRODUCIBILITY.md) · [Arena results](#arena-results)

![Training starts from scratch for each seed. The two delivery criteria are checked across 50 greedy episodes. A cell requires three successful trials out of five.](images/protocol.svg)

## The cells

The [four arena levels](../README.md#four-levels-of-difficulty) correspond to four benchmark cells.
**A morning walk** puts the far tree six steps from camp (C1, C3). **The great expedition** puts it twelve steps away (C2, C4).

- **Marked trails** (C1, C2) keep the map fixed and the camp direction known.
- **Thick fog** (C3, C4) redraws the map each episode and hides camp beyond the vision radius.
- **C5** extends C4 to sixteen steps. It is exclusive to the benchmark.

The [arena variants](ARENA.md) C1R and C2R keep the fixed maps but restrict camp visibility
and randomise conflict resolution. The archived external campaign labels its cells C1–C5.

## Protocol

### What the learner sees

Each actor chooses one of eight actions per tick using its own observation and legal-action mask.
The neural actor adds an agent identifier to 22 local features. Tabular policies use structured keys.
The world resolves actions in sequence. Both actors share the deposit reward.
Markers are disabled. The tutor can use extra information during demonstrations.
The neural implementation uses a centralised critic during training.

See the [observation and action contract](ENVIRONMENT.md#observations) and the [versioned rules](ENVIRONMENT.md#versions-of-the-world).
The nominal horizon is 300 ticks. Exhaustion or the cycle limit can terminate an episode earlier.

### Training budgets

Each trial starts from scratch. Entries are **demonstrations / subsequent training episodes**
per seed, with the current default configuration and no [experimental overrides](../bench/HATCHES.md).

| Implementation | C3–C5 position input | C1 | C2 | C3 | C4 | C5 |
|---|---|---:|---:|---:|---:|---:|
| Q-learning, SARSA, Monte-Carlo | Zeroed | 60 / 20 | 300 / 20 | 60 / 20 | 300 / 100 | 300 / 100 |
| Behavioural cloning | Zeroed | 60 / 0 | 300 / 0 | 60 / 0 | 300 / 0 | 300 / 0 |
| Neural BC + brief PPO | Retained | 200 / 20 | 200 / 20 | 200 / 100 | 200 / 100 | 200 / 100 |

The neural row (archive ID `MAPPO`) starts with behavioural cloning (BC). Its 20 or 100 practice
episodes provide **one or six full PPO update cycles**, respectively. Each cycle has five
optimisation epochs. See [training and value normalisation](REPRODUCIBILITY.md#neural-bc-and-brief-ppo)
before comparing it to other implementations.

The camp stays fixed. Coordinates can reveal its direction even when the explicit bearing is hidden.
The external adapter uses the relative tabular convention. Direct Python observations retain coordinates.

The [training notes](REPRODUCIBILITY.md#training-settings) document tutor selection, exploration,
state representation, actor and critic settings. The historical JSON preserves evaluation settings
but only part of the training configuration.

### Two outcomes from the same exam

Freeze the policy and run [50 greedy episodes](../crates/gatherelay-harness/bench/exam.rs) without updates.
For seed $s$, sum three quantities over these episodes. $N_s$ counts near fruit delivered, $R_s$ counts
far fruit delivered by relay, and $F_s$ sums the [reference harvest](ENVIRONMENT.md) over the exam.
The reference rounds after each one-cell leg and includes regrowth without budgeting time.
At 300 ticks, 100% may be unattainable, particularly on C5.

1. **Did the team achieve both objectives?** A trial passes if $N_s > 0$ and $R_s > 0$.
   The deposits may occur in different episodes. A cell passes with at least three successful trials
   for seeds 11, 42, 97, 123 and 777.
2. **How much did it recover?** The pooled relay share for one learner on one cell is

$$\frac{\sum_s R_s}{\sum_s F_s}.$$

This weights trials by reference harvest. For example, [Monte-Carlo on C1, seed 11](../bench/results/D1_v1/mc_C1_11.json)
relayed 3,850 fruit against a reference of 7,700. A 50% share tells us neither how often
a relay occurred nor whether both objectives were met in the same episodes.

## Results

### Campaign D1

[Five methods, five cells and five seeds](../README.md#what-the-reference-learners-achieved)
give 125 [archived trials](../bench/results/D1_v1). SARSA alone passed C2 in D1.
Monte-Carlo, neural BC + brief PPO and tabular cloning passed C3. Only cloning passed C4 and C5 in D1.

The standalone clone learned from tutor actions without subsequent practice. All five seeds
failed on each fixed map and passed on each redrawn cell. For example, [C5, seed 11](../bench/results/D1_v1/bc_C5_11.json)
records 468 relayed far fruit against a reference of 1,350.
The tutor already performs the relay. These trials establish that imitation can suffice under these conditions.

**Why a lower share need not mean fewer relays.** In the [clone records](../bench/results/D1_v1),
C4 and C5 totals fit the same counts per seed (26, 28, 18, 24, 22 in the order above)
if each episode with a relay delivered 43 fruit on C4 or 18 on C5. That would give
118 of 250 episodes in each cell, despite shares of 40.6% and 31.5%. The references
are 50 and 27 fruit per episode respectively. This is one possible reconstruction.
The archive contains no per-episode logs to verify it.

### Predictions and observations

The [original targets](../bench/targets/target.tsv) predicted which cells the tabular clone
would pass. A question mark means no prediction was registered.

| Tabular cloning | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| Predicted | Pass | Pass | Fail | Fail | ? |
| Observed | Fail | Fail | Pass | Pass | Pass |

All four predictions were reversed. On C1 and C2, the [scripted tutor](RESEARCH.md#two-ticks-at-camp)
issues conflicting labels for the same observation. Static analysis suggests the tabular clone keeps the
later action and departs too early. A separate timing change restored the neural relay
in a single-seed diagnostic. The contrast
between fixed and redrawn cells cannot establish that imitation works better in fog.

### Evidence outside D1

- **SARSA(λ).** Historical commit `50c20af` reports 4/5, 5/5, 5/5, 4/5 and 4/5 on C1–C5.
  Its author reports that C4 contradicted the original prediction. We have no corresponding per-trial
  JSON to verify the protocol or outcomes. The [claim grid](../bench/targets/claims_matrix.tsv)
  records a verdict to check, without the underlying observations. We exclude these counts from D1 and its graphics.
- **Q initialisation.** The [implementation notes](../crates/gatherelay-harness/bench/arms.rs)
  describe choosing an optimistic initial value of 1 to encourage untried actions and distinguish
  behaviour from SARSA. The developers did not tune it to maximise the D1 score.
  In a [separate sweep](../crates/gatherelay-harness/bench/config.rs) using `--assist none`,
  `q0=0` produced positive near and far totals on five C1 seeds and three C2 seeds.
  With `q0=1`, that sweep reports zero near and far totals on C1, while D1 records three
  successful seeds. The assisted-control path and native D1 path differ, including their
  state keys. The sweep records no separate relay field. Neither the source of the discrepancy
  nor the gain from changing only D1’s initial value is established.

### Same verdict, different recovery

The [five-method comparison](../README.md#what-does-a-win-hide) pools the five exam totals for each cell.
For Monte-Carlo, that share drops from 90% on C1 to 19.6% on C3. Here are the individual seeds.

![Monte-Carlo on C1 and C3. Each row gives the relay share for one seed on the fixed and redrawn six-step maps.](images/d1-share.svg)

All ten trials passed. Even the best C3 trial recovered less than the lowest C1 trial.
Both conditions used the same distance. Several other features changed together, as detailed in the [limits](#limits-of-the-comparison).

[Campaign provenance](REPRODUCIBILITY.md#d1-provenance) explains the retained runs, historical
build, withdrawal and restoration of the standalone behavioural-cloning baseline.

### How did trials fail?

![D1 across all five methods. 48 trials met both targets, 57 delivered only near fruit, none met only the far relay target and 20 met neither.](images/d1-outcomes.svg)

Each square represents one trial, in seed order 11, 42, 97, 123, 777 within each cell.
**57 of the 77 failed trials still delivered near fruit.** For example,
[SARSA on C4, seed 11](../bench/results/D1_v1/sarsa_C4_11.json) delivered 30 near fruit and zero by far relay.
The totals cannot tell us whether the agents missed the tree, failed a handoff or lost the fruit in transit.
Inspect the replay to distinguish those behaviours.

<details>
<summary>Recalculate the Monte-Carlo comparison with the Python standard library</summary>

Run from the repository root. Both columns of the delivery plot use the same five seed IDs.

```python
import json
from pathlib import Path

archive = Path("bench/results/D1_v1")
seeds = json.loads((archive / "MANIFEST.json").read_text(encoding="utf-8"))["seeds"]
for cell in ("C1", "C3"):
    runs = [json.loads((archive / f"mc_{cell}_{s}.json").read_text(encoding="utf-8")) for s in seeds]
    wins = sum(r["near"] > 0 and r["far_relayed"] > 0 for r in runs)
    share = sum(r["far_relayed"] for r in runs) / sum(r["reach_far"] for r in runs)
    print(cell, wins, f"{share:.1%}")
```

Expected output

```text
C1 5 90.0%
C3 5 19.6%
```

</details>

### Limits of the comparison

- **Five training seeds.** One seed changes a cell’s observed success fraction by 20 percentage points.
  The 50 exam episodes share a policy. On C1 and C2 a deterministic, memoryless greedy team
  repeats the same trajectory under fixed action order. Repetition adds no independent layout evidence. Counting them as 50 independent training runs would overstate precision.
  For the deterministic tabular clone on each fixed map, the five seed labels repeat one
  outcome. They provide no independent evidence of variation across training runs.
  The figures are descriptive, with no significance claim or overall ranking.
- **Several factors vary together.** C1 and C3 share distance and budgets. They differ in camp visibility,
  map sampling, conflict resolution, tutor and tabular representation. C3 and C4 also differ in tabular budgets.
  Each of C3–C5 draws from the same 16 possible layouts in training and evaluation
  (four near positions × four far positions). No layout is reserved for testing.
- **Unpaired exams.** Training and evaluation reuse the environment’s random stream.
  Different training paths can advance it by different amounts. Equal training seeds do not
  guarantee identical exam maps or conflict order. Avoid paired comparisons by seed alone.
- **Exploratory C5.** The [design record](../crates/gatherelay/envs/gatherelay/mod.rs) documents
  ten rejected calibrations and a search for conditions where Monte-Carlo already failed. C5 is not an independent test of that method.
- **Learning after demonstrations.** Every D1 method received demonstrations. To study unaided discovery,
  run a separate control without the tutor and report its interaction budget.
- **A pass is sensitive to the exam horizon.** On resampled maps, more episodes offer more chances to meet both targets.
  Preserve the 50-episode window when comparing verdicts.

See [research context and evaluation references](RESEARCH.md#reading-on-evaluation).

## Run it

### Verify the archive

Read the [data dictionary](REPRODUCIBILITY.md#reading-one-trial) or use Python 3.10+ to compare
the stored figures with the D1 records. This command does not train a policy.

```bash
python bench/scripts/d1_figures.py --check
```

<details>
<summary>Optional regression test that retrains a sample</summary>

The [Rust test](../crates/gatherelay-harness/tests/d1_is_bit_identical.rs) covers Q-learning and SARSA
on all five cells at seed 11. It compares outcome fields, including the oracle denominators.

```bash
cargo test --release -p gatherelay-harness --test d1_is_bit_identical
```

</details>

### Run a new experiment

Start with the [single-trial example](../README.md#reproduce-a-trial). For the full current roster,
use a fresh directory. The campaign script builds one binary and uses it throughout.

```bash
python bench/scripts/campaign.py --directory bench/results/local
cargo cooperation --verdict-from bench/results/local
```

Follow the [reporting checklist](REPRODUCIBILITY.md#reporting-a-new-result).
The current roster differs from D1. The verdict reader rejects mixed instrument versions,
including a known version mixed with missing versions. A uniformly old or unversioned
archive is readable with a warning. A warning does not establish comparability. Keep CPU and GPU figures separate, since floating-point
order can change a verdict. Shared-machine timings are not publishable.
The single-run CI judge checks `far` alone. Report the other fields to support any claim about cooperation.

## Arena results

[Separate arena evidence](ARENA.md) covers the closed learner, language-model games,
measurement conditions and conflicts of interest. These runs do not enter D1.

<details>
<summary>Maintainer procedures and measurement rules</summary>

## Operating model

- **Hosted, disposable runners.** Judges run on GitHub-hosted runners, never self-hosted. The [fork judge](../.github/workflows/gates.yml) targets the `fork-submissions` environment and isolates scoring from the network. Reviewer requirements depend on repository settings.
- **Two judges.** `judge` confronts one exact `far` per announced arm, on every push. `judge-matrix` confronts a cell's
  verdict over the campaign's arms, on demand only.
- **Fresh seeds.** The judge draws five nonces on C3 to C5 at judging time and publishes them. These additional readings are separate from the five canonical D1 seeds.
- **Versions.** When `Gatherelay-Bench-vN` moves, every published figure is either re-measured or marked stale.
- **Horizon.** This commitment is reviewed at every bump of the suite version, and at the latest twelve months after the
  last one.
- **No silent retraction.** A withdrawn verdict is declared as a change of instrument.

## Pre-registration

[Targets](../bench/targets) distinguish predictions from claims submitted for verification.
A question mark denotes an unfilled entry. Neither a prediction nor a claim replaces the
JSON evidence. Retain the original prediction when a result contradicts it.

## Rules of measurement

1. Record the prediction and success criterion before measurement. Retain failures and report withdrawals.
2. Keep the executable, world, instrument and backend fixed within a comparison.
3. Publish the command, build fingerprint, budgets, inputs, seeds and per-trial evidence.
4. Separate matched comparisons from exploratory analyses and disclose calibration choices.
5. Give numerators and denominators. Distinguish training seeds from repeated exam episodes.
6. Keep descriptive results separate from reproducibility claims and timing estimates.

</details>
