# Reproducibility and data dictionary

[Research questions](RESEARCH.md) · [Protocol and results](BENCHMARK.md) · [Archived trials](../bench/results/D1_v1)

## Which result are you checking?

- **A published D1 figure.** The [manifest](../bench/results/D1_v1/MANIFEST.json) and per-trial JSON
  are the primary records. The Python package mirrors the D1 files, including its manifest. The [figure generator](../bench/scripts/d1_figures.py) reads those records.
  The separate Risen Learning row uses the published counts and whole percentages from the
  [external campaign](ARENA.md#external-campaign). The generator does not recompute those results.
  You can [check the figures](BENCHMARK.md#verify-the-archive) without running a learner.
- **A result from this source tree.** Record the exact revision and build used. The
  [regression test](../crates/gatherelay-harness/tests/d1_is_bit_identical.rs) covers Q-learning and
  SARSA at seed 11 across five cells. The [single-trial example](../README.md#reproduce-a-trial)
  illustrates Monte-Carlo on C1. These checks cover a subset of D1.
- **The closed learner.** The [external archive](../bench/results/risen_learning_v2/MANIFEST.json)
  identifies a separate build, `6a3ddd5`, with concurrency four. The [agent record](../bench/results/risen_learning_v2/AGENT.json)
  identifies the private executable. Neither that executable nor the arena’s language-model games
  are distributed here. See [arena conditions](BENCHMARK.md#arena-results).

## D1 provenance

The historical campaign started on 2026-08-14. Its manifest records a clean tree, commit
`9bf3143`, binary fingerprint `6696915a2bee8ff0` and concurrency one. Trial files identify
`Gatherelay-v1`, `Gatherelay-Bench-v1` and the CPU backend. The maintainers retained the historical source in private Git and deliberately deleted
the frozen executable on 2026-08-17, as recorded in their provenance log. This snapshot supports inspection
of the records but cannot establish bitwise reproduction of that executable.

### Archive history

1. **Original D1.** The [manifest](../bench/results/D1_v1/MANIFEST.json) lists five methods.
   The 125 records include both successful and unsuccessful runs.
2. **Withdrawal.** On 2026-11-11 revision `107650a` removed the 25 standalone cloning runs.
   The commit called this a “change of instrument” to align with the arena website.
   It also reported that Risen Learning passed all five cells.
   The [four-method manifest](provenance/D1-withdrawal.json) excluded the only D1 method
   that passed C4 and C5. We found no scientific exclusion criterion. The commit title
   documents context, without establishing why that method was selected for removal.
3. **Restoration before release.** We restored the original manifest and all 25 JSON files
   byte for byte from the parent of `107650a`. No trials were rerun. The [verdict and relay share](../README.md#what-the-reference-learners-achieved)
   figures and [outcome breakdown](BENCHMARK.md#how-did-trials-fail) cover all 125 trials.
   The per-seed Monte-Carlo figure focuses on C1 and C3.

The [predictions and claims](../bench/targets) and the [historical SARSA(λ) report](BENCHMARK.md#evidence-outside-d1)
are separate evidence. Neither supplies missing per-seed observations.

**A fresh default campaign has a different roster.** The [runner](../crates/gatherelay-harness/bench/runner.rs)
selects all locally available [models](../crates/gatherelay-harness/bench/models.rs), including
SARSA(λ), actor-critic and standalone cloning. Keep new runs in a separate directory and match
models, cells, versions and seeds before comparing outcomes.

## Training settings

Read these alongside the [per-cell budgets](BENCHMARK.md#training-budgets). These are source
defaults. The historical files do not log every flag, dependency, compiler option or hardware detail.
An undocumented override cannot be ruled out from the JSON alone.

### Tabular implementations

Each gatherer has its own table. The base learning rate is 0.1 and the discount factor is 0.95.
Practice uses ε-greedy selection over legal actions with ε starting at its floor of 0.05.
The default tie rule selects the first maximal action. The exam uses greedy actions without updates.

- **Q-learning** uses a one-step max target and starts unseen values at 1.
- **SARSA** uses the next action actually chosen, delaying the update until that action is known.
- **Monte-Carlo** buffers the episode, computes discounted returns backwards and updates every visit
  with a constant step size.

On fixed layouts the key includes the agent’s position. On C3–C5 the default relative key
sets the position field to zero. The [driver](../crates/gatherelay-harness/drivers/iql.rs) also
applies this transformation before encoding an external learner’s input. Direct Python observations
retain position. See the [tabular policies](../crates/gatherelay-learners/policies/baseline.rs)
and [benchmark defaults](../crates/gatherelay-harness/bench/config.rs).

### Standalone behavioural cloning

The [harness](../crates/gatherelay-harness/bench/arms.rs) uses a state–action table
learned from tutor demonstrations, with zero practice episodes. The tutor already knows
how to relay. The neural baseline uses a separate neural imitation phase before policy optimisation.
Comparing these two implementations does not isolate the effect of practice.

### Neural BC and brief PPO

**Neural BC + brief PPO** is the display label for historical JSON model `MAPPO`,
file prefix `mappo_` and CLI option `--model mappo`. It describes a specific short-budget
implementation. D1 cannot establish the capabilities of a tuned MAPPO agent.

The C1/C2 tutor includes an [ambiguous departure](RESEARCH.md#two-ticks-at-camp).
The archive retains the original demonstration. The later `GATHER_E1_PLAN=observable`
variant is a separate intervention.

The shared actor takes local features and an agent identifier. The centralised critic receives
global state and both actors’ features. Each network uses two hidden layers of 256 units with
tanh activations. Adam learning rates are 0.0003 for the actor and 0.001 for the critic.

The default cloning phase uses 200 demonstrations, 100 epochs and minibatches of 256 samples.
PPO uses a 16-episode buffer, five optimisation epochs, discount 0.99, GAE λ of 0.95,
clipping parameter 0.2, entropy coefficient 0.01 and gradient norm cap 1.0.
An update starts only after 16 episodes. Of 20 practice episodes on C1/C2, 16 feed one
cycle. Of 100 on C3–C5, 96 feed six cycles. Four episodes remain unused in each case.
A cycle runs five optimisation epochs and can involve multiple gradient steps.
The exam uses the frozen actor. On C1/C2 the single cycle computes advantages before
fitting the critic. The initial random critic affects those advantages, but the trained
critic has no subsequent cycle in which to affect the examined actor.

**Two known limitations in the historical critic.** The critic learns normalised targets.
The advantage calculation combines predictions directly with rewards in their original
units, without converting the predictions back. In addition, `ValueNorm::update` divides
the stored variance accumulator by the cumulative count and reuses the quotient as the next
accumulator. This does not preserve the sum of squared deviations across batches.
These issues can affect later updates. The archive cannot quantify the resulting score change.
Any corrected implementation requires a separately identified evaluation.

See the [training phases](../crates/gatherelay-harness/bench/arms.rs),
[MAPPO](../crates/gatherelay-learners/policies/mappo.rs) and [optimiser](../crates/gatherelay-learners/policies/nn.rs).
For the neural implementation on C1 the [contribution guide](CONTRIBUTING.md#if-your-change-touches-a-measurement)
describes a regime check. Do not promise identical scores across hardware.

## Reading one trial

Use the [read-only notebook](../examples/explore_results.ipynb) or open [mc_C1_11.json](../bench/results/D1_v1/mc_C1_11.json). A file represents one team trained
from scratch. Its outcome fields are totals over the frozen policy’s exam.

| Field | Interpretation |
|---|---|
| `model`, `cell`, `seed` | Implementation, internal world name and training seed. The filename uses the short cell ID. |
| `near` | Fruit delivered from the near tree. |
| `far` | All delivered far fruit, including the relayed subset. |
| `far_relayed` | Delivered far fruit whose basket changed hands. This counts fruit, not handoffs. |
| `reach_far` | Sum of the far-fruit oracle at episode starts. |
| `reach_total` | Sum of the total oracle, including near fruit. |
| `win` | Both `near` and `far_relayed` are positive across the exam. |
| `regard.campaign` | Seed list, exam length and majority threshold. |
| `semantics`, `bench_version`, `backend`, `build_stamp` | World, instrument, execution backend and build identifiers. |

The [oracle](../crates/gatherelay/envs/gatherelay/mod.rs) applies integer rounding to every one-step
leg and accounts for successive harvests with diminishing yield. It describes the simulator’s
reference harvest. It ignores the tick limit, so 100% may be unattainable. Treat `reach_total` as a reference, not a strict upper bound.
For example, [BC C5 seed 11](../bench/results/D1_v1/bc_C5_11.json) reports 100 near fruit
while its total and far references differ by only 50. Preserve the recorded denominators.

## Reporting a new result

Keep the manifest, individual records, redacted command, full commit, working-tree status, compiler and platform,
binary fingerprint, hardware, dependencies, training and evaluation budgets, teacher, masks and
[overrides](../bench/HATCHES.md). Record the external policy’s own random seeds separately.
The Python exam omits agent arguments from the scorecard and manifest. Record the learner
version and executable fingerprint separately. The current runner writes a build stamp. Save any missing metadata alongside the run.
For a discrepancy use the [reproduction issue template](../.github/ISSUE_TEMPLATE/a-figure-does-not-reproduce.md).
