# Research questions

[Environment](ENVIRONMENT.md) · [Evaluation protocol](BENCHMARK.md) · [Reproducibility](REPRODUCIBILITY.md)

**When can a team reproduce a demonstrated handoff?** Gatherelay measures two aspects of coordination.
The trial verdict records whether the team retrieved both kinds of fruit. The relay share records
how much far fruit it relayed relative to the horizon-free reference. Once the team brings home near fruit, a single relayed delivery
can secure a win even if most of the far harvest is lost.

## Where Gatherelay fits

The task combines cooperative foraging, sequential credit assignment and learning from demonstrations.
Two gatherers act in a shared world. One can deposit nearby fruit alone. The distant harvest decays
too quickly for a single carrier on the benchmark maps. Dropping and picking up a basket earns
no reward by itself. A team must coordinate its actions over time to obtain the delayed reward.

**When is imitation sufficient?** D1 compares a standalone behavioural clone, three tabular
reinforcement learners and a shared neural actor trained with a centralised critic.
The clone passed every seed on C3–C5 with demonstrations alone. This is evidence that a
demonstrated convention can be reproduced. Different representations, tutors and budgets
prevent a causal estimate of what reinforcement learning adds.

## Two ticks at camp

<picture>
  <source media="(max-width: 640px)" srcset="images/tutor-ticks-narrow.svg">
  <img src="images/tutor-ticks.svg" alt="On both ticks agent B observes A at camp. A’s load changes, but B’s input does not. The scripted actions for B are left and then right.">
</picture>

In the fixed-map [script](../crates/gatherelay-harness/demo.rs), A (bear) is agent 0 and B (panda) is agent 1.
Read the [C1 trace](../bench/fixtures/demos/C1.txt) and [C2 trace](../bench/fixtures/demos/C2.txt)
with zero-based ticks. At tick 5, A deposits the near harvest. B’s left command holds it at the
western boundary. At tick 6, both depart to the right. The diagram shows the world before each
joint action. The cherries mark the carried basket for the reader. B’s neural input omits A’s load.

The same input cannot select both actions under a deterministic memoryless policy.
A history-dependent policy could distinguish the ticks. The conflict concerns exact imitation
of the script. It does not imply that another policy cannot solve the task.

**Historical diagnostic.** The private development record `adab350` describes a seed-11
follow-up. The neural clone left one tick early. An alternative script sent B right at tick 5
and adjusted its timing near the far tree. The record reports far totals of **7,700 on C1
and 2,350 on C2** with this variant, versus 1,200 on C2 with a learned teacher.
These are reported far totals from a diagnostic, without a public five-seed archive.
They are neither replacements for D1 nor evidence of a general teacher advantage.

D1 keeps the original script. The diagnosis directly concerns neural imitation.
For the tabular clone, [BcAgent](../crates/gatherelay-learners/policies/baseline.rs) keeps the
last action for each state and takes the first legal action for an unseen state. Static analysis
suggests that for B, Right overwrites Left. B leaves at tick 5, one tick early. Both agents
then encounter unfamiliar states where the fallback (Up) can leave them stuck at the boundary.
This explains how the fixed-map failures could arise. The archive contains totals, not a
step-by-step trace of the clone.
C3–C5 use a reactive tutor, so changing cells also changes how demonstrations are produced.

## A finite-horizon cooperative game

For a fixed configuration, use the Dec-POMDP representation
$\langle I,S,(A_i),P,R,(O_i),Z,\rho_0,H\rangle$.

- **Agents and state.** Two agents share the grid. The state includes their positions and carried
  baskets, fruit and regrowth, ground baskets with dropper history, the layout and episode counters.
  Exact replay also requires the simulator’s random state.
- **Initial distribution.** Both agents start at camp. C1 and C2 fix the trees. C3 to C5 sample
  tree locations at preset Manhattan distances from camp. The camp stays at the same coordinate.
- **Actions and transition.** Both submit an action from the [eight-action vocabulary](ENVIRONMENT.md#rules)
  each tick. The simulator resolves them sequentially in agent order on C1 and C2 and in seeded
  random order on C3 to C5. Competing actions can therefore have different outcomes.
- **Reward.** Both receive the value deposited at camp. The simulator rounds the remaining fruit
  at every drop. The binary benchmark verdict is evaluated separately from this reward.
- **Observations.** The observation function maps the current state to each gatherer’s own view.
  The actors can respond to one another through observable behaviour. Explicit markers are disabled.
  The tutor can see more during demonstrations. The neural baseline’s critic can use global state during training.
- **Horizon.** Benchmark episodes end at exhaustion or the cycle limit and truncate at 300 ticks.
  The arena player continues to tick 300 even if the remaining score cannot change.

### What changes in thick fog?

![Illustrative C3 view. Both trees are landmarks. A sees the basket and B nearby. The camp is outside A's window, so the direct bearing is hidden.](images/observation.svg)

Both trees remain landmarks. Baskets and teammates are visible within three cells along each axis.
On C3 through C5, the simulator suppresses the explicit camp bearing outside this window.
The raw feature vector still contains position information. A learner may infer a route from
coordinates or landmarks. A hidden bearing alone does not establish that the policy uses memory.

The [feature map](ENVIRONMENT.md#observations) distinguishes the Python observation from the
relative keys used by some benchmark learners. Report the interface used when comparing methods.

## Which comparisons are informative?

**Longer routes.** C1 and C2 keep the map fixed. They change distance, grid width and the
tabular demonstration budget. C4 and C5 keep the same default training budgets while moving
the far tree from twelve to sixteen steps. Both grid geometry and reference yield change.

**Layout variation.** C1 and C3 keep the same distance. The change also affects the tutor,
conflict order and available cues. The [Monte-Carlo comparison](BENCHMARK.md#same-verdict-different-recovery)
describes the combined effect. Training and evaluation sample the same 16 possible layouts per redrawn cell.
Equal seed IDs do not guarantee paired exam layouts.
The camp stays fixed, so the neural actor’s coordinates provide a cue unavailable in relative tabular keys.
C5 was selected after observing Monte-Carlo failures and is exploratory.

**Coordination.** The trial totals establish that a relay occurred and fruit was delivered.
They cannot identify the convention used by the agents. To study timing or role specialisation,
inspect the sequence of actions in a replay. The [README animation](ARENA.md#the-readme-film) shows a trained
SARSA team on C1, seed 11, during exam episode 0.

## What remains open

D1 supplies no matched no-demonstration control, cross-play with independently trained partners,
or split of mutually exclusive training and test layouts. Claims about spontaneous discovery,
adaptation to unfamiliar partners or transfer to unseen layouts would require separate evidence.
The [arena measurements](BENCHMARK.md#arena-results) use different conditions and stay outside D1.

## Related cooperative environments

In [Level-Based Foraging](https://github.com/semitable/lb-foraging), agents can combine
their levels to collect food. [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai)
asks partners to divide kitchen tasks, while [SMAC](https://arxiv.org/abs/1902.04043)
studies unit coordination under local observation. Gatherelay focuses on when to switch
carriers after pickup. Each uninterrupted leg changes how much fruit reaches camp.

## Reading on evaluation

- Gorsane et al. (2022), [Towards a Standardised Performance Evaluation Protocol for Cooperative MARL](https://proceedings.neurips.cc/paper_files/paper/2022/file/249f73e01f0a2bb6c8d971b565f159a7-Paper-Conference.pdf).
  Use this to examine the choice of training runs, evaluation protocol and reporting conventions.
- Agarwal et al. (2021), [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264).
  Useful context for uncertainty with few independent runs. The D1 figures display individual
  seeds and descriptive totals. They make no significance or superiority claim.
