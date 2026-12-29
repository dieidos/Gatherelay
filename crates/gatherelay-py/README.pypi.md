# Gatherelay

**Two agents, no channel, a basket to relay.**

Gatherelay is a cooperative multi-agent reinforcement learning (MARL) environment and benchmark. Can two agents repeat a relay they’ve seen when the route doubles in length or the map changes every episode?

[Watch a relay](https://github.com/dieidos/Gatherelay/blob/v0.1.1/README.md#watch-a-relay) · [See the results](https://github.com/dieidos/Gatherelay/blob/v0.1.1/README.md#what-the-reference-learners-achieved) · [Research](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/RESEARCH.md) · [Protocol](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md) · [Plug in your agent](https://github.com/dieidos/Gatherelay/blob/v0.1.1/README.md#plug-in-your-agent)

![SARSA in C1. The bear and panda take turns carrying a basket from the far tree to camp.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/relay.gif)

*[Expert arena](https://risen-learning.com/en/arena/?mode=expert) · SARSA · C1 · Seed 11 · Exam episode 0 · Steps 13–31*

The number beside the cherries shows the fruit left at each drop. The bear and panda exchange the basket five times and deliver **77 fruit** to camp.
A single carrier would deliver zero.

## Watch a relay

![Install Gatherelay, then play the C1 tutor demo and open its replay, or connect a Python agent through PettingZoo.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/start-light.svg)

Use Python 3.10+ in a virtual environment. The recorded demo runs locally on CPU.
No account or API key is required.

```bash
pip install gatherelay
gatherelay play --cell C1
gatherelay viz
```

The local player opens your latest replay. Select a model to browse its recorded games.
The tutor delivers **149 far fruit** across all harvests.
The [arena film](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/ARENA.md#the-readme-film) above shows a trained SARSA team instead.

**Install from source**

With Git, Rust 1.92+ and an active Python 3.10+ virtual environment, run:

```bash
git clone https://github.com/dieidos/Gatherelay.git
cd Gatherelay
pip install ./crates/gatherelay-py
```


## The verdict

Bring home fruit from the near tree **and** relay fruit from the far tree to camp.
Only deposits earn reward. The farther one agent carries a basket, the faster it loses fruit.
A handoff resets fatigue while preserving the remaining fruit. Here’s the arena’s four-step example.

![The arena’s four-step example. One carrier retains about 4% of the fruit. Alternating carriers retains about 45%.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/relay.svg)

**Why does the first C1 basket deliver exactly 77?**

The illustration shows the continuous decay curve. C1 takes six steps and rounds after each leg.
For each uninterrupted leg of length `d`, the simulator updates the basket value `v` at drop time.

`v_next = round(v × exp(−0.2 × d²))`

One carrier loses the entire basket because `255 × exp(−0.2 × 6²)` rounds to zero.
With a handoff after each step, the successive values are **255 → 209 → 171 → 140 → 115 → 94 → 77**.
Picking your own basket back up restores your fatigue. See the [rules](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/ENVIRONMENT.md#how-a-handoff-works)
and the [chain calculation](https://github.com/dieidos/Gatherelay/blob/v0.1.1/crates/gatherelay/envs/gatherelay/chain.rs).


## Four levels of difficulty

![C1 and C2 follow marked trails. C3 and C4 repeat those distances in thick fog.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/cells.svg)

**Read across** to double the distance from six to twelve steps. **Read down** to redraw the map
on every reset. In fog, both trees remain visible, but agents lose the bearing to camp outside local vision. The [research benchmark](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#the-cells)
adds **C5**, a sixteen-step relay in thick fog.

## What the reference learners achieved

**When can a team copy the tutor?** We predicted that tabular behavioural cloning would pass
the fixed maps C1 and C2 and fail on C3 and C4. The [archived trials](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#predictions-and-observations)
reversed all four predictions. The clone also passed C5, where we had made no prediction.

![At camp B sees the same input twice. At tick 5 A deposits and B is told to move left. At tick 6 A is empty-handed and B is told to move right.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/tutor-ticks.svg)

The scripted tutor asks for two actions from one input. A deterministic policy without memory
cannot copy both. The tabular clone keeps the last action. [Reading the code](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/RESEARCH.md#two-ticks-at-camp)
suggests B leaves one tick early and both agents get stuck. In a separate neural experiment,
changing the timing restored a relay.

### Risen Learning and D1 · Two separate campaigns

**Risen Learning passed all 25 trials** in a [separate campaign](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/ARENA.md#external-campaign).
The five open implementations in [D1](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#campaign-d1) account for **125 trials**.
The campaigns used different protocols, so these results cannot establish a ranking across campaigns.

Each dot represents one trained team. A filled dot means the team delivered near fruit and
relayed far fruit across 50 exam episodes. The deliveries can occur in different episodes.

![Successful trials out of five on C1 to C5. Risen Learning, separate campaign: 5, 5, 5, 5, 5. D1: Q-learning 3, 0, 0, 0, 0. SARSA 4, 4, 0, 0, 0. Monte-Carlo 5, 1, 5, 1, 2. Behavioural cloning 0, 0, 5, 5, 5. Neural BC + brief PPO 2, 1, 5, 0, 0.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/d1.svg)

*D1 seeds from left to right — 11, 42, 97, 123, 777. At least three successes pass a cell.
On each fixed map the tabular clone repeats one deterministic outcome across all five seeds.*

### What does a win hide?

On C3, three D1 methods passed **5/5**. What share of the reference harvest did each relay?
Behavioural cloning recovered **43.6%**, Monte-Carlo **19.6%** and the neural clone with brief PPO **10.8%**.

![Relay shares on C1 to C5. Risen Learning, separate campaign: 100%, 48%, 29%, 17%, 15%. D1: Q-learning 60%, 0%, 0%, 0%, 0%. SARSA 80%, 74.4%, 0%, 0%, 0%. Monte-Carlo 90%, 18.8%, 19.6%, 0.7%, 1.3%. Behavioural cloning 0%, 0%, 43.6%, 40.6%, 31.5%. Neural BC + brief PPO 40%, 18.8%, 10.8%, 0%, 0%.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/d1-recovery.svg)

*Each bar runs from 0 to 100%. The [relay share](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#two-outcomes-from-the-same-exam)
pools fruit totals over five seeds in D1. Risen Learning percentages are shown as published.
The reference assumes one-cell legs and ignores the 300-tick
limit, so 100% may be out of reach. Bars measure fruit, not episode success.
Blue marks fixed maps and purple marks redrawn maps. Q-learning uses optimistic initialisation (Q₀ = 1).*

D1 describes five implementations and cannot rank algorithms. [Neural BC + brief PPO](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/REPRODUCIBILITY.md#neural-bc-and-brief-ppo)
uses one PPO update cycle on C1–C2 and six on C3–C5. The designers selected C5 after observing
Monte-Carlo failures, so its result there is exploratory.
All methods saw demonstrations, so D1 cannot establish unaided discovery.

[Archive history](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/REPRODUCIBILITY.md#archive-history) explains why the figures include 25 previously
withdrawn cloning trials. A separate [SARSA(λ) report](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#evidence-outside-d1)
describes passes on all five cells. Its per-seed records are unavailable.

## Reproduce a trial

![One trial trains a fresh learner and evaluates the frozen policy over 50 episodes. Both delivery totals must be positive. Three trials out of five pass the cell.](https://raw.githubusercontent.com/dieidos/Gatherelay/v0.1.1/docs/images/protocol.svg)

To inspect one of the five trials behind Monte-Carlo’s 90% on C1, use seed 11. Run from the repository root.

```bash
cargo cooperation --model mc --cell C1 --seed 11
```

```text
RESULT: near=50 far=3850 (REL 3850) W
```

The [archived trial](https://github.com/dieidos/Gatherelay/blob/v0.1.1/bench/results/D1_v1/mc_C1_11.json) uses a reference of 7,700 far fruit across 50 exam episodes.
The team relayed 3,850 of them, so its share is **50%**. The two positive totals earn a trial win.
They can come from different episodes.

[Read one trial](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/REPRODUCIBILITY.md#reading-one-trial) · [Explore D1 in a notebook](https://github.com/dieidos/Gatherelay/blob/v0.1.1/examples/explore_results.ipynb) · [Verify the figures](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#verify-the-archive) · [Run a campaign](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#run-a-new-experiment)

## Plug in your agent

The [PettingZoo Parallel API](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/ENVIRONMENT.md#pettingzoo-mapping) wraps the Rust simulator.
Start with a random policy. Each agent receives 22 features and an action mask.
Use the mask to choose among eight actions and send both decisions in the same step.
Run the example from the repository root, or copy the PettingZoo loop below after installation.

```bash
python examples/first_agent.py
```

**Open the PettingZoo loop**

```python
import gatherelay

env = gatherelay.make("Gatherelay-C1-v1")
observations, infos = env.reset(seed=11)
while env.agents:
    actions = {
        agent: env.action_space(agent).sample(infos[agent]["action_mask"])
        for agent in env.agents
    }
    observations, rewards, terminated, truncated, infos = env.step(actions)
env.close()
print(env.scorecard()["score"])
```

Replace the sampler in [first_agent.py](https://github.com/dieidos/Gatherelay/blob/v0.1.1/examples/first_agent.py) with your policy.
For decentralised execution, give each actor only its own observation and mask.
A single rollout is a smoke test. Use the evaluation harness for a benchmark result.


### Take a learner through the exam

[custom_learner.py](https://github.com/dieidos/Gatherelay/blob/v0.1.1/examples/custom_learner.py) learns from completed trajectories. Each gatherer
runs in its own Python process. After installing the package, try one seed from the repository root.

```bash
gatherelay exam --agent "python examples/custom_learner.py" --cells C1 --seeds 11
```

Open the scorecard at the path printed by the command. This is a local integration example.
The [full protocol](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/BENCHMARK.md#protocol) requires five training seeds per cell.

- [Connect a learner](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/ENVIRONMENT.md#four-ways-in) in Python, Rust, JavaScript or another language.
- [Play a language model](https://github.com/dieidos/Gatherelay/blob/v0.1.1/crates/gatherelay-py/README.md#play-a-language-model) with your own API key.
- [Contribute a result](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/CONTRIBUTING.md#announce-a-result) with a reproducible claim.

**Reference learners and Rust commands**

| Learner | Kind |
|---|---|
| `baseline` | one-step tabular Q-learning |
| `mc` | Monte-Carlo, whole-trajectory credit |
| `sarsa` | on-policy TD |
| `qlambda` | Watkins Q(λ) |
| `sarsa-lambda` | SARSA(λ) |
| `actor-critic` | tabular actor-critic |
| `bc` | behavioural cloning from tutor demonstrations |
| `external` | adapter for your own process |

Run the neural BC + brief PPO implementation (archive ID `MAPPO`) with `cargo cooperation --model mappo --cell C1 --seed 11`. It uses a shared actor and a centralised critic.

```bash
cargo build --release
cargo test --workspace --release
```


## Research and related projects

- [Research questions](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/RESEARCH.md) describe what the actors can see and what D1 can establish.
- [Reproducibility and data dictionary](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/REPRODUCIBILITY.md) document the archived build, hyperparameters and JSON fields.
- [Contributing](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/CONTRIBUTING.md) explains how to submit an agent or report a measurement discrepancy.

Gatherelay runs locally without the [Risen Learning SDK](https://github.com/dieidos/Risen-Learning).
That SDK provides a shared Blackboard for agents. The benchmark disables explicit communication.
**Disclosure.** The team maintaining Gatherelay also develops Risen Learning. Its
[private learner](https://github.com/dieidos/Gatherelay/blob/v0.1.1/docs/ARENA.md#external-campaign) appears separately above the D1 results in both charts.
Installing the SDK does not provide that learner.

## Citation and licence

Cite [Gatherelay](https://github.com/dieidos/Gatherelay/blob/v0.1.1/CITATION.cff). For D1, include `Gatherelay-v1`, `Gatherelay-Bench-v1` and the [campaign manifest](https://github.com/dieidos/Gatherelay/blob/v0.1.1/bench/results/D1_v1/MANIFEST.json).

Gatherelay is licensed under [MIT](https://github.com/dieidos/Gatherelay/blob/v0.1.1/LICENSE-MIT) or [Apache-2.0](https://github.com/dieidos/Gatherelay/blob/v0.1.1/LICENSE-APACHE).
