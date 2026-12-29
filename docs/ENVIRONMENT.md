# Gatherelay: the environment

## How a handoff works

Harvest at a tree, carry the basket, then `Drop` it. A teammate on that square can `PickUp` the basket.
At camp, `Drop` deposits its remaining value as the team reward.

Each leg leaves `round(base × exp(−λ × d²))` fruit, where `d` counts steps by the current carrier.
A teammate starts at zero fatigue with the **remaining** fruit. Picking up your own basket restores your
previous fatigue and base value, so you gain nothing.

For the first far basket in C1, six one-step legs give `255 → 209 → 171 → 140 → 115 → 94 → 77`.
One six-step leg gives `round(255 × exp(−0.2 × 36)) = 0`.

## Rules

- **Actions (8):** `Up`, `Down`, `Left`, `Right`, `Harvest`, `Drop`, `PickUp`, `Mark`. Depositing is `Drop` on the camp
  cell while carrying.
- **Reward is purely sparse:** the deposit is the only rewarded event, with no step penalty.
- **`Mark`** writes a marker only under `CoopMode::SharedMemory`. Under the default, `TeamReward`, it does nothing, and
  the benchmark leaves it off.
- **Environment action mask:** an illegal action is a no-op, and the world says nothing about it.
- **Away from camp**, dropping an empty basket or dropping onto another basket discards the carried basket.
- **Trees:** the far tree regrows after each far-fruit deposit with its yield halved. The near tree does not regrow.

Read `oracle_far()` and `oracle_total()` at episode start, before yields change.
The far reference sums successive harvests with one-cell legs, rounding after each leg.
It ignores the time needed to return and collect each basket. A team may run out of its
300 ticks before reaching 100%, especially on C5. The [archived near-fruit discrepancy](REPRODUCIBILITY.md#reading-one-trial)
shows why the total should not be interpreted as a guaranteed upper bound.

## Configuration

| | Tutorial | Small | Medium | Full | Long |
|---|---:|---:|---:|---:|---:|
| far tree distance | 2 | 6 | 9 | 12 | 16 |
| width | 3 | 7 | 10 | 13 | 17 |

Shared by every preset: `height = 4`, `camp = (0,1)`, `near_tree = (2,1)`, `n_agents = 2`, `near_value = 2`,
`far_value = 255`, `lambda = 0.2`, `radius_vision = 3`, `max_steps = 300`, `max_cycles = 10`.

Set `camp_knowledge` to `Always` for a permanent bearing or `InVisionOnly` (default) for local vision.
Enable `randomize_layout` to redraw tree positions at fixed distances on reset. Use `coop_mode` to enable markers.

Optional: `season_cycle` hides a fruiting calendar, and `max_cycles` bounds regrowth.

## Observations

In the benchmark, both trees are landmarks at any distance. Ground baskets, teammates and
markers are filtered by a square window of radius three (Chebyshev distance). The agent always
knows its own position and carried basket in the raw structured observation. C1 and C2 supply
the camp bearing everywhere. In C3–C5 the explicit bearing is zero outside the window.
See the [C3 illustration](RESEARCH.md#what-changes-in-thick-fog).

### Python feature map

`env.observation_space(agent)` is a Gymnasium `Box` with shape `(22,)`, dtype `float32` and
bounds −1 to 32. The following slices use zero-based Python indexing.

| Slice | Contents |
|---|---|
| `0:3` | Carrying flag, normalised fatigue, bucketed fruit divided by eight. The last component can exceed one. |
| `3:7` | Agent column divided by width, first tree’s relative x and y divided by width, yield level. |
| `7:11` | Signed row offset from the camp axis divided by height, second tree’s relative x and y divided by width, yield level. |
| `11:14` | First sorted visible ground basket, encoded as presence and relative x and y divided by radius. |
| `14:17` | Visible teammate presence and relative centroid divided by radius. |
| `17:20` | First visible marker, encoded like a basket. Zero in the benchmark. |
| `20:22` | Signed x and y directions to camp. Both are zero at camp or when the bearing is unavailable. |

Trees are sorted by their relative tuples. Their slots do not identify near versus far.
Yield levels are normalised. Missing entity blocks are zero. The [encoder](../crates/gatherelay/envs/gatherelay/observation.rs)
and [Python binding](../crates/gatherelay-py/src/lib.rs) define the representation.
The benchmark driver can [remove absolute position](REPRODUCIBILITY.md#tabular-implementations)
before encoding an external learner’s input.

`env.action_space(agent)` is `Discrete(8)`. Read the binary mask from
`infos[agent]["action_mask"]` after reset and each step. The wire protocol instead supplies a list
of legal action indices. A given seed, configuration and action sequence replay identically.

`GameType::of(&config).summary()` states the game's dynamics, information, utility, horizons and channel.

## Four ways in

- **Python** — start with the [PettingZoo example](../examples/first_agent.py).
- **Rust or [WebAssembly](../crates/gatherelay-wasm/README.md)** — use `gatherelay::play` for local views each tick.
- **Rust learner** — implement the socket below to train inside the benchmark.
- **External process** — exchange JSON over the [wire protocol](#the-wire-protocol).

### The `Learner` socket

Implement `Learner` (`crates/gatherelay/policies/plug.rs`), add an empty `impl Instrumented for Mine {}`, and you have a
`Plugged` the bench can seat. Three methods have no default body:

- `decide(percept, legal)` chooses a training action with exploration.
- `greedy(percept, legal)` chooses an exam action with ε = 0.
- `observe(percept, action, reward, next, …)` receives a transition with the unshaped reward.

`Percept` carries the same instant twice: `obs`, a structured observation, and `features`, contiguous floats.

### The wire protocol

For a complete example see the [Python learner](../examples/custom_learner.py) and
[submission instructions](CONTRIBUTING.md#enter-a-learner).

`gatherelay::agent_protocol` is line-delimited JSON on stdin and stdout. Anything else your program says goes to stderr.

```bash
cargo run -p gatherelay-harness --bin cooperation -- --model external --cell C1 --seed 11 --json --agent "python my_agent.py"
```

`AGENT_PROTOCOL` is 2. At `hello` the driver sends the action names. A v2 reply enables the structured
observation (`WireObs`) on each `act`. Python learners can request it with `wants_obs = True`.
The abbreviated message below omits the feature values and one tree.

```json
{"t":"act","features":[],"legal":[0,3,4],"exam":true,
 "obs":{"cell":7,"carrying":{"fruit":9,"carried":3},
        "trees":[{"dx":2,"dy":0,"remaining":4}],"baskets":[],"teammates":[{"dx":1,"dy":1}],
        "markers":[],"camp":{"dx":-1,"dy":0},"camp_dist":5}}
```

**A protocol violation aborts the arm; it never becomes a figure.** Chatter on stdout, an action outside the mask, a
hang or a crash stops the run rather than substituting an action. `crates/gatherelay-harness/bin/wire_agent.rs` is the
reference agent.

### Conformance checks

`gatherelay::conformance` runs on your machine: `api_check`, `seed_check`, `max_cycles_check` and `learner_check`. Each
answers `audited` or `refused`, and a refusal names its clause, its agent and its value. It checks a contract, never a
performance.

## PettingZoo mapping

| PettingZoo Parallel | `MultiAgentEnv` | |
|---|---|---|
| `reset(seed)` | `reset(seed: Option<u64>)` | observations are per-agent and local |
| `step(actions)` | `step(&HashMap<AgentId, usize>)` | terminations and truncations are separate |
| `agents` | `0..n_agents()` | |
| `action_space(agent)` | `action_space(agent)` | |
| `observation_space(agent)` | `observation_space(agent)` | |
| `state()` | `get_global_state()` | for centralised critics, never for actors |
| *none* | `record_frame()` | opt-in replay serialisation |

## Versions of the world

The world's version is `SEMANTICS` in `crates/gatherelay/semantics.rs`, now `Gatherelay-v1`. It travels in every
reading.

**If a witness playthrough changes, the semantics has changed.** The transcripts in
`crates/gatherelay/envs/gatherelay/playthroughs/` define the world operationally, tick by tick.

Bump the version for changes to rules, learner inputs, tick resolution order or existing preset geometry.
Renames, bit-identical optimisations and new presets leave the version unchanged.

`cooperation --verdict-from <dir>` refuses a directory that mixes two semantics, or two backends (`cpu`, `gpu`).

In `Gatherelay-v1`, carrier fatigue drives decay and only deposits earn rewards. Episodes end at
`max_cycles` or exhaustion and truncate at `max_steps`. Actions resolve sequentially in agent order or
seeded order, depending on scenario. The benchmark disables the marker channel.

Known limits of `v1`

- `reset(seed)` sets the environment RNG state to `seed | 1`. Seeds `2k` and `2k+1` (e.g. 42 and 43)
  start the same stream. Use distinct odd seeds for new runs. D1’s five seeds map to distinct states.

- With seeded random conflict order, the winner of a conflict in opening ticks depends on bit 7 of the seed, and all five canonical seeds have it clear.
- The carried-basket feature is not scaled like its neighbours: it can leave the `[-1, 1]` range the others keep.

## External agents and trust

External processes see the exam flag. The protocol cannot prevent learning during the exam
or communication through files or other side channels. External results depend on the
[submitter’s declaration](CONTRIBUTING.md) unless independently audited.

## Switches

`GATHER_*` environment variables tune experiments; [`bench/HATCHES.md`](../bench/HATCHES.md) declares each one. They are
read through `gatherelay::hatch`, which refuses an unknown value rather than falling back silently.

See the [benchmark](BENCHMARK.md) for demonstration budgets and evaluation criteria.

## Options of `gatherelay play` not shown by `--help`

Install the optional [language-model dependencies](../crates/gatherelay-py/README.md#play-a-language-model) for API play.
`--help` shows what a first game needs. With `--llm`, a game takes the conditions of the arena's page: intentions, the
world's laws, the tutor's demonstrations (none on C5), each seat its own plan, low effort, both seats asked at once. The
map stays yours, with a fixed seed; `--parity` draws one as the arena does. These options remain for the other conditions:

| Option | Effect |
|---|---|
| `--provider`, `--base-url`, `--effort` | which service answers, and at what effort |
| `--seat-by`, `--seat-calls`, `--memory`, `--plan-max`, `--jokers` | how a seat decides, its budget, what it remembers, its plan length, the tutor's gestures it may ask for |
| `--per-seat`, `--laws`, `--demos`, `--nonce` | one lever of `--parity` at a time |
| `--team-plan`, `--lesson`, `--seat` | your own plan, a lesson played against a witness, your seat in `--track human` |
| `--dry`, `--quiet` | no model and the first legal action, or fewer messages |

`gatherelay report`, `check` and `mcp` are hidden in the same way: the scorecards of a folder side by side, the arena's
contract on this wheel, and a local MCP server for the coordinated track.

## External command contract

Use `--model external --cell C1 --seed 11 --json --agent "python my_agent.py"` for a
single trial. A missing command or missing JSON output flag is an error. For arguments
containing spaces, pass the entire command as one JSON array argument, for example
`'["python","agents/my learner.py"]'` in PowerShell or Bash. The adapter starts the process directly.

`--model risen-learning` resolves the command from `--agent`, then
`GATHER_RISEN_LEARNING_AGENT`, then `rire-agent` on PATH. The result keeps model `EXT` and
records the declared name separately. This is a label, not authentication. Record the
executable fingerprint separately. Keep credentials out of command arguments and manifests.
