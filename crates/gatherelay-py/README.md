# Gatherelay

**Two agents, no channel, a basket to relay.**

Gatherelay is a cooperative multi-agent reinforcement learning (MARL) environment
and benchmark. Two agents take turns carrying a basket back to camp. The longer
one agent carries it, the more fruit it loses. Can the team still coordinate
when the route doubles in length or the map changes?

[Watch a relay](https://risen-learning.com/en/arena/?mode=expert) · [Explore the results](https://github.com/dieidos/Gatherelay#what-the-reference-learners-achieved)

## Watch a replay

Use Python 3.10+ in a virtual environment. The recorded demo runs locally on CPU
without an account or API key.

```bash
pip install gatherelay
gatherelay play --cell C1
gatherelay viz
```

Your browser opens a local replay. Watch the two agents hand off the basket
and deliver **149 fruit from the far tree** across the full tutor demonstration.

### Find earlier games

`gatherelay viz` opens the newest replay first. Choose a model to switch games.
Select a model, then choose one of its recorded games. The history includes wins and losses.
Interrupted attempts stay on disk and are omitted from the player.

```bash
gatherelay viz --remember ./old-replays ./another-folder
gatherelay viz
gatherelay viz ./replays --no-open
```

The player reads the current `replays` folder and directories remembered by
`play` or `viz --remember`. Only directory paths are saved in
`~/.gatherelay/replay-dirs.txt`. Remove a line to forget a folder. Set
`GATHERELAY_HOME` to use a separate history. Pass files or folders explicitly
to limit the selection. The generated offline HTML includes every selected replay.
Run `viz` again after a new game to refresh the page.

## Connect a Python policy with PettingZoo

This example samples a legal action for each agent through the PettingZoo Parallel API.

```python
import gatherelay

env = gatherelay.make("Gatherelay-C1-v1", render_mode="human")
observations, infos = env.reset(seed=11)

while env.agents:
    actions = {agent: env.action_space(agent).sample(infos[agent]["action_mask"]) for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)

env.close()
print(env.scorecard())
```

The ids run from `Gatherelay-C1-v1` to `Gatherelay-C5-v1`, and `v1` is the version of the world. `render_mode="human"`
opens the replay at `close()`, and `"ansi"` returns the grid as text.

The legal-action mask is in `infos[agent]["action_mask"]`. An illegal action is a no-op, and the world says nothing about
it. Missing agent actions default to index 0 (up), subject to the mask.
`VecGatherelay` is an experimental batched observation API. It does not return rewards,
termination flags or action masks. Use the Parallel API for training.

## Evaluate your learner

The [custom learner example](https://github.com/dieidos/Gatherelay/blob/main/examples/custom_learner.py)
requires a checkout of the [repository](https://github.com/dieidos/Gatherelay). From its root, run one seed on C1.

```bash
gatherelay exam --agent "python examples/custom_learner.py" --cells C1 --seeds 11
```

The printed path points to a local, unsigned scorecard.
Remove the two filters for the default C1–C5 exam with five seeds.
For your own importable class use `--agent "python -m gatherelay.seat my_module:MyLearner"`.

## Play a language model

```bash
pip install "gatherelay[llm]"
gatherelay play --cell C1 --llm claude-haiku-5-5
```

This uses a paid API. Set `ANTHROPIC_API_KEY` for Claude or `OPENAI_API_KEY` for OpenAI.
If the key is missing, the CLI prompts for it with hidden input.

While the model plays, the terminal draws the map.

Your own learner, in any language, plays with `--marl "python my_agent.py"`.

## More commands

Use `gatherelay teach` to supply demonstrations, `gatherelay report` to compare local scorecards
and `gatherelay check` to verify the installation. For a local MCP server, install
`pip install "gatherelay[mcp]"` and run `gatherelay mcp`.

## Benchmark results

[Explore the two campaigns](https://github.com/dieidos/Gatherelay#what-the-reference-learners-achieved).
D1 contains 125 archived trials across five open implementations and five levels.
[Risen Learning](https://github.com/dieidos/Gatherelay/blob/main/docs/ARENA.md#external-campaign)
passed all 25 trials in a separate campaign. The protocols differ, so the results
cannot establish a ranking across campaigns.

## Links

- [Repository and results](https://github.com/dieidos/Gatherelay)
- [The environment](https://github.com/dieidos/Gatherelay/blob/main/docs/ENVIRONMENT.md)
- [The benchmark](https://github.com/dieidos/Gatherelay/blob/main/docs/BENCHMARK.md)
- [Research and reproducibility](https://github.com/dieidos/Gatherelay/blob/main/docs/REPRODUCIBILITY.md)
- [Arena evidence and limitations](https://github.com/dieidos/Gatherelay/blob/main/docs/ARENA.md)

## Licence

Gatherelay is available under MIT or Apache-2.0. It runs independently of the [Risen Learning SDK](https://github.com/dieidos/Risen-Learning).

### Reading a local run

C5 has no tutor demonstrations. On C5, `--parity` keeps separate plans, laws and
a fresh seed but omits demos. Do not pool it with a campaign that uses demos.
The scorecard distinguishes explicit `effort_requested` from `effort_sent`
by the adapter. Neither field measures the provider's actual compute.
A 150-call seat budget excludes the initial planning request and SDK retries.

The viewer labels a spent duo budget and a refused plan separately. Interrupted
attempts stay on disk. Use `gatherelay report replays` to audit all scorecards.
