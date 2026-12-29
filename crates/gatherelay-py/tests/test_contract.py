"""THE PYTHON CONTRACT, ASSERTED BY PETTINGZOO'S OWN SUITE.

`docs/ENVIRONMENT.md` §6 has carried a PettingZoo correspondence table "declared
normative" since it was written, and admitted in the same breath that **nothing
enforced it: no test, no CI step**. This file is that step.

It is deliberately NOT a re-implementation of the checks. `parallel_api_test`
and `parallel_seed_test` are imported from PettingZoo, so what passes here is the
field's own definition of the contract and not ours. *A conformance suite written
by the thing being tested measures its author's intentions.*

Run:

    maturin build --release --manifest-path crates/gatherelay-py/Cargo.toml -o dist
    pip install dist/*.whl 'pettingzoo>=1.24' pytest
    pytest crates/gatherelay-py/tests
"""

import gatherelay
import numpy as np
import pytest
from pettingzoo.test import parallel_api_test, parallel_seed_test

from gatherelay import SEMANTICS, GatherelayParallelEnv, VecGatherelay

PRESETS = ["tutorial", "small", "medium", "full", "long"]


# ── The field's own definition of the contract ──────────────────────────────


@pytest.mark.parametrize("preset", PRESETS)
def test_parallel_api(preset):
    """PettingZoo's Parallel API, on every preset a published cell is built on."""
    parallel_api_test(GatherelayParallelEnv(preset=preset), num_cycles=200)


def test_parallel_seed():
    """Two instances, one seed, the same trajectory — the property the whole
    bench rests on, asserted here by PettingZoo rather than by us."""
    parallel_seed_test(lambda: GatherelayParallelEnv(preset="small"))


# ── What is ours to promise ─────────────────────────────────────────────────


def test_the_mask_rides_in_infos_and_is_not_advice():
    """The mask is the one thing on the hot path.

    An `int8` buffer of `n_actions`, what `Discrete.sample` requires. Without
    it a Python agent elects illegal actions the world turns into no-ops, and
    its curve collapses for a reason invisible in its own code.
    """
    env = GatherelayParallelEnv(preset="small")
    _, infos = env.reset(seed=11)
    for agent in env.agents:
        mask = infos[agent]["action_mask"]
        assert mask.dtype == np.int8
        assert mask.shape == (env.action_space(agent).n,)
        assert mask.sum() > 0, "an agent with no legal move has nothing to decide"
        assert set(np.unique(mask)) <= {0, 1}


def test_observations_belong_to_the_declared_space():
    """The assertion `check_env` exists for, applied to what actually comes out."""
    env = GatherelayParallelEnv(preset="small")
    obs, _ = env.reset(seed=11)
    while env.agents:
        for agent, o in obs.items():
            space = env.observation_space(agent)
            assert space.contains(o), f"{agent}: {o} is not in {space}"
        actions = {a: 0 for a in env.agents}
        obs, _, _, _, _ = env.step(actions)


def test_the_spaces_are_the_same_objects_across_calls():
    """PettingZoo asserts identity, not equality — a fresh object per call would
    make a consumer key a policy on something that changes under them."""
    env = GatherelayParallelEnv(preset="small")
    env.reset(seed=11)
    a = env.agents[0]
    assert env.observation_space(a) is env.observation_space(a)
    assert env.action_space(a) is env.action_space(a)


def test_the_package_and_the_world_carry_ONE_version():
    """A wheel that named itself differently from what every published reading
    is stamped with would give two answers to *which world produced this figure*."""
    env = GatherelayParallelEnv(preset="small")
    assert env.semantics == SEMANTICS
    assert env.metadata["name"] == SEMANTICS
    assert SEMANTICS.startswith("Gatherelay-v")


def test_step_before_reset_is_refused_rather_than_advanced():
    env = GatherelayParallelEnv(preset="small")
    with pytest.raises(RuntimeError):
        env.step({})


def test_narrowing_max_cycles_actually_shortens_the_episode():
    """`parallel_api_test` writes this attribute, and an environment whose
    bound cannot be narrowed is refused.

    It is asserted to BITE, not merely to be writable: a setter that stored the
    number without shortening anything would pass a `getattr` check and fail the
    only thing the attribute is for.
    """
    env = GatherelayParallelEnv(preset="long")
    env.max_cycles = 5
    assert env.max_cycles == 5
    env.reset(seed=11)
    ticks = 0
    while env.agents and ticks < 50:
        env.step({a: 0 for a in env.agents})
        ticks += 1
    assert ticks <= 5, f"the bound was set to 5 and the episode ran {ticks} ticks"


@pytest.mark.parametrize("value", [0])
def test_an_impossible_bound_is_refused(value):
    env = GatherelayParallelEnv(preset="small")
    with pytest.raises(ValueError):
        env.max_cycles = value


def test_an_unknown_preset_names_the_ones_that_exist():
    """A refusal that does not say what IS accepted sends the reader to the source."""
    with pytest.raises(ValueError) as e:
        GatherelayParallelEnv(preset="enormous")
    assert "tutorial" in str(e.value)


# ── The vectorised mode — EnvPool's shape ───────────────────────────────────


def test_the_vector_steps_n_worlds_in_one_crossing():
    v = VecGatherelay(4, "small")
    flat = v.reset(11)
    assert flat.dtype == np.float32
    # 4 worlds × 2 agents × 22 features, world-major.
    assert flat.shape == (4 * 2 * 22,)
    out = v.step(np.zeros(4 * 2, dtype=np.int64))
    assert out.shape == flat.shape


def test_the_vector_refuses_the_wrong_action_count():
    """A silently truncated action buffer would step some worlds and not
    others, and return a shape that looks right."""
    v = VecGatherelay(3, "small")
    v.reset(11)
    with pytest.raises(ValueError):
        v.step(np.zeros(3, dtype=np.int64))
    for value in (-1, 999):
        with pytest.raises(ValueError, match="action index"):
            v.step(np.full(6, value, dtype=np.int64))


def test_the_vector_keeps_its_worlds_independent():
    """THIS TEST FIRST ASSERTED THE WRONG THING, AND THE WORLD SAID SO.

    It began as *"two seeds must give two different first observations"* and
    failed: the presets carry ``randomize_layout = false``, so **the seed draws
    nothing at reset** and two worlds start bit-identical. That is a measured
    property of this world, not a defect of the vector — the benchmark
    documents the same fact, five seeds giving five bit-identical villages on a
    non-randomising cell.

    => What a vector must actually guarantee is INDEPENDENCE: stepping the
      worlds apart must move them apart. *A test that asserts what a component
      does not promise fails for a true reason and teaches the wrong lesson.*
    """
    v = VecGatherelay(2, "medium")
    flat = v.reset(11)
    first, second = flat[: 2 * 22], flat[2 * 22 :]
    assert np.array_equal(first, second), (
        "the presets do not randomise their layout, so two worlds start alike; "
        "if this ever diverges, the world gained a draw at reset and this test "
        "is the place that says so"
    )

    # Now drive them apart: world 0 moves, world 1 does not.
    out = v.step(np.array([1, 1, 0, 0], dtype=np.int64))
    moved, still = out[: 2 * 22], out[2 * 22 :]
    assert not np.array_equal(moved, still), (
        "two worlds given different actions returned the same observation — "
        "they share state, and a vector of one world reported as n is worse "
        "than no vector at all"
    )


def test_a_vector_of_zero_worlds_is_refused():
    with pytest.raises(ValueError):
        VecGatherelay(0, "small")


def test_the_package_has_one_version():
    from importlib.metadata import version

    assert gatherelay.__version__ == version("gatherelay")


def test_a_cell_of_the_bench_is_an_environment():
    env = gatherelay.GatherelayParallelEnv(cell="C1")
    env.reset(seed=11)
    assert env.agents
    with pytest.raises(ValueError):
        gatherelay.GatherelayParallelEnv(cell="nope")
    with pytest.raises(ValueError):
        gatherelay.GatherelayParallelEnv(preset="small", cell="C1")


@pytest.mark.parametrize("cell", ["C1", "C2", "C3", "C4", "C5"])
def test_a_cell_plays_the_same_world_as_the_game(cell):
    """The same cell, seed and actions give the same deposits through both doors."""
    actions = ["right", "harvest", "right", "left", "drop", "pick_up", "up", "down"]
    index = {name: i for i, name in enumerate(["up", "down", "left", "right", "harvest", "drop", "pick_up", "mark"])}
    env = gatherelay.GatherelayParallelEnv(cell=cell)
    _, infos = env.reset(seed=11)
    game = gatherelay.Game(cell, 11)
    banked = 0.0
    for tick in range(290):
        if not env.agents or game.done:
            break
        a0, a1 = actions[tick % len(actions)], actions[(tick + 3) % len(actions)]
        chosen = dict(zip(env.agents, (index[a0], index[a1])))
        _, rewards, _, _, infos = env.step(chosen)
        banked += sum(rewards.values())
        game.step(a0, a1)
    score = game.score()
    assert banked == pytest.approx(score["near"] + score["far"])
