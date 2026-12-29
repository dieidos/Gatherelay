"""The PettingZoo face of the world: ``make``, the Parallel API, rendering and the scorecard.

The world, the encoder and the mask are Rust. Rendering and the scorecard replay the same actions
through ``Game``, which holds the rules: nothing here computes a score.
"""

import json
import os
import re
import tempfile
import types

import numpy as np
from gymnasium import logger
from pettingzoo import ParallelEnv

from . import gatherelay_py as native
from .game import Game
from .terminal import grid


class GatherelayParallelEnv(ParallelEnv):
    metadata = {"render_modes": ["ansi", "human"], "name": native.SEMANTICS, "is_parallelizable": True}

    def __init__(self, preset=None, max_cycles=None, cell=None, render_mode=None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unknown render_mode `{render_mode}`: choose from {self.metadata['render_modes']}")
        if render_mode is not None and cell is None:
            raise ValueError("rendering needs a `cell`: only a cell has a replay")
        self._env = native.GatherelayParallelEnv(preset=preset, max_cycles=max_cycles, cell=cell)
        self.cell = cell
        self.render_mode = render_mode
        self.spec = None
        self._seeds = np.random.default_rng()
        self._seed = None
        self._played = []
        self._game = None
        self._replayed = 0
        self._opened = False

    def __getattr__(self, name):
        # `state` and `semantics` are the native environment's.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._env, name)

    def __repr__(self):
        return repr(self._env)

    @property
    def unwrapped(self):
        return self

    @property
    def max_cycles(self):
        return self._env.max_cycles

    @max_cycles.setter
    def max_cycles(self, value):
        self._env.max_cycles = value

    @property
    def agents(self):
        return self._env.agents

    @property
    def possible_agents(self):
        return self._env.possible_agents

    @property
    def num_agents(self):
        return self._env.num_agents

    @property
    def max_num_agents(self):
        return self._env.max_num_agents

    @property
    def observation_spaces(self):
        return {a: self._env.observation_space(a) for a in self.possible_agents}

    @property
    def action_spaces(self):
        return {a: self._env.action_space(a) for a in self.possible_agents}

    def observation_space(self, agent):
        return self._env.observation_space(agent)

    def action_space(self, agent):
        return self._env.action_space(agent)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._seeds = np.random.default_rng(seed)
        else:
            seed = int(self._seeds.integers(2**63))
        self._seed = seed
        self._played = []
        self._game = None
        self._replayed = 0
        self._opened = False
        return self._env.reset(seed=seed, options=options)

    def state(self):
        return self._env.state()

    def step(self, actions):
        if self._seed is not None and not self.agents:
            return {}, {}, {}, {}, {}
        result = self._env.step(actions)
        # An agent given no action takes action 0: the native step's own rule.
        self._played.append(tuple(int(actions.get(agent, 0)) for agent in self.possible_agents))
        return result

    def _replayed_game(self):
        """The same actions through ``Game``, only when a render or a scorecard asks for them."""
        if self.cell is None:
            raise ValueError("a replay needs a `cell`")
        if self._seed is None:
            raise RuntimeError("call `reset` first")
        if self._game is None:
            self._game = Game(self.cell, self._seed)
        for left, right in self._played[self._replayed:]:
            self._game._g._advance_parallel(left, right)
        self._replayed = len(self._played)
        return self._game

    def render(self):
        if self.render_mode is None:
            logger.warn("render() without a render_mode: use make(id, render_mode='ansi' or 'human').")
            return None
        if self.render_mode == "human":
            return None  # the replay opens at close()
        replay = self._replayed_game().replay()
        return grid(replay[0], replay[-1])

    def scorecard(self):
        """What the world says of this episode. Local and unsigned, never a leaderboard entry."""
        game = self._replayed_game()
        return {"semantics": native.SEMANTICS, "cell": game.cell, "seed": self._seed, "steps": self._replayed,
                "score": game.score(), "rates": game.rates(), "signed": False}

    def close(self):
        if self.render_mode == "human" and self._played and not self._opened:
            _open_replay(self._replayed_game())
            self._opened = True


def _open_replay(game):
    """Writes the episode as a replay and opens it in the player of `gatherelay viz`."""
    from .cli import cmd_viz

    replay = game.replay()
    replay[0]["verdict"] = game.score()["verdict"]
    replay[0]["track"] = "duo"
    replay[0]["player"] = "yours"
    handle, path = tempfile.mkstemp(prefix=f"gatherelay_{game.cell}_", suffix=".json")
    with os.fdopen(handle, "w", encoding="utf-8") as f:
        json.dump(replay, f)
    cmd_viz(types.SimpleNamespace(path=[path], no_open=False, remember=False))


def make(env_id, render_mode=None, max_cycles=None):
    """``make("Gatherelay-C1-v1")``: a cell of the benchmark, under the world's version."""
    found = re.fullmatch(r"Gatherelay-(\w+)-v(\d+)", env_id)
    if found is None:
        raise ValueError(f"unknown environment `{env_id}`: expected an id such as Gatherelay-C1-v1")
    cell, version = found.groups()
    if f"Gatherelay-v{version}" != native.SEMANTICS:
        raise ValueError(f"`{env_id}` asks for another world: this package holds {native.SEMANTICS}")
    return GatherelayParallelEnv(cell=cell, render_mode=render_mode, max_cycles=max_cycles)
