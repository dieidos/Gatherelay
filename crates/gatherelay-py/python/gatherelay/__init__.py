"""Gatherelay: a MARL environment where agents relay far fruit to camp.

    import gatherelay

    env = gatherelay.make("Gatherelay-C1-v1", render_mode="human")
    observations, infos = env.reset(seed=11)
    while env.agents:
        actions = {a: env.action_space(a).sample(infos[a]["action_mask"]) for a in env.agents}
        observations, rewards, terminations, truncations, infos = env.step(actions)
    env.close()

The world, the encoder, the legal-action mask and the RNG are Rust; nothing here computes them.
"""

from .gatherelay_py import SEMANTICS, VERSION, VecGatherelay
from .game import Game, cells, draw_nonce, teaching_reading, verdict, versions

__all__ = ["make", "GatherelayParallelEnv", "VecGatherelay", "SEMANTICS", "Game", "cells", "versions", "draw_nonce", "teaching_reading", "verdict"]

# The package version. The world's own version is SEMANTICS, stamped in every reading.
__version__ = VERSION


def __getattr__(name):
    # PettingZoo takes most of a second to import, and the command line does not need it.
    if name in ("make", "GatherelayParallelEnv"):
        from . import env

        return getattr(env, name)
    raise AttributeError(f"module 'gatherelay' has no attribute {name!r}")
