"""``gatherelay.Game`` — the world one tick at a time (``gatherelay::play``).

A thin Python face on the Rust binding: every method returns what ``play`` returned, as
dicts. No rule of the game is written here — a stop, a refusal, a verdict or a rate
computed in Python would be a second implementation of a rule that has one.

    from gatherelay import Game
    g = Game("C1", seed=11)
    me, mate = g.observe_both()
    out = g.run_plans([["right", "harvest"], ["left", "left"]])   # stops at the first event
    g.score()      # raw counts and the verdict, never a clamped rate
    g.replay()     # [header, frame…] — what `gatherelay viz` and `cargo viz` draw
"""

import json

from .gatherelay_py import _Game, cells as _cells, draw_nonce, rates as _rates, teaching_reading, verdict, versions as _versions


class Game:
    def __init__(self, cell: str = "C1", seed: int = 11):
        self._g = _Game(cell, int(seed))

    @property
    def cell(self) -> str:
        return self._g.cell()

    @property
    def seed(self) -> int:
        return self._g.seed()

    @property
    def done(self) -> bool:
        return self._g.done()

    def observe(self, seat: int) -> dict:
        return json.loads(self._g.observe(seat))

    def observe_both(self) -> list:
        return json.loads(self._g.observe_both())

    def joker(self, seat: int) -> str:
        """🃏 The public tutor's gesture for ``seat``, on its local view only. Asking moves
        nothing; a refusal raises ``ValueError`` carrying its JSON. The caller counts it."""
        return self._g.joker(seat)

    def step(self, a0: str, a1: str) -> dict:
        return json.loads(self._g.step(a0, a1))

    def run_plans(self, plans) -> dict:
        return json.loads(self._g.run_plans(json.dumps([list(plans[0]), list(plans[1])])))

    def score(self) -> dict:
        return json.loads(self._g.score())

    def rates(self) -> dict:
        relayed, total = _rates(self._g.score())
        return {"relayed": relayed, "total": total}

    def replay(self) -> list:
        return json.loads(self._g.replay())

    def replay_text(self) -> str:
        """The replay exactly as Rust serialised it — what the golden compares byte for byte."""
        return self._g.replay()


def cells() -> list:
    return json.loads(_cells())


def versions() -> dict:
    return json.loads(_versions())


__all__ = ["Game", "cells", "versions", "draw_nonce", "teaching_reading", "verdict"]
