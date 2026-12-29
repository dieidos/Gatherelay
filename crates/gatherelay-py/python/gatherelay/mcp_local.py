"""``gatherelay mcp`` — the arena's tools, served LOCALLY over stdio.

The zero-cost door: Claude Desktop (or any MCP client) plays on this machine, with no
call to our servers. The six tools of the hosted arena's COORDINATED track (``joker`` included): one
conversation holds both gatherers. The scorecard is local and unsigned, and says so.

The strict parity is not served here. It needs two conversations that
never share a channel, and a stdio server belongs to one. Locally, P-duo is ``gatherelay play --parity``; over MCP, it is
the hosted arena's ``track: "duo"`` (``join_seat``, ``seat_look``, ``seat_play``: each conversation its own seat).

Stdout carries the protocol and nothing else; diagnostics go to stderr, and
``tests/test_arena.py::test_the_local_mcp_server_speaks_only_protocol_on_stdout`` fails
on any stray line.

    { "mcpServers": { "gatherelay": { "command": "gatherelay", "args": ["mcp"] } } }

Install the ``mcp`` extra: ``pip install "gatherelay[mcp]"``.
"""

import json
import logging
import os
import sys
import uuid

from . import history
from .arena import RULES, Settings
from .game import Game, cells, versions

logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

# Where a game played here is recorded, after every plan: `gatherelay viz <dir>` draws it.
OUT = os.environ.get("GATHERELAY_REPLAYS") or os.path.join(os.path.expanduser("~"), ".gatherelay", "runs")


def _save(gid, g, card, plans):
    os.makedirs(OUT, exist_ok=True)
    if g.done:
        history.remember(OUT)
    stem = os.path.join(OUT, f"coordinated_{g.cell}_{g.seed}_{gid}")
    replay = g.replay()
    replay[0]["verdict"] = g.score()["verdict"]  # play's verdict, drawn by the player
    replay[0]["track"] = "coordinated"
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(replay, f)
    with open(stem + ".scorecard.json", "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    with open(stem + ".transcript.jsonl", "w", encoding="utf-8") as f:
        for row in plans:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def serve():
    try:  # the MCP SDK 2.x renamed FastMCP to MCPServer; 1.x is still common
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server
        except ImportError:
            print("gatherelay mcp needs the MCP SDK: pip install 'gatherelay[mcp]'", file=sys.stderr)
            return 2

    server = Server("gatherelay-arena-local")
    # PyO3 games are thread-bound. Keep all tools on the server event loop.
    games, logs, settings = {}, {}, {}

    @server.tool()
    async def arena_rules() -> str:
        """The world's rules, the action names, the cells C1–C5 and what a score means. Read this first."""
        return json.dumps({**RULES, "cells": cells(), "versions": versions()})

    @server.tool()
    async def new_game(cell: str = "C1", seed: int = 11, jokers: int = 0) -> str:
        """Start one episode on a cell (C1…C5). ``jokers`` (0..100) is your declared budget of
        gestures of the public tutor. Returns the game id and both gatherers' LOCAL views."""
        if not 0 <= int(jokers) <= 100:
            return json.dumps({"refused": "bad_request", "detail": f"jokers must be 0..100, not {jokers}"})
        if not 0 <= seed < 2**64 or cell.upper() not in {c["id"] for c in cells()}:
            return json.dumps({"refused": "bad_request", "detail": "unknown cell or invalid seed"})
        gid = uuid.uuid4().hex[:12]
        games[gid], logs[gid], settings[gid] = Game(cell.upper(), seed), [], Settings(jokers=jokers)
        return json.dumps({"game": gid, "cell": cell, "seed": seed, "views": games[gid].observe_both()})

    @server.tool()
    async def joker(game: str, gatherer: int) -> str:
        """Ask the public scripted tutor for ONE gatherer's next action, decided on that
        gatherer's local view only — nothing more. Moves
        nothing; you still play it (or not) with ``act``. Counted against your budget."""
        if game not in games:
            return json.dumps({"refused": "unknown_game"})
        action, refusal = settings[game].joker(games[game], int(gatherer))
        return json.dumps(refusal if refusal else {"action": action, "used": len(settings[game].jokers_given),
                                                   "budget": settings[game].jokers})

    @server.tool()
    async def look(game: str) -> str:
        """Both gatherers' local views (never the global state) and their legal actions."""
        if game not in games:
            return json.dumps({"refused": "unknown_game"})
        return json.dumps({"views": games[game].observe_both(), "score": games[game].score()})

    @server.tool()
    async def act(game: str, plan: list) -> str:
        """Play 1–20 joint steps: [{"gatherer_0": a, "gatherer_1": b}, …]. The world stops after the
        first step where something happens, or at the first illegal action (refused, never replaced)."""
        if game not in games:
            return json.dumps({"refused": "unknown_game"})
        if not 1 <= len(plan) <= 20 or any(
            not isinstance(pair, dict) or set(pair) != {"gatherer_0", "gatherer_1"}
            or not all(isinstance(a, str) for a in pair.values()) for pair in plan
        ):
            return json.dumps({"refused": "bad_plan", "detail": "expected 1–20 pairs of action names"})
        g = games[game]
        plans = [[p.get("gatherer_0", "") for p in plan], [p.get("gatherer_1", "") for p in plan]]
        out = g.run_plans(plans)
        logs[game].append({"world": True, "plans": plans, "ticks": out["ticks"],
                           "events": out["events"], "refusal": out["refusal"]})
        _save(game, g, _card(g, logs[game], game), logs[game])
        return json.dumps({"outcome": out, "views": g.observe_both(), "score": g.score(), "done": g.done})

    def _card(g, log, gid=None):
        from .cli import _stats

        return {"answer": {"track": "coordinated", "cell": g.cell, "seed": g.seed, "model": "mcp-client",
                           "calls": len(log), "end": "done" if g.done else "in play", "score": g.score(),
                           "rates": g.rates(), "stats": _stats(log), "versions": versions(), "harness": "local",
                           "jokers": settings[gid].jokers_given if gid in settings else []},
                "receipt": None, "warning": "local scorecard: unsigned"}

    @server.tool()
    async def scorecard(game: str) -> str:
        """The local scorecard — unsigned: only the hosted arena signs, because only it saw every action."""
        if game not in games:
            return json.dumps({"refused": "unknown_game"})
        return json.dumps(_card(games[game], logs[game], game))

    server.run("stdio")
    return 0
