"""``gatherelay``: play and watch the arena on your own machine.

    gatherelay play --cell C1                               # a recorded game, no key
    gatherelay viz                                          # watch it
    gatherelay play --cell C1 --marl "python my_agent.py"   # your learner
    gatherelay play --cell C1 --llm claude-haiku-5-5        # a language model, with your key
    gatherelay exam --agent "python -m gatherelay.seat"     # your learner, under the benchmark's protocol
    gatherelay teach --agent "python my_manager.py"         # your process teaches the bench's learners

Nothing here calls our servers: the world is the Rust core in this wheel, the model is
yours. A local scorecard is UNSIGNED and says so: only the arena's server signs, because
only it saw every action.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import arena, history
from .game import Game, cells, draw_nonce, teaching_reading, versions
from .terminal import LiveMap, is_console


def _err(msg):
    print(msg, file=sys.stderr, flush=True)


def _stats(transcript):
    """What the recording counts — the harness's own traffic, never a rule of the game."""
    calls = [r for r in transcript if not r.get("world")]
    series = [r for r in transcript if r.get("world")]
    events = {}
    for r in series:
        for e in r["events"]:
            events[e["kind"]] = events.get(e["kind"], 0) + 1
    lengths = [len(p) for r in series for p in r["plans"]]
    return {"calls": len(calls),
            "tokens_in": sum((r["usage"] or {}).get("input") or 0 for r in calls),
            "tokens_out": sum((r["usage"] or {}).get("output") or 0 for r in calls),
            "tokens_cache_read": sum((r["usage"] or {}).get("cache_read") or 0 for r in calls),
            "tokens_cache_write": sum((r["usage"] or {}).get("cache_write") or 0 for r in calls),
            "seconds": round(sum(r["seconds"] for r in calls), 1),
            "series": len(series), "ticks": sum(r["ticks"] for r in series),
            "mean_plan_length": round(sum(lengths) / len(lengths), 2) if lengths else None,
            "world_refusals": sum(1 for r in series if r["refusal"]), "events": events}


def cmd_report(a):
    """One line per local game: the scorecards of a folder, side by side."""
    cards = sorted(f for f in os.listdir(a.path) if f.endswith(".scorecard.json"))
    print("| game | model | end | verdict | score | rates (relayed / total) | calls | tokens in/out | s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in cards:
        try:
            with open(os.path.join(a.path, f), encoding="utf-8") as h:
                c = json.load(h)["answer"]
            s, st, r = c["score"], c.get("stats") or {}, c["rates"]
            raw = {k: v for k, v in s.items() if k != "verdict"}
            print(f"| {f[:-15]} | {c['model']} | {c['end']} | {s.get('verdict')} | {json.dumps(raw)} | "
                  f"{r['relayed']} / {r['total']} | {st.get('calls')} | {st.get('tokens_in')}/{st.get('tokens_out')} | {st.get('seconds')} |")
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            _err(f"Skipping unreadable scorecard: {f}")
    return 0


def _read(path):
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _play_recorded(game):
    """The tutor's first recorded game of this cell, replayed through the world."""
    actions = versions()["actions"]
    recorded = arena.demos_of(game.cell).split("Demonstration")[1]
    for left, right in re.findall(r"^\d+: (\d) (\d)", recorded, re.M):
        game.step(actions[int(left)], actions[int(right)])
    return "done"


def _one_game(a, settings, role=None, stamp=None):
    """One game, written as a replay, a transcript and a scorecard that carries its settings.
    `role` is `witness` or `taught` inside a lesson pair, else None."""
    game = Game(a.cell, a.seed)
    provider = arena.provider_from(a)
    log = (lambda m: None) if a.quiet else _err
    failure = None
    live = None
    if a.model and not a.dry and a.track != "human" and not a.quiet and is_console(sys.stderr):
        live = LiveMap(a.cell, a.seed)
        log, provider.watch = live.log, live.series
    team_plan = None
    try:
        if getattr(a, "recorded", False):
            provider.model = "recorded-demonstration"
            end = _play_recorded(game)
        elif a.track == "duo":
            end, team_plan = arena.play_duo(game, provider, log, settings)
        elif a.track == "human":
            end, team_plan = arena.play_human(game, provider, a.seat, log, settings)
        else:
            end = arena.play_coordinated(game, provider, log, settings)
    except (Exception, KeyboardInterrupt) as e:  # the provider failed or you stopped: keep what was played
        end = f"interrupted: {type(e).__name__}"
        status = getattr(e, "status_code", None)
        code = getattr(e, "code", None)
        reason = f"HTTP {status}" if isinstance(status, int) else ""
        if code in ("invalid_api_key", "model_not_found", "insufficient_quota", "rate_limit_exceeded",
                    "unsupported_parameter", "unsupported_value", "context_length_exceeded"):
            reason += f" ({code})"
        if not reason:
            # Never render an SDK exception: it may include credentials or request bodies.
            reason = {
                "APITimeoutError": "provider timed out, check connectivity",
                "TimeoutError": "request timed out",
                "APIConnectionError": "check network, endpoint and TLS configuration",
                "ConnectionError": "check network and endpoint",
                "RuntimeError": "check provider configuration and model availability",
                "ValueError": "check model parameters and response format",
                "KeyboardInterrupt": "cancelled by user",
            }.get(type(e).__name__, "check provider settings and local dependencies")
        failure = f"{end}: {reason}"
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"{a.track}_{a.cell}_{a.seed}_{stamp or int(time.time())}" + (f"_{role}" if role else ""))
    replay = game.replay()
    replay[0]["verdict"] = game.score()["verdict"]  # play's verdict, drawn by the player
    replay[0]["track"] = a.track
    # Short games can finish in the same second.
    base = stem
    suffix = 0
    while True:
        try:
            stream = open(stem + ".json", "x", encoding="utf-8")
            break
        except FileExistsError:
            suffix += 1
            stem = f"{base}_{suffix}"
    with stream:
        json.dump(replay, stream)
    with open(stem + ".transcript.jsonl", "w", encoding="utf-8") as f:
        for row in provider.transcript:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    card = {"answer": {"track": a.track, "cell": a.cell, "seed": a.seed, "model": provider.model,
                       **({"entropy": a.entropy} if getattr(a, "entropy", None) else {}),
                       "calls": provider.calls, "end": end, "score": game.score(), "rates": game.rates(),
                       "team_plan": team_plan, "settings": {**settings.as_card(a.track),
                           "effort_requested": getattr(a, "requested_effort", None),
                           "effort_sent": getattr(provider, "effort_sent", None)}, "jokers": settings.jokers_given,
                       **({"human_seat": a.seat} if a.track == "human" else {}),
                       **({"lesson_role": role} if role else {}),
                       "stats": {**_stats(provider.transcript), **({"seat": provider.harness} if getattr(provider, "harness", None) else {})},
                       "versions": versions(), "harness": "local"},
            "receipt": None, "warning": "local scorecard: unsigned — only the arena's server signs"}
    with open(stem + ".scorecard.json", "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    history.remember(a.out)
    if live:
        live.close(skip=end.startswith("interrupted"))
    if failure:
        _err(failure)
    return end, game.score(), stem


def _parity(a):
    """`--parity`: the strict parity, as the arena plays it: intentions,
    the world's laws without a hint, the tutor's demonstrations, each seat its own plan, memory 12, 150 calls a seat,
    0 joker, effort low unless said, the WHOLE episode, on a map drawn by a nonce (its entropy written in the card)."""
    if a.team_plan is not None or a.lesson is not None or a.track != "duo":
        raise SystemExit("--parity is the duo, with no plan of yours and no lesson pair: drop --team-plan, --lesson, --track")
    a.seat_by, a.per_seat, a.laws, a.demos, a.nonce = "tools", True, True, a.cell.upper().rstrip("R") != "C5", True
    a.memory, a.seat_calls, a.jokers, a.plan_max = 12, 150, 0, 20
    if a.effort is None:
        a.effort = "low"


def _as_the_arena(a):
    """A language model plays what the arena's page plays: intentions, the world's laws, the tutor's
    demonstrations, each seat its own plan, low effort. Only the map stays yours: a fixed seed, where
    `--parity` draws one. A plan or a lesson of your own, or another track, keeps your settings."""
    if a.track != "duo" or a.team_plan is not None or a.lesson is not None:
        return
    a.seat_by, a.per_seat, a.laws = a.seat_by or "tools", True, True
    a.demos = a.cell.upper().rstrip("R") != "C5"  # no recorded demonstrations on C5
    a.effort = a.effort or "low"



def _play_agent(a):
    """Your process on both seats, through the bench bundled in this package."""
    os.makedirs(a.out, exist_ok=True)
    cmd = [sys.executable, "-m", "gatherelay._cooperation", "--model", "external", "--cell", a.cell,
           "--seed", str(a.seed), "--agent", a.agent, "--json", "--film-exam", a.out]
    result = subprocess.run(cmd)
    if result.returncode == 0:
        history.remember(a.out)
    return result.returncode


def _missing_key(a):
    """The name of the variable a model needs and does not have, before any game starts."""
    if a.provider == "anthropic":
        return None if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") else "ANTHROPIC_API_KEY"
    if os.environ.get("OPENAI_API_KEY"):
        return None
    return "OPENAI_API_KEY"


def _has_terminal():
    """Someone can answer the prompt."""
    return is_console(sys.stdin)


def _ask_key(name):
    """Asks for a missing key at the terminal, hidden. It stays in this process and is written nowhere."""
    if not _has_terminal():
        _err(f"this model needs your key: set {name}, then run this again. Nothing was played.")
        return False
    import getpass

    try:
        key = getpass.getpass(f"{name} (hidden, kept nowhere): ").strip()
    except (EOFError, KeyboardInterrupt):
        key = ""
    if not key:
        _err("no key: nothing was played.")
        return False
    if not key.isascii() or not key.isprintable() or " " in key or (name == "OPENAI_API_KEY" and len(key) < 20):
        _err("Incomplete key or invalid paste. Nothing was sent. Try pasting with a right-click.")
        return False
    _err(f"Received {len(key)} characters. Checking access with the provider.")
    os.environ[name] = key
    return True


def cmd_play(a):
    a.requested_effort = a.effort
    from urllib.parse import urlsplit
    endpoint = a.base_url or os.environ.get("LLM_SEAT_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    if endpoint and urlsplit(endpoint).username is not None:
        raise ValueError("Do not put credentials in the endpoint URL")
    if not 0 <= a.seed < 2**64:
        raise ValueError(f"--seed must be between 0 and 2**64 - 1, not {a.seed}")
    Game(a.cell, a.seed)  # an unknown cell is refused before anything is said or spent
    if a.provider is None:
        a.provider = "anthropic" if (a.model or "").startswith("claude") else "openai"
    if a.agent:
        return _play_agent(a)
    if a.model and not a.dry and _missing_key(a) and not _ask_key(_missing_key(a)):
        return 2
    if a.model and not a.dry and not a.parity:
        _as_the_arena(a)
    if a.model is None and not a.dry:
        a.dry = True
        a.recorded = a.track == "duo" and a.lesson is None and not a.parity and not a.nonce and a.cell.upper() in ("C1", "C2")
        _err(("a recorded game of the tutor; watch it with `gatherelay viz`." if a.recorded
              else "no model and no agent: each seat plays its first legal action.")
             + " Use --llm or --marl to play for real.")
    if a.parity:
        _parity(a)
        if not a.demos:
            _err("C5 has no demonstrations. This is not a historical parity run.")
    if a.model and not a.dry and a.track == "duo":
        plans = "one initial plan each" if a.per_seat else "one shared initial plan"
        _err(f"{a.model}: up to {a.seat_calls} game calls per seat plus {plans} unless supplied. "
             "Provider retries may also be billed. Ctrl+C saves a partial replay.")
    if a.requested_effort and a.provider == "openai" and not a.dry and (
        not (a.model or "").endswith("-astra") or
        (endpoint and endpoint.rstrip("/") != "https://api.openai.com/v1")
    ):
        _err("This chat adapter does not send --effort. See effort_sent in the scorecard.")
    if a.nonce:  # a map no one has seen: a seed drawn from fresh entropy, the entropy written in the card
        a.entropy = str(int.from_bytes(os.urandom(8), "big"))
        a.seed = draw_nonce(int(a.entropy), a.cell)
    a.seat_by = a.seat_by or "smart"
    settings = arena.Settings(team_plan=_read(a.team_plan), plan_max=a.plan_max, memory=a.memory, jokers=a.jokers,
                              seat_by=a.seat_by, seat_calls=a.seat_calls, laws=a.laws, demos=a.demos,
                              lesson=arena.demos_of(a.cell) if a.demos else None,
                              team_plan_mode="per_seat" if a.per_seat else "shared")
    if a.lesson is None:
        end, score, stem = _one_game(a, settings)
        print(json.dumps({"end": end, "score": score, "replay": stem + ".json"}))
        return 0 if end == "done" or (a.track == "human" and end == "stopped") else 1
    # The witness first, then the same game with the lesson. `play` reads the pair; one pair is not a result.
    stamp = int(time.time())
    w_end, w_score, w_stem = _one_game(a, settings, "witness", stamp)
    taught = arena.Settings(team_plan=settings.team_plan, plan_max=settings.plan_max,
                            memory=settings.memory, lesson=_read(a.lesson), jokers=settings.jokers,
                            seat_by=settings.seat_by, seat_calls=settings.seat_calls)
    t_end, t_score, t_stem = _one_game(a, taught, "taught", stamp)
    reading = teaching_reading(w_score["verdict"], t_score["verdict"])
    pair = {"track": a.track, "cell": a.cell, "seed": a.seed, "reading": reading,
            "witness": {"end": w_end, "score": w_score, "replay": w_stem + ".json"},
            "taught": {"end": t_end, "score": t_score, "replay": t_stem + ".json"},
            "warning": "one pair is not a result — the operator's five-seed campaign is"}
    with open(os.path.join(a.out, f"{a.track}_{a.cell}_{a.seed}_{stamp}.lesson.json"), "w", encoding="utf-8") as f:
        json.dump(pair, f, indent=2)
    print(json.dumps({"reading": reading, "witness": w_score["verdict"], "taught": t_score["verdict"]}))
    return 0 if w_end == t_end == "done" else 1


def _axes(cell):
    """The player's distance and conditions, read from the cell's name in `play`."""
    name = next(c["name"] for c in cells() if c["id"] == cell.upper().rstrip("R"))
    distance, conditions = name.split("+")
    if conditions == "Long":
        return "long", "composition"
    return {"Near": "small", "Far": "full"}[distance], {"Clear": "classic", "Forest": "generalization"}[conditions]


def _label(path, header, info=None):
    """`player · distance · conditions`, what the player's three rows read. A film of the bench already has that form."""
    parts = os.path.basename(path)[:-5].split("_")
    cell = header.get("cell") or (parts[1] if len(parts) > 1 and re.fullmatch(r"C[1-5]R?", parts[1]) else None)
    if cell is None:
        return " · ".join(parts[:3])
    player = header.get("player") or parts[0]
    if info is None:
        info = history.card(Path(path).with_suffix(".scorecard.json"))
    model = history.display_model(info.get("model") or player)
    return " · ".join((model, *_axes(cell)))


def cmd_viz(a):
    """Open the local history or limit the selection to explicit paths."""
    if a.remember:
        if not a.path or not all(Path(p).is_dir() for p in a.path):
            _err("--remember requires one or more replay directories")
            return 1
        for folder in a.path:
            history.remember(folder)
    games = list(history.replays(a.path or [Path("replays"), *history.folders()], _label))
    if not games:
        _err("no replay found: finish a game first or specify a replay folder")
        return 1
    history.render(games, a.no_open)
    return 0


def cmd_mcp(a):
    from .mcp_local import serve

    return serve()


def cmd_check(a):
    """The arena's contract, on THIS wheel: every cell plays, refuses, replays and scores
    as `play` says — and the same seed gives the same bytes twice."""
    from .game import cells

    for c in cells():
        g1, g2 = Game(c["id"], 11), Game(c["id"], 11)
        for t in range(60):
            if g1.done:
                break
            v = g1.observe_both()
            a0, a1 = v[0]["legal"][t % len(v[0]["legal"])], v[1]["legal"][(t + 1) % len(v[1]["legal"])]
            if not (g1.step(a0, a1)["ok"] and g2.step(a0, a1)["ok"]):
                raise ValueError("legal action refused")
        if g1.replay_text() != g2.replay_text():
            raise ValueError(f"{c['id']}: the same seed gave two worlds")
        if Game(c["id"], 11).step("pick_up", "up")["ok"]:
            raise ValueError(f"{c['id']}: an illegal action was not refused")
        if Game(c["id"], 11).score()["oracle_far"] <= 0:
            raise ValueError(f"{c['id']}: nothing reachable")
        print(f"{c['id']}: ok")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="gatherelay", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="{play,viz,exam,teach}")
    pl = sub.add_parser("play", help="play one game locally: a recorded game by default, a language model with --llm, your learner with --marl")
    pl.add_argument("--track", choices=["duo", "coordinated", "human"], default="duo",
                    help="human: you hold one gatherer, the model the other")
    pl.add_argument("--seat", type=int, choices=[0, 1], default=0, help=argparse.SUPPRESS)
    pl.add_argument("--team-plan", default=None, help=argparse.SUPPRESS)
    pl.add_argument("--plan-max", type=int, default=20, help=argparse.SUPPRESS)
    pl.add_argument("--memory", type=int, default=12, help=argparse.SUPPRESS)
    pl.add_argument("--jokers", type=int, default=0, help=argparse.SUPPRESS)
    pl.add_argument("--lesson", default=None, help=argparse.SUPPRESS)
    pl.add_argument("--seat-by", choices=["series", "smart", "tools"], default=None,
                    help=argparse.SUPPRESS)
    pl.add_argument("--seat-calls", type=int, default=arena.SEAT_CALLS, help=argparse.SUPPRESS)
    pl.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default=None, help=argparse.SUPPRESS)
    pl.add_argument("--parity", action="store_true",
                    help="the strict parity, P-duo, as the arena plays it: each seat its own plan, laws, demos where available (C1-C4), a nonce, the whole episode")
    pl.add_argument("--per-seat", action="store_true", help=argparse.SUPPRESS)
    pl.add_argument("--laws", action="store_true", help=argparse.SUPPRESS)
    pl.add_argument("--demos", action="store_true", help=argparse.SUPPRESS)
    pl.add_argument("--nonce", action="store_true", help=argparse.SUPPRESS)
    pl.add_argument("--cell", default="C1")
    pl.add_argument("--seed", type=int, default=11)
    pl.add_argument("--provider", choices=["openai", "anthropic"], default=None,
                    help=argparse.SUPPRESS)
    pl.add_argument("--llm", dest="model", default=None, help="a language model; it uses your API key")
    pl.add_argument("--marl", dest="agent", default=None, help="your learner: a command speaking the agent protocol, trained then filmed")
    pl.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    pl.add_argument("--dry", action="store_true", help=argparse.SUPPRESS)
    pl.add_argument("--out", default="replays")
    pl.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)
    pl.set_defaults(fn=cmd_play)
    vz = sub.add_parser("viz", help="open the replay player on local replays")
    vz.add_argument("path", nargs="*", help="replay files or folders (default: local history)")
    vz.add_argument("--remember", action="store_true", help="include these folders in future viz sessions")
    vz.add_argument("--no-open", action="store_true")
    vz.set_defaults(fn=cmd_viz)
    tc = sub.add_parser("teach", help="the manager challenge at home: your process teaches the bench's learners")
    tc.add_argument("--agent", required=True, help="your manager: a command speaking the agent protocol")
    tc.add_argument("--student", default="sarsa", help="q, sarsa, mc, sarsa_lambda — comma-separated")
    tc.add_argument("--cell", default="C2")
    tc.add_argument("--seeds", default=None, help="comma-separated; default the five canonical seeds")
    tc.add_argument("--out", default="replays")
    tc.set_defaults(fn=lambda a: __import__("gatherelay.teach", fromlist=["run"]).run(a))
    ex = sub.add_parser("exam", help="your MARL learner, trained then examined under the bench's protocol (C1-C5, canonical seeds)")
    ex.add_argument("--agent", required=True, help="your learner: a command speaking the agent protocol "
                    "(python -m gatherelay.seat module:Class for a Python one)")
    ex.add_argument("--cells", default=None, help="comma-separated; default C1,C2,C3,C4,C5 — fewer is not comparable")
    ex.add_argument("--seeds", default=None, help="comma-separated; default the five canonical seeds — others are not comparable")
    ex.add_argument("--jobs", type=int, default=1, help="arms run together; the verdicts hold, the durations do not")
    ex.add_argument("--out", default="replays")
    ex.set_defaults(fn=lambda a: __import__("gatherelay.exam", fromlist=["run"]).run(a))
    rp = sub.add_parser("report")
    rp.add_argument("path", nargs="?", default="replays")
    rp.set_defaults(fn=cmd_report)
    sub.add_parser("mcp").set_defaults(fn=cmd_mcp)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except OSError as e:
        _err(f"gatherelay: {e.strerror or e}: {e.filename}")
        return 1
    except ValueError as e:
        _err(f"gatherelay: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
