"""``gatherelay exam``: your MARL learner, trained then examined under the bench's protocol.

    gatherelay exam --agent "python -m gatherelay.seat"                     # the trivial learner
    gatherelay exam --agent "python -m gatherelay.seat my_module:MyLearner" # yours, in Python
    gatherelay exam --agent "./my_agent"                                    # any language

Your learner takes the bench's outside seat: cells C1 to C5, the canonical seeds, the bench's
training then its exam of 50 episodes, one process per gatherer. Each arm's reading is the bench's
own JSON. Its verdict is play's, checked against the bench's `win`. The scorecard sets your row beside
the archived reference rows bundled in this package. It is local and unsigned.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files

from . import gatherelay_py as native_module
from .game import cells as _cells, verdict, versions

EXAM_CELLS = ["C1", "C2", "C3", "C4", "C5"]
REFERENCES = [
    ("Q-learning", "D1_v1", "q"),
    ("SARSA", "D1_v1", "sarsa"),
    ("Monte-Carlo", "D1_v1", "mc"),
    ("Behavioural cloning", "D1_v1", "bc"),
    ("Neural BC + brief PPO", "D1_v1", "mappo"),
]
EXAM_EPISODES = 50  # what the canonical regard declares — checked on every reading, never set


def _err(msg):
    print(msg, file=sys.stderr, flush=True)


def _bench():
    """The command that runs the bench bundled in this package."""
    return [sys.executable, "-m", "gatherelay._cooperation"]


def _references_dir():
    return str(files("gatherelay") / "assets" / "references")


def _sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _child_env():
    """The bench's hatches (`GATHER_*`) are removed: a hatch would move the protocol, and the
    reading would carry the bench's name for another regime."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GATHER_")}
    dropped = sorted(set(os.environ) - set(env))
    if dropped:
        _err(f"exam: the bench's hatches are not passed to the arms: {', '.join(dropped)}")
    return env


def _arm(agent, cell, seed, out, env):
    """One arm: the bench's reading on stdout, its journal kept beside it."""
    stem = os.path.join(out, f"external_{cell}_{seed}")
    with open(stem + ".log", "w", encoding="utf-8") as log:
        p = subprocess.run(_bench() + ["--model", "external", "--cell", cell, "--seed", str(seed), "--json", "--agent", agent],
                           env=env, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", errors="replace")
    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    try:
        reading = json.loads(line)
    except ValueError:
        reading = None
    if p.returncode != 0 or reading is None:
        with open(stem + ".log", encoding="utf-8", errors="replace") as f:
            tail = f.read().strip().splitlines()[-4:]
        raise SystemExit(f"the bench gave no reading for external × {cell} × {seed} (exit {p.returncode}): {tail}")
    with open(stem + ".json", "w", encoding="utf-8") as f:
        f.write(line + "\n")
    return reading


def _row(readings, name_to_id):
    """Readings → {cell id: {won, of, arms}}. Each arm's verdict is play's, checked against the bench's."""
    cells = {}
    for r in readings:
        v = verdict(int(r["near"]), int(r["far_relayed"]))
        if v != bool(r["win"]):
            raise SystemExit(f"{r['model']} × {r['cell']} × {r['seed']}: play's verdict ({v}) and the bench's win "
                             f"({r['win']}) disagree — two sites of one rule, the exam stops")
        c = cells.setdefault(name_to_id[r["cell"]], {"won": 0, "of": 0, "arms": []})
        c["of"] += 1
        c["won"] += v
        c["arms"].append({**{k: r[k] for k in ("seed", "near", "far", "far_relayed", "reach_far", "reach_total")}, "verdict": v})
    for c in cells.values():
        c["arms"].sort(key=lambda a: a["seed"])
    return dict(sorted(cells.items()))


def _references(cells, seeds, name_to_id):
    rows = []
    for label, folder, slug in REFERENCES:
        d = os.path.join(_references_dir(), folder)
        readings, stamp = [], None
        for c in cells:
            for s in seeds:
                p = os.path.join(d, f"{slug}_{c}_{s}.json")
                if os.path.isfile(p):
                    with open(p, encoding="utf-8") as f:
                        readings.append(json.load(f))
        if readings:
            stamp = readings[0].get("build_stamp")
        rows.append({"label": label, "source": f"references/{folder}", "build_stamp": stamp,
                     "cells": _row(readings, name_to_id)})
    return rows


def _matrix(out, cells, seeds):
    """The bench pronounces: your arms and the archived D1 arms in one folder, `--verdict-from`."""
    d = os.path.join(out, "matrix")
    os.makedirs(d, exist_ok=True)
    for c in cells:
        for s in seeds:
            for name in [f"external_{c}_{s}.json"] + [f"{slug}_{c}_{s}.json" for _, folder, slug in REFERENCES if folder == "D1_v1"]:
                src = os.path.join(out, name) if name.startswith("external_") else os.path.join(_references_dir(), "D1_v1", name)
                if os.path.isfile(src):
                    with open(src, encoding="utf-8") as f, open(os.path.join(d, name), "w", encoding="utf-8") as g:
                        g.write(f.read())
    p = subprocess.run(_bench() + ["--verdict-from", d], capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = (p.stderr + p.stdout).strip()
    with open(os.path.join(out, "matrix.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text, p.returncode


def run(a):
    v = versions()
    canonical = list(v["canonical_seeds"])
    known = {c["id"]: c["name"] for c in _cells()}
    name_to_id = {n: i for i, n in known.items()}
    cells = [c.strip().upper() for c in a.cells.split(",")] if a.cells else EXAM_CELLS
    for c in cells:
        if c not in known:
            raise SystemExit(f"unknown cell {c!r}: one of {', '.join(known)}")
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else canonical

    if len(set(cells)) != len(cells) or len(set(seeds)) != len(seeds):
        raise SystemExit("each cell and seed must appear only once")
    native = native_module.__file__
    stamp = subprocess.run(_bench() + ["--stamp"], capture_output=True, text=True).stdout.strip()
    run_id = f"exam_{time.time_ns()}"
    out = os.path.join(a.out, run_id)
    os.makedirs(out, exist_ok=False)
    manifest = {"commit": stamp, "binary": os.path.basename(native), "binary_sha": _sha16(native),
                "concurrency": a.jobs, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "models": ["external"], "cells": cells, "seeds": seeds, "agent": "external",
                "warning": ("PARALLEL exam: the verdicts are valid, the durations are not" if a.jobs > 1
                            else "SEQUENTIAL exam: no arm competed with another here")}
    with open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    env = _child_env()
    plan = [(c, s) for c in cells for s in seeds]
    _err(f"exam: {len(plan)} arm(s) — {', '.join(cells)} × {seeds} — on bench {stamp}")

    def one(cs):
        r = _arm(a.agent, cs[0], cs[1], out, env)
        _err(f"  external {cs[0]} {cs[1]:>4}  near={r['near']} far_relayed={r['far_relayed']}  "
             f"{'won' if verdict(int(r['near']), int(r['far_relayed'])) else 'lost'}")
        return r

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        readings = list(pool.map(one, plan))

    exams = sorted({r["regard"]["campaign"]["exam"] for r in readings})
    majority = readings[0]["regard"]["campaign"]["majority"]
    # Comparable to the bench's rows when the regime is theirs: the cells, the seeds, the exam.
    gaps = [g for g, bad in [(f"cells {cells} ≠ {EXAM_CELLS}", set(EXAM_CELLS) != set(cells)),
                             (f"seeds {seeds} ≠ the canonical {canonical}", sorted(seeds) != sorted(canonical)),
                             (f"exam of {exams} episode(s), not {EXAM_EPISODES}", exams != [EXAM_EPISODES])] if bad]
    if any(r["bench_version"] != readings[0]["bench_version"] for r in readings):
        gaps.append("multiple benchmark versions")
    references = _references(cells, seeds, name_to_id)
    if any(row["cells"].get(c, {}).get("of") != len(seeds) for row in references for c in cells):
        gaps.append("incomplete D1 reference coverage")
    text, code = _matrix(out, cells, seeds)
    _err(text)
    if code != 0:
        gaps.append("matrix validation failed; see matrix.txt")
    card = {"answer": {"agent": "external", "cells": cells, "seeds": seeds, "exam": exams[0] if len(exams) == 1 else exams,
                       "majority": majority, "semantics": readings[0]["semantics"],
                       "bench_version": readings[0]["bench_version"], "build_stamp": readings[0]["build_stamp"],
                       "comparable": not gaps, "gaps": gaps,
                       "rows": [{"label": "yours", "source": out, "build_stamp": readings[0]["build_stamp"],
                                 "cells": _row(readings, name_to_id)}] + references,
                       "matrix": "matrix.txt" if code == 0 else None,
                       "versions": v, "harness": "local"},
            "receipt": None, "warning": "local scorecard: unsigned — only the arena's server signs"}
    path = os.path.join(out, "exam.scorecard.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, ensure_ascii=False)
    print(json.dumps({"scorecard": path, "comparable": not gaps,
                      "won": {c: f"{x['won']}/{x['of']}" for c, x in card["answer"]["rows"][0]["cells"].items()}}))
    return 0
