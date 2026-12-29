"""``gatherelay teach``: the manager challenge, played at home.

    gatherelay teach --agent "python my_manager.py" --student sarsa --cell C2

Your manager is a process that speaks the bench's agent protocol. For each student and seed, the
bench runs the witness (the student alone), then the taught arm (the same student, seed and budget,
calling your manager on every blank row). The exam is played without the manager. The two verdicts
are play's, and play reads the pair: helped, unchanged or hurt.
"""

import json
import os
import re
import subprocess
import sys
import time

from .game import teaching_reading, verdict

SEEDS = [11, 42, 97, 123, 777]  # the canonical seeds (`play::CANONICAL_SEEDS`)
STUDENTS = {"q": "q", "sarsa": "sarsa", "mc": "mc", "sarsa_lambda": "sarsa-lambda"}
RESULT = re.compile(r"RESULT: near=(\d+) far=(\d+) \(REL (\d+)\)")


def _arm(student, cell, seed, assist, agent):
    cmd = [sys.executable, "-m", "gatherelay._cooperation",
           "--model", student, "--cell", cell, "--seed", str(seed), "--assist", assist]
    if agent:
        cmd += ["--agent", agent]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = RESULT.search(out.stdout + out.stderr)
    if not m:
        tail = (out.stdout + out.stderr).strip().splitlines()[-3:]
        raise SystemExit(f"the bench gave no RESULT line for {student} {cell} {seed} {assist}: {tail}")
    near, far, relayed = (int(x) for x in m.groups())
    return {"near": near, "far": far, "far_relayed": relayed, "verdict": verdict(near, relayed)}


def run(a):
    students = [s.strip() for s in a.student.split(",") if s.strip()]
    for s in students:
        if s not in STUDENTS:
            raise SystemExit(f"unknown student {s!r}: one of {', '.join(STUDENTS)}")
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else SEEDS
    rows = []
    for s in students:
        for seed in seeds:
            w = _arm(STUDENTS[s], a.cell, seed, "none", None)
            t = _arm(STUDENTS[s], a.cell, seed, "call-manager", a.agent)
            reading = teaching_reading(w["verdict"], t["verdict"])
            rows.append({"student": s, "cell": a.cell, "seed": seed, "witness": w, "taught": t, "reading": reading})
            print(f"{s:13} {a.cell} {seed:>4}  witness {'won' if w['verdict'] else 'lost':4} -> "
                  f"taught {'won' if t['verdict'] else 'lost':4}  {reading}", file=sys.stderr, flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"manager_{a.cell}_{int(time.time())}.json")
    card = {"manager": a.agent, "cell": a.cell, "seeds": seeds, "rows": rows,
            "warning": "local: the manager's harness is not verified — the judge replays an algorithmic manager in CI"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    tally = {k: sum(1 for r in rows if r["reading"] == k) for k in ("helped", "unchanged", "hurt")}
    print(json.dumps({"report": path, **tally}))
    return 0
