"""`gatherelay exam` on the trivial learner: the seat speaks the wire, the bench runs the arm,
and the scorecard has the shape of the bench's own rows — its arms are the bench's readings."""

import io
import json
import os
import subprocess
import sys

from gatherelay.seat import RandomMasked, serve

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def test_the_seat_answers_the_wire_and_stays_inside_the_mask():
    lines = [{"t": "hello", "protocol": 2, "world": "Gatherelay-v1", "n_actions": 8, "obs_len": 22},
             {"t": "reset", "episode": 0},
             {"t": "act", "features": [0.0] * 22, "legal": [2, 5], "exam": False},
             {"t": "observe", "action": 2, "reward": 0.0, "next_features": [0.0] * 22, "done": False},
             {"t": "act", "features": [0.0] * 22, "legal": [7], "exam": True},
             {"t": "bye"}]
    out = io.StringIO()
    serve(RandomMasked(seed=1), io.StringIO("".join(json.dumps(x) + "\n" for x in lines)), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert replies[0] == {"t": "hello", "protocol": 1, "name": "random-masked"}
    assert [r["t"] for r in replies] == ["hello", "ack", "act", "ack", "act", "ack"]
    assert replies[2]["action"] in (2, 5) and replies[4]["action"] == 7


def test_exam_runs_dry_on_the_random_learner_and_files_the_benchs_shape(tmp_path):
    env = dict(os.environ)
    agent = json.dumps([sys.executable, "-m", "gatherelay.seat"])
    p = subprocess.run([sys.executable, "-m", "gatherelay.cli", "exam", "--agent", agent,
                        "--cells", "C1", "--seeds", "11,42", "--out", str(tmp_path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    head = json.loads(p.stdout.strip().splitlines()[-1])
    assert head["comparable"] is False  # one cell, two seeds: not the bench's regime, and it says so
    with open(head["scorecard"], encoding="utf-8") as f:
        card = json.load(f)
    run = os.path.dirname(head["scorecard"])
    a = card["answer"]
    assert card["receipt"] is None and "unsigned" in card["warning"]
    assert a["exam"] == 50 and a["majority"] == 3 and a["gaps"]
    assert [r["label"] for r in a["rows"]] == [
        "yours", "Q-learning", "SARSA", "Monte-Carlo", "Behavioural cloning", "Neural BC + brief PPO"
    ]

    # Every row has the same shape: per cell, won/of and the arms with play's verdict.
    for row in a["rows"]:
        assert set(row) == {"label", "source", "build_stamp", "cells"}
        assert list(row["cells"]) == ["C1"], row["label"]
        c = row["cells"]["C1"]
        assert c["of"] == 2 and c["won"] == sum(x["verdict"] for x in c["arms"])
        assert [x["seed"] for x in c["arms"]] == [11, 42]
        for x in c["arms"]:
            assert set(x) == {"seed", "near", "far", "far_relayed", "reach_far", "reach_total", "verdict"}

    # The arm on disk IS the bench's reading: the same fields as an archived D1 arm.
    with open(os.path.join(run, "external_C1_11.json"), encoding="utf-8") as f:
        mine = json.load(f)
    with open(os.path.join(REPO, "bench", "results", "D1_v1", "q_C1_11.json"), encoding="utf-8") as f:
        theirs = json.load(f)
    assert mine["model"] == "EXT" and mine["cell"] == theirs["cell"] and mine["seed"] == 11
    assert set(theirs) - {"regard", "reports"} <= set(mine)
    assert mine["reach_far"] == theirs["reach_far"]  # same world, same seed
    # And the bench pronounced the matrix itself, with the outside seat in it.
    with open(os.path.join(run, "matrix.txt"), encoding="utf-8") as f:
        assert "The outside seat" in f.read()
