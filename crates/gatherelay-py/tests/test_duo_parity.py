"""THE DUO, IN TWO LANGUAGES, IS ONE HARNESS.

The arena page plays the duo in TypeScript (``arena/site/src/lib/duo.ts``), the player's own
machine in Python (``gatherelay.arena``). Same world is not enough: the same PROMPTS, the same
asks, the same notes and the same replay are what make a game played at home comparable to one
played in the page. This test plays one whole C1 game with a scripted model — it misses a plan
once, and once answers an illegal action, so the notes are exercised too — and holds it to the
recording ``bench/fixtures/parity/duo_smart_C1.json``. The page's ``test/parity.test.ts`` holds the
TypeScript harness to the very same recording (vendored by ``arena/scripts/vendor.mjs``).

    GATHERELAY_UPDATE_PARITY=1 pytest tests/test_duo_parity.py   # re-record, then re-vendor
"""

import json
import os

from gatherelay import Game, arena

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "..", "..", "..", "bench", "fixtures", "parity", "duo_smart_C1.json")


def scripted(view):
    """The scripted model — `parity.test.ts`'s `scripted`, line for line. It relays the basket
    one cell at a time and never takes back its own; it misses a plan once and answers an
    action that does not exist once, so both notes are exercised."""
    legal, obs, recent = view["legal"], view["obs"], view["recent"]
    carrying = obs.get("carrying")
    if "note" not in view:
        if view["you_are"] == "gatherer_0" and len(recent) == 2:
            return "I would rather think about it."  # no plan: the seat is asked once more
        if view["you_are"] == "gatherer_1" and len(recent) == 3:
            return '["fly"]'  # an action that does not exist: the world refuses it
    if "harvest" in legal:
        return '["harvest"]'
    just_dropped = bool(recent) and recent[-1].endswith("drop")
    if carrying is None and "pick_up" in legal and not just_dropped:
        return '["pick_up"]'
    if carrying is not None and carrying["carried"] >= 1 and "drop" in legal:
        return '["drop"]'
    if carrying is not None:
        return '["left"]'
    baskets = obs.get("baskets") or []
    if baskets and not just_dropped:
        dx = baskets[0]["dx"]
        return json.dumps(["right"] * dx if dx > 0 else ["left"] * -dx, separators=(",", ":")) if dx else '["down","up"]'
    return '["right","right","right","right"]'


class Scripted:
    model, calls = "scripted", 0

    def __init__(self):
        self.transcript, self.systems, self.asks = [], [], []  # transcript: the world's rows

    def ask(self, system, user, who="", step=None):
        self.calls += 1
        if system not in self.systems:
            self.systems.append(system)
        answer = "TEAM PLAN: relay the basket one cell at a time." if who == "team_plan" else scripted(json.loads(user))
        self.asks.append({"who": who, "step": step, "system": self.systems.index(system), "user": user, "answer": answer})
        return answer


def play():
    g, p = Game("C1", 11), Scripted()
    end, team_plan = arena.play_duo(g, p, log=lambda m: None, settings=arena.Settings(seat_by="smart"))
    return {"end": end, "team_plan": team_plan, "systems": p.systems, "calls": p.asks,
            "harness": p.harness, "score": g.score(), "replay": g.replay()}


def test_the_python_duo_plays_the_recorded_game():
    got = play()
    if os.environ.get("GATHERELAY_UPDATE_PARITY"):
        os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(got, f, ensure_ascii=False, indent=1)
            f.write("\n")
    with open(FIXTURE, encoding="utf-8") as f:
        want = json.load(f)
    assert got["calls"] == want["calls"]
    assert got["systems"] == want["systems"]
    assert got["replay"] == want["replay"]
    assert (got["end"], got["score"], got["harness"]) == (want["end"], want["score"], want["harness"])


def test_the_recording_exercises_what_it_claims():
    rec = play()
    notes = [json.loads(c["user"]).get("note", "") for c in rec["calls"] if c["who"] != "team_plan"]
    assert "Your last answer contained no JSON array of action names." in notes
    assert any(n.startswith("The world refused your first action:") for n in notes)
    assert rec["harness"]["tail_replays"] > 0  # the smart seat replayed a chosen tail
    assert len(rec["systems"]) == 2  # the team-plan context, then ONE prefix for both seats
    assert rec["systems"][1].endswith("TEAM PLAN (frozen before the game):\nTEAM PLAN: relay the basket one cell at a time.")
    assert rec["score"]["relays"] > 0  # real relays, judged by the world
    assert rec["end"] == "stopped" and max(rec["harness"]["asks_per_seat"]) == arena.SEAT_CALLS  # the budget stop, too
