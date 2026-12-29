"""The arena on this wheel: Game is play, the golden against native Rust, the assets are
the bench's, the CLI plays dry, and the local MCP server keeps stdout for the protocol."""

import json
import os
import shutil
import subprocess
import threading
import sys

import pytest

import gatherelay
from gatherelay import arena
from gatherelay import Game

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def walk(g, ticks=120):
    for t in range(ticks):
        if g.done:
            break
        v = g.observe_both()
        out = g.step(v[0]["legal"][t % len(v[0]["legal"])], v[1]["legal"][(t + 1) % len(v[1]["legal"])])
        assert out["ok"], out


def test_the_bundled_references_equal_the_published_results():
    bundled = os.path.join(os.path.dirname(gatherelay.__file__), "assets", "references")
    public = os.path.join(REPO, "bench", "results", "D1_v1")
    packaged = os.path.join(bundled, "D1_v1")
    names = {name for name in os.listdir(public) if name.endswith(".json")}
    assert "MANIFEST.json" in names
    assert names == {name for name in os.listdir(packaged) if name.endswith(".json")}
    for name in names:
        with open(os.path.join(packaged, name), "rb") as a, open(os.path.join(public, name), "rb") as b:
            assert a.read() == b.read(), f"D1_v1/{name}: re-copy it from bench/results"


def test_the_golden_python_equals_native_rust_byte_for_byte():
    if shutil.which("cargo") is None:
        pytest.skip("the golden compares with native Rust: no cargo here")
    native = subprocess.run(["cargo", "run", "-q", "-p", "gatherelay", "--example", "play_golden"],
                            cwd=REPO, capture_output=True, text=True, check=True).stdout.strip().splitlines()
    # `zip` stops at the shorter side: a missing cell would pass in silence without this
    assert len(native) == len(gatherelay.cells()), "the native golden and the wheel do not name the same cells"
    for line, c in zip(native, gatherelay.cells()):
        g = Game(c["id"], 11)
        walk(g)
        assert g.replay_text() == line, f"{c['id']}: the wheel and native Rust DIFFER"


def test_a_refusal_is_data_and_the_world_does_not_move():
    g = Game("C1", 11)
    before = g.replay_text()
    out = g.step("pick_up", "up")
    assert out == {"ok": False, "refusal": out["refusal"]} and out["refusal"]["refused"] == "illegal"
    assert g.replay_text() == before


def test_rates_are_never_clamped_and_none_where_nothing_is_reachable():
    r = Game("C1", 11).rates()
    assert r == {"relayed": 0.0, "total": 0.0}


def test_the_bundled_assets_are_the_bench_files_byte_for_byte():
    pkg = os.path.join(HERE, "..", "python", "gatherelay", "assets")
    for name, src in [("arena_rules.json", os.path.join(REPO, "bench", "fixtures", "arena_rules.json")),
                      ("replay_player.html", os.path.join(REPO, "crates", "gatherelay-harness", "assets", "replay_player.html")),
                      # 01/11 — the tutor's demonstrations, for `--demos` and `--parity`
                      *[(f"demos/{c}.txt", os.path.join(REPO, "bench", "fixtures", "demos", f"{c}.txt")) for c in ("C1", "C2", "C3", "C4")]]:
        with open(os.path.join(pkg, name), "rb") as a, open(src, "rb") as b:
            assert a.read() == b.read(), f"{name} drifted from its source — re-copy it"


def test_the_cli_plays_dry_and_writes_an_unsigned_card(tmp_path):
    out = subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--dry", "--cell", "C2", "--out", str(tmp_path), "--quiet"],
                         capture_output=True, text=True, check=True)
    res = json.loads(out.stdout)
    assert res["end"] == "done" and "verdict" in res["score"]
    cards = [f for f in os.listdir(tmp_path) if f.endswith(".scorecard.json")]
    card = json.load(open(tmp_path / cards[0]))
    assert card["receipt"] is None and "unsigned" in card["warning"]


def test_play_alone_shows_a_real_relay(tmp_path):
    out = subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--cell", "C1", "--out", str(tmp_path)],
                         capture_output=True, text=True, check=True)
    score = json.loads(out.stdout)["score"]
    assert score["relays"] == 25 and score["far"] == 149 and score["verdict"] is True
    assert "recorded" in out.stderr


def test_a_model_without_its_key_refuses_before_playing(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    out = subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--llm", "claude-haiku-5-5", "--out", str(tmp_path)],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 2 and "ANTHROPIC_API_KEY" in out.stderr
    assert os.listdir(tmp_path) == []


def test_the_teaching_reading_is_plays_and_helping_needs_a_losing_witness():
    # the reading is play's (Rust), never recomputed here.
    assert gatherelay.teaching_reading(False, True) == "helped"
    assert gatherelay.teaching_reading(True, False) == "hurt"
    assert gatherelay.teaching_reading(True, True) == "unchanged"
    assert gatherelay.teaching_reading(False, False) == "unchanged"


def test_settings_are_bounded_and_written_into_the_card(tmp_path):
    from gatherelay import arena
    for bad in ({"plan_max": 0}, {"plan_max": 21}, {"memory": 13}, {"memory": -1}):
        with pytest.raises(SystemExit):
            arena.Settings(**bad)
    subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--dry", "--cell", "C1", "--out", str(tmp_path),
                    "--quiet", "--plan-max", "5", "--memory", "3"], capture_output=True, text=True, check=True)
    card = json.load(open(tmp_path / next(f for f in os.listdir(tmp_path) if f.endswith(".scorecard.json"))))
    assert card["answer"]["settings"] == {"team_plan_by": "model", "plan_max": 5, "memory": 3, "lesson": False, "jokers": 0,
                                          "seat_by": "smart", "seat_calls": 150,
                                          "effort_requested": None, "effort_sent": None}


def test_a_lesson_plays_the_witness_then_the_same_game_taught(tmp_path):
    lesson = tmp_path / "lesson.md"
    lesson.write_text("Go far, drop at the middle.", encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--dry", "--cell", "C1", "--out", str(tmp_path),
                          "--quiet", "--lesson", str(lesson)], capture_output=True, text=True, check=True)
    res = json.loads(out.stdout)
    assert res["reading"] == gatherelay.teaching_reading(res["witness"], res["taught"])
    roles = {json.load(open(tmp_path / f))["answer"]["lesson_role"]: json.load(open(tmp_path / f))["answer"]["settings"]["lesson"]
             for f in os.listdir(tmp_path) if f.endswith(".scorecard.json")}
    assert roles == {"witness": False, "taught": True}, roles
    assert any(f.endswith(".lesson.json") for f in os.listdir(tmp_path))


def test_the_human_seat_plays_its_own_plan_beside_the_model(tmp_path):
    out = subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--dry", "--track", "human", "--cell", "C1",
                          "--out", str(tmp_path), "--quiet"], input="up up\nright\nquit\n",
                         capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["end"] == "stopped"
    card = json.load(open(tmp_path / next(f for f in os.listdir(tmp_path) if f.endswith(".scorecard.json"))))
    assert card["answer"]["track"] == "human" and card["answer"]["human_seat"] == 0
    played = [json.loads(line) for line in open(tmp_path / next(f for f in os.listdir(tmp_path) if f.endswith(".jsonl")))]
    assert played and played[0]["plans"][0] == ["up", "up"], played


def test_check_passes_on_this_wheel():
    subprocess.run([sys.executable, "-m", "gatherelay.cli", "check"], check=True, capture_output=True)


def test_the_local_mcp_server_speaks_only_protocol_on_stdout():
    pytest.importorskip("mcp")
    p = subprocess.Popen([sys.executable, "-m", "gatherelay.cli", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    timeout = threading.Timer(30, p.kill)
    timeout.daemon = True
    timeout.start()
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}
    p.stdin.write(json.dumps(init) + "\n")
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n")
    p.stdin.flush()
    try:
        lines = [p.stdout.readline(), p.stdout.readline()]
    finally:
        timeout.cancel()
        p.kill()
        p.wait(timeout=5)
    msgs = [json.loads(l) for l in lines]  # a stray non-JSON line would raise here
    names = sorted(t["name"] for t in msgs[1]["result"]["tools"])
    assert names == ["act", "arena_rules", "joker", "look", "new_game", "scorecard"]  # the hosted arena's six


def test_the_verdict_is_plays_dual_boolean():
    assert gatherelay.verdict(1, 1) and not gatherelay.verdict(0, 5) and not gatherelay.verdict(5, 0)





def test_a_joker_is_plays_tutor_counted_and_refused_once_spent():
    """🃏 A seat that answers ["joker"] plays the tutor's gesture on its own view; the
    budget is counted, and once it is spent the seat that insists refuses."""
    from gatherelay import arena

    class Jokers:
        model, calls = "jokers", 0

        def __init__(self):
            self.transcript = []

        def ask(self, system, user, **kw):
            assert "jokers for the whole game" in system  # the budget is said
            return '["joker"]'

    g, s = Game("C1", 11), arena.Settings(team_plan="", jokers=2)
    expected = [Game("C1", 11).joker(0), Game("C1", 11).joker(1)]
    lines = []
    end, _ = arena.play_duo(g, Jokers(), log=lines.append, settings=s)
    assert s.jokers_given == [[0, 0], [0, 1]], s.jokers_given
    assert lines[:2] == [f"gatherer_0: joker → {expected[0]}", f"gatherer_1: joker → {expected[1]}"]
    assert end == "refused" and s.as_card()["jokers"] == 2
    with pytest.raises(SystemExit):
        arena.Settings(jokers=101)


def test_the_local_mcp_joker_is_plays_tutor_and_counted():
    """🃏 The local server's ``joker`` is the hosted arena's: the tutor's gesture on the seat's
    own view, counted against the declared budget, refused once spent — never a crash."""
    pytest.importorskip("mcp")
    p = subprocess.Popen([sys.executable, "-m", "gatherelay.cli", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    timeout = threading.Timer(30, p.kill)
    timeout.daemon = True
    timeout.start()
    send = lambda m: (p.stdin.write(json.dumps(m) + "\n"), p.stdin.flush())  # noqa: E731

    def call(i, name, args):
        send({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}})
        return json.loads(json.loads(p.stdout.readline())["result"]["content"][0]["text"])

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}})
        p.stdout.readline()
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        g = call(2, "new_game", {"cell": "C1", "seed": 11, "jokers": 1})
        for idx in range(20, 28):
            send({"jsonrpc": "2.0", "id": idx, "method": "tools/call",
                  "params": {"name": "look", "arguments": {"game": g["game"]}}})
        results = [json.loads(p.stdout.readline()) for _ in range(8)]
        assert {r["id"] for r in results} == set(range(20, 28))
        assert all("views" in json.loads(r["result"]["content"][0]["text"]) for r in results)
        assert call(28, "look", {"game": "missing"})["refused"] == "unknown_game"
        assert call(29, "act", {"game": g["game"], "plan": []})["refused"] == "bad_plan"
        first = call(3, "joker", {"game": g["game"], "gatherer": 0})
        assert first["action"] == Game("C1", 11).joker(0) and first["used"] == 1
        assert call(4, "joker", {"game": g["game"], "gatherer": 1})["refused"] == "jokers_spent"
        assert call(5, "scorecard", {"game": g["game"]})["answer"]["jokers"] == [[0, 0]]
    finally:
        timeout.cancel()
        p.kill()
        p.wait(timeout=5)


# 01/11 — the strict parity, P-duo, played at home (« jouer depuis MCP / clef API / local »).
def test_the_cli_plays_the_parity_each_seat_its_own_plan_on_a_nonce(tmp_path):
    out = subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--dry", "--parity", "--cell", "C4", "--out", str(tmp_path), "--quiet"],
                         capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["end"] in ("done", "spent")
    card = json.load(open(tmp_path / [f for f in os.listdir(tmp_path) if f.endswith(".scorecard.json")][0]))["answer"]
    s = card["settings"]
    assert s["team_plan"] == "per_seat" and s["laws"] and s["demos"] and s["lesson"] and s["seat_by"] == "tools"
    assert s["memory"] == 12 and s["seat_calls"] == 150 and s["jokers"] == 0 and not s["stop_at_verdict"]
    assert card["team_plan"] == ["", ""]  # each seat its own (a dry seat writes none), never one read by both
    assert card["entropy"] and card["seed"] not in (11, 42, 97, 123, 777)  # a map drawn by a nonce


def test_the_parity_refuses_a_plan_read_by_both_seats():
    import pytest
    with pytest.raises(SystemExit):
        arena.Settings(team_plan="walk together", team_plan_mode="per_seat")
    with pytest.raises(SystemExit):
        arena.Settings(team_plan_mode="both")


def test_each_seat_is_asked_its_own_plan_alone():
    asked = []

    class Model:
        def ask(self, system, user, who="", step=None):
            asked.append(who)
            return "my plan"

    m = Model()
    plans = arena._seat_plans(m, arena.Settings(team_plan_mode="per_seat", laws=True, seat_by="tools"))
    assert plans == ["my plan", "my plan"] and asked == ["plan_0", "plan_1"]


def test_the_demos_of_c1r_are_c1s():
    assert arena.demos_of("C1R") == arena.demos_of("C1") and "Demonstration" in arena.demos_of("C4")


@pytest.mark.parametrize("endpoint,limit", [
    ("https://api.openai.com/v1/", "max_completion_tokens"),
    ("http://localhost:8000/v1", "max_tokens"),
])
def test_openai_token_limit(monkeypatch, endpoint, limit):
    from unittest.mock import Mock

    sdk = Mock()
    client = sdk.OpenAI.return_value
    client.base_url = endpoint
    create = client.chat.completions.create
    create.return_value.choices = [Mock()]
    create.return_value.choices[0].message.content = "up"
    monkeypatch.setattr(arena, "_sdk", lambda name: sdk)
    provider = arena.Provider("openai", "test", base_url=endpoint)
    assert provider.ask("rules", "view") == "up"
    create.assert_called_once()
    limits = {k: v for k, v in create.call_args.kwargs.items() if k.endswith("tokens")}
    assert limits == {limit: 2048}
    assert provider.effort_sent is None


def test_astra_responses_on_openai(monkeypatch):
    from unittest.mock import Mock

    sdk = Mock()
    client = sdk.OpenAI.return_value
    client.base_url = "https://api.openai.com/v1/"
    create = client.responses.create
    create.return_value.output_text = "left"
    create.return_value.usage.input_tokens = 20
    create.return_value.usage.output_tokens = 8
    monkeypatch.setattr(arena, "_sdk", lambda name: sdk)
    provider = arena.Provider("openai", "gpt-6.3-astra")
    assert provider.ask("rules", "view") == "left"
    create.assert_called_once_with(model="gpt-6.3-astra", instructions="rules", input="view",
                                   store=False, max_output_tokens=2048, reasoning={"effort": "low"})
    client.chat.completions.create.assert_not_called()
    assert provider.effort_sent == "low"
    assert provider.transcript[0]["usage"] == {"input": 20, "output": 8}


def test_duo_preserves_provider_failure():
    from unittest.mock import Mock

    provider = arena.Provider.__new__(arena.Provider)
    provider.transcript = []
    provider.ask = Mock(side_effect=RuntimeError("provider unavailable"))
    with pytest.raises(RuntimeError, match="provider unavailable"):
        arena._ask_together(provider, [("", "", "a", 0), ("", "", "b", 0)])


def test_control_character_paste_is_rejected(monkeypatch, capsys):
    import getpass
    from gatherelay import cli

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_has_terminal", lambda: True)
    monkeypatch.setattr(getpass, "getpass", lambda prompt: chr(22))
    assert not cli._ask_key("OPENAI_API_KEY")
    assert "OPENAI_API_KEY" not in os.environ
    assert "Nothing was sent" in capsys.readouterr().err


def test_parity_billing_notice_precedes_provider(monkeypatch, tmp_path, capsys):
    from gatherelay import cli

    def fake(a, settings):
        msg = capsys.readouterr().err
        assert "150 game calls per seat" in msg and "one initial plan each" in msg
        assert "retries" in msg and "billed" in msg
        assert "does not send --effort" in msg
        return "stopped", {}, "local"

    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setattr(cli, "_one_game", fake)
    assert cli.main(["play", "--llm", "fake", "--effort", "high", "--parity",
                     "--out", str(tmp_path)]) == 1


def test_mcp_registers_only_finished_game_folder(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from gatherelay import history, mcp_local
    monkeypatch.setenv("GATHERELAY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(mcp_local, "OUT", str(tmp_path / "games"))
    game = Mock(cell="C1", seed=11, done=False)
    game.replay.return_value = [{}]
    game.score.return_value = {"verdict": False}
    mcp_local._save("id", game, {}, [])
    assert not history.folders()
    game.done = True
    mcp_local._save("id", game, {}, [])
    assert tmp_path / "games" in history.folders()


@pytest.mark.skipif(not shutil.which("node"), reason="Node runs the actual bundled player logic")
def test_legacy_player_and_budget_outcome():
    from importlib.resources import files
    import re
    assets = files("gatherelay").joinpath("assets")
    script = assets.joinpath("history.html").read_text(encoding="utf-8")
    status = re.search(r"function status[(]g[)] [{].*?\n  [}]", script, re.S)[0]
    for name in ("arena_player.html", "replay_player.html"):
        page = assets.joinpath(name).read_text(encoding="utf-8")
        verdict = re.search(r"const won = (.*?);", page)[1]
        js = "const tr=en=>en; " + status + "\nconst won=(r,carried=null)=>" + verdict + ";"
        js += """
        const assert=require('node:assert/strict');
        for(const [near,relayed,ok] of [[1,0,false],[0,1,false],[1,1,true]]){
          const r={near,relayed,far:2};
          assert.equal(won(r),ok);
          assert.equal(won(r,!ok),!ok);
          assert.equal(status({data:[{}, {banked:{near,far:2,far_relayed:relayed}}]}).startsWith("Won"),ok);
        }
        assert.equal(status({data:[{verdict:true,budget_stopped:true}]}),"Won ✓ · Budget exhausted");
        """
        subprocess.run(["node", "-"], input=js.encode(), check=True, timeout=10)


def test_provider_diagnostic_without_secret(monkeypatch, tmp_path, capsys):
    from gatherelay import cli

    def fail(*args):
        raise RuntimeError("https://user:secret@example.invalid")

    monkeypatch.setattr(arena, "play_duo", fail)
    assert cli.main(["play", "--dry", "--quiet", "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "provider configuration" in err and "secret" not in err
