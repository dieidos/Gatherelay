"""What a data scientist tries first, through the community's own tools."""

import collections
import json

import pytest
from pettingzoo import ParallelEnv
from pettingzoo.test import parallel_api_test, parallel_seed_test
from pettingzoo.utils.conversions import parallel_to_aec

import gatherelay
from gatherelay import arena


def play(env, seed=11):
    _, infos = env.reset(seed=seed)
    while env.agents:
        actions = {a: env.action_space(a).sample(infos[a]["action_mask"]) for a in env.agents}
        _, _, _, _, infos = env.step(actions)


def test_the_loop_everyone_knows_runs_to_its_end():
    env = gatherelay.make("Gatherelay-C1-v1")
    assert isinstance(env, ParallelEnv)
    play(env)
    env.close()
    assert env.scorecard()["steps"] > 0 and env.scorecard()["signed"] is False


@pytest.mark.parametrize("bad", ["CartPole-v1", "Gatherelay-C1-v9", "Gatherelay-nope-v1"])
def test_make_refuses_what_it_does_not_hold(bad):
    with pytest.raises(ValueError):
        gatherelay.make(bad)


@pytest.mark.parametrize("cell", ["C1", "C2", "C3", "C4", "C5"])
def test_pettingzoo_accepts_every_cell(cell):
    parallel_api_test(gatherelay.make(f"Gatherelay-{cell}-v1"), num_cycles=400)


def test_pettingzoo_finds_it_deterministic():
    parallel_seed_test(lambda: gatherelay.make("Gatherelay-C3-v1"))


def test_it_converts_to_aec():
    env = parallel_to_aec(gatherelay.make("Gatherelay-C1-v1"))
    env.reset(seed=1)
    assert env.agent_selection == "gatherer_0"


def test_supersuit_accepts_it():
    supersuit = pytest.importorskip("supersuit")
    env = supersuit.pettingzoo_env_to_vec_env_v1(gatherelay.make("Gatherelay-C1-v1"))
    observations, _ = env.reset(seed=1)
    assert observations.shape == (2, 22)


def test_ansi_draws_the_world_and_follows_it():
    env = gatherelay.make("Gatherelay-C1-v1", render_mode="ansi")
    env.reset(seed=11)
    first = env.render()
    assert first.startswith("step 0/") and "F" in first and "1" in first
    env.step({a: 3 for a in env.agents})
    after = env.render()
    assert after.startswith("step 1/") and "C" in after


def test_the_scorecard_is_the_games():
    env = gatherelay.make("Gatherelay-C3-v1")
    play(env, seed=42)
    game = gatherelay.Game("C3", 42)
    env_card = env.scorecard()
    assert env_card["seed"] == 42 and set(env_card["score"]) == set(game.score())


def test_human_opens_the_replay_once_at_close(monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    env = gatherelay.make("Gatherelay-C1-v1", render_mode="human")
    play(env)
    assert env.render() is None and opened == []
    env.close()
    env.close()
    assert len(opened) == 1
    assert env.scorecard()["steps"] > 0


def test_a_preset_has_no_replay_and_says_so():
    with pytest.raises(ValueError):
        gatherelay.GatherelayParallelEnv(preset="small", render_mode="ansi")
    env = gatherelay.GatherelayParallelEnv(preset="small")
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.scorecard()


def run_cli(*args, cwd=None):
    import subprocess
    import sys

    return subprocess.run([sys.executable, "-m", "gatherelay.cli", *args], capture_output=True, text=True, cwd=cwd)


@pytest.mark.parametrize("args", [("play", "--cell", "nope"), ("play", "--seed", "-1"), ("play", "--dry", "--demos", "--cell", "C5"), ("report", "absent")])
def test_a_mistake_gets_a_sentence_not_a_traceback(args, tmp_path):
    out = run_cli(*args, "--out", str(tmp_path)) if args[0] == "play" else run_cli(*args, cwd=tmp_path)
    assert out.returncode == 1 and out.stderr.startswith("gatherelay: ") and "Traceback" not in out.stderr
    assert "Errno" not in out.stderr and "WinError" not in out.stderr and "convert" not in out.stderr


def test_viz_without_a_replay_says_so(tmp_path):
    out = run_cli("viz", str(tmp_path), "--no-open")
    assert out.returncode == 1 and "no replay" in out.stderr


def test_viz_names_the_player_the_distance_and_the_conditions(tmp_path):
    from gatherelay import cli

    for args in (("--cell", "C1"), ("--cell", "C4", "--dry"), ("--cell", "C5", "--dry")):
        assert run_cli("play", *args, "--out", str(tmp_path)).returncode == 0
    labels = sorted(cli._label(str(p), json.load(open(p))[0]) for p in tmp_path.glob("*.json") if not p.name.endswith(".scorecard.json"))
    assert labels == ["llm-dry · full · generalization", "llm-dry · long · composition", "recorded-demonstration · small · classic"]
    assert cli._label("mc_full_classic_amalgam.json", {}) == "mc · full · classic"
    assert cli._label("external_C3_11.exam0.json", {}) == "external · small · generalization"


def test_viz_keeps_repeated_games_across_folders_and_cells(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from gatherelay import cli, history
    import os

    monkeypatch.setenv("GATHERELAY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.time, "time", lambda: 1700000000)
    for folder, cell in [("first", "C1"), ("first", "C1"), ("other", "C5")]:
        assert cli.main(["play", "--cell", cell, "--out", folder]) == 0
    assert history.folders() == {tmp_path / "first", tmp_path / "other"}
    recent = next((tmp_path / "other").glob("duo*000.json"))
    os.utime(recent, (2000000000, 2000000000))
    games = list(history.replays([*history.folders(), recent], cli._label))
    assert [g["cell"] for g in games] == ["C5", "C1", "C1"]
    assert len({g["name"] for g in games}) == 3
    assert games[1]["model"] == games[2]["model"]
    monkeypatch.setattr(history.tempfile, "gettempdir", lambda: str(tmp_path))
    assert cli.main(["viz", "--no-open"]) == 0
    page = Path(capsys.readouterr().out.strip().splitlines()[-1]).read_text(encoding="utf-8")
    assert all(f'<select id="{control}"' in page for control in ("hist-model", "hist-game"))
    assert "hist-prev" not in page and "hist-next" not in page
    assert "hist-search" not in page and "hist-popup" not in page
    assert "hist-marks" not in page and "hist-cell" not in page
    assert "__BUNDLE__" not in page and "gr-more" not in page and "gr-note" not in page
    assert "160));\\n" not in page
    assert all(g["name"] in page for g in games)
    assert cli.main(["viz", str(recent), "--no-open"]) == 0
    assert games[1]["name"] not in Path(capsys.readouterr().out.strip().splitlines()[-1]).read_text(encoding="utf-8")


def test_viz_excludes_interrupted_games_and_keeps_completed_losses(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from gatherelay import cli, history

    monkeypatch.setenv("GATHERELAY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(history.tempfile, "gettempdir", lambda: str(tmp_path))
    folder = tmp_path / "archives"
    folder.mkdir()
    replay = gatherelay.Game("C5", 11).replay()
    (folder / "test.json").write_text(json.dumps(replay))
    (folder / "test.scorecard.json").write_text(json.dumps({"answer": {
        "model": "</script><b>unsafe", "end": "interrupted: ValueError", "team_plan": "private text"}}))
    replay[0]["verdict"] = False
    (folder / "loss.json").write_text(json.dumps(replay))
    (folder / "loss.scorecard.json").write_text(json.dumps({"answer": {
        "model": "</script><b>unsafe", "end": "done", "team_plan": "private text"}}))
    for name, text in [("broken", "{"), ("empty", "[]"), ("other", "[{}]"), ("junk", "[1,2]")]:
        (folder / (name + ".json")).write_text(text)
    assert cli.main(["viz", "--no-open", "--remember", str(folder)]) == 0
    assert history.folders() == {folder}
    games = list(history.replays([folder], cli._label))
    assert len(games) == 1 and games[0]["name"] == "loss.json"
    page = Path(capsys.readouterr().out.strip().splitlines()[-1]).read_text(encoding="utf-8")
    assert "test.json" not in page and "loss.json" in page
    assert "</script><b>unsafe" not in page and "private text" not in page


def test_each_language_button_speaks_its_language():
    from importlib.resources import files

    html = files("gatherelay").joinpath("assets/replay_player.html").read_text(encoding="utf-8")
    assert "getElementById('gr-lang-fr').onclick=()=>{LANG='fr';" in html
    assert "getElementById('gr-lang-en').onclick=()=>{LANG='en';" in html


def test_a_missing_key_is_asked_hidden_and_kept_in_this_process_only(monkeypatch, capsys):
    import getpass
    import os

    from gatherelay import cli

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_has_terminal", lambda: True)
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "  a-key  ")
    assert cli._ask_key("ANTHROPIC_API_KEY") is True
    assert os.environ["ANTHROPIC_API_KEY"] == "a-key"
    assert "a-key" not in capsys.readouterr().err


def test_an_empty_answer_plays_nothing(monkeypatch):
    import getpass

    from gatherelay import cli

    monkeypatch.setattr(cli, "_has_terminal", lambda: True)
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "")
    assert cli._ask_key("ANTHROPIC_API_KEY") is False


def test_without_a_terminal_it_refuses_and_never_waits(tmp_path):
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    out = subprocess.run([sys.executable, "-m", "gatherelay.cli", "play", "--llm", "claude-haiku-5-5", "--out", str(tmp_path)],
                         capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60)
    assert out.returncode == 2 and "ANTHROPIC_API_KEY" in out.stderr


def test_the_sdks_come_with_the_package():
    from importlib.metadata import requires

    needed = " ".join(requires("gatherelay"))
    assert "openai" in needed and "anthropic" in needed
    assert "arena" not in needed


class Slow:
    """A model that takes its time, to see two seats overlap, with `Provider`'s own settling."""

    together, model = True, "slow"

    def __init__(self):
        import threading

        self.calls, self.transcript, self.running, self.most = 0, [], 0, 0
        self.lock = threading.Lock()

    settle = arena.Provider.settle

    def ask(self, system, user, who="", step=None):
        import time

        with self.lock:
            self.calls += 1
            call = self.calls
            self.running += 1
            self.most = max(self.most, self.running)
        time.sleep(0.05 if who.endswith("0") else 0.01)  # the second seat answers first
        with self.lock:
            self.running -= 1
            self.transcript.append({"call": call, "who": who, "step": step, "user": user, "answer": ""})
        return "[]"


def test_the_two_seats_are_asked_together_and_filed_in_order():
    from gatherelay import Game, arena

    provider = Slow()
    settings = arena.Settings(seat_calls=3, team_plan_mode="per_seat", laws=True)
    arena.play_duo(Game("C1", 11), provider, lambda line: None, settings)
    assert provider.most == 2, "the seats were asked one after the other"
    asked = [r["who"] for r in provider.transcript if r.get("who")]
    assert asked[:2] == ["plan_0", "plan_1"]
    assert [r["call"] for r in provider.transcript if r.get("who")] == sorted(r["call"] for r in provider.transcript if r.get("who"))


def test_a_failing_seat_stops_the_game_with_its_error():
    from gatherelay import Game, arena

    class Broken(Slow):
        def ask(self, system, user, who="", step=None):
            if who == "plan_1":
                raise RuntimeError("the model refused")
            return super().ask(system, user, who, step)

    with pytest.raises(RuntimeError, match="the model refused"):
        arena.play_duo(Game("C1", 11), Broken(), lambda line: None, arena.Settings(team_plan_mode="per_seat", laws=True))


def test_a_language_model_plays_the_arenas_conditions():
    from argparse import Namespace

    from gatherelay import cli

    base = dict(track="duo", team_plan=None, lesson=None, seat_by=None, per_seat=False, laws=False, demos=False, effort=None, quiet=True, seat_calls=150)
    a = Namespace(cell="C1", **base)
    cli._as_the_arena(a)
    assert (a.seat_by, a.per_seat, a.laws, a.demos, a.effort) == ("tools", True, True, True, "low")
    five = Namespace(cell="C5", **base)
    cli._as_the_arena(five)
    assert five.demos is False and five.seat_by == "tools"
    mine = Namespace(cell="C1", **{**base, "team_plan": "plan.txt"})
    cli._as_the_arena(mine)
    assert mine.seat_by is None and mine.per_seat is False


class Console:
    """A terminal, as far as the map can tell."""

    def __init__(self, encoding="utf-8"):
        self.encoding, self.text = encoding, ""

    def write(self, text):
        self.text += text

    def flush(self):
        pass


def test_the_map_follows_the_game_and_redraws_in_place():
    from gatherelay import Game
    from gatherelay.terminal import LETTERS, LiveMap, grid

    console = Console()
    live = LiveMap("C1", 11, stream=console, pace=0)
    assert console.text.startswith("step 0/") and "\x1b[J" not in console.text
    game = Game("C1", 11)
    plans = [["right", "right"], ["up"]]
    game.run_plans(plans)
    live.series(plans)
    assert "\x1b[J" in console.text
    replay = game.replay()
    assert live.game.replay() == replay
    assert grid(replay[0], replay[-1], LETTERS).split("\n")[0] in console.text
    live.log("4 calls, 9 s")
    assert "4 calls, 9 s\n" in console.text


def test_the_map_is_fed_by_the_game_and_its_steps_match_the_world():
    from gatherelay import Game
    from gatherelay.terminal import LiveMap

    class Plays(Slow):
        def ask(self, system, user, who="", step=None):
            super().ask(system, user, who, step)
            return '["right"]'

    provider, game = Plays(), Game("C1", 11)
    live = LiveMap("C1", 11, stream=Console(), pace=0)
    provider.watch = live.series
    arena.play_duo(game, provider, live.log, arena.Settings(seat_calls=3, team_plan_mode="per_seat", laws=True))
    assert live.alive and live.game.replay() == game.replay()


def test_the_steps_show_one_by_one_and_never_hold_the_game():
    import time

    from gatherelay.terminal import LiveMap

    console = Console()
    live = LiveMap("C1", 11, stream=console, pace=0.05)
    t0 = time.time()
    plans = [["right"] * 8, ["up"]]
    live.series(plans)
    assert time.time() - t0 < 0.04, "the game waited for the map"
    played = len(live.game.replay()) - 2
    assert played >= 1
    live.close()
    assert time.time() - t0 >= 0.04 * played
    for step in range(played + 1):
        assert f"step {step}/" in console.text
    assert live.queue == collections.deque()


def test_a_finished_game_never_waits_for_the_map():
    import time

    from gatherelay.terminal import LiveMap

    live = LiveMap("C1", 11, stream=Console(), pace=1)
    live.queue.extend([(live.shown, "step")] * 200)
    live.LAST_STEPS = 0.2
    t0 = time.time()
    live.close()
    assert time.time() - t0 < 3 and not live.queue


def test_closing_with_skip_jumps_to_the_last_step():
    from gatherelay.terminal import LiveMap

    console = Console()
    live = LiveMap("C1", 11, stream=console, pace=5)
    live.series([["right"] * 4, ["up"]])
    final = live.game.replay()[-1]["step"]
    live.close(skip=True)
    assert live.shown["step"] == final and live.queue == collections.deque()
    assert f"step {final}/" in console.text and f"step {final}: " in console.text


def test_every_tick_of_a_series_stays_on_screen_with_its_moves():
    from gatherelay.terminal import LETTERS, LiveMap, tick_line

    console = Console()
    live = LiveMap("C1", 11, stream=console, pace=0)
    live.marks = LETTERS
    live.series([["right", "right", "right"], ["up"]])
    played = live.game.replay()[-1]["step"]
    assert "step 1: 0 right  1 up" in console.text
    for step in range(1, played + 1):
        assert f"step {step}: " in console.text
    if played > 1:
        assert "step 2: 0 right  1 -" in console.text
    before = {"relays": 0, "banked": {"near": 0, "far": 0}}
    after = {"step": 9, "relays": 1, "banked": {"near": 0, "far": 39}}
    assert tick_line(before, after, ["drop", "pick_up"]) == "step 9: 0 drop  1 pick_up  -> relay, far +39"


def test_the_board_stays_on_top_and_the_ticks_list_below_it(monkeypatch):
    import os
    import shutil

    from gatherelay.terminal import LETTERS, LiveMap

    monkeypatch.setattr(shutil, "get_terminal_size", lambda: os.terminal_size((80, 12)))
    console = Console()
    live = LiveMap("C1", 11, stream=console, pace=0)
    live.marks = LETTERS
    for tick in range(1, 31):
        live.draw(f"step {tick}: moves")
    last = console.text.rsplit("\x1b[J", 1)[1]
    assert last.startswith("step 0/"), "the board moved"
    assert last.index("step 0/") < last.index("step 30: moves")
    assert last.count("\n") < 12 and "step 2: moves" not in last, "the list pushed the board off the window"
    live.close()
    whole = console.text.rsplit("\x1b[J", 1)[1]
    assert whole.startswith("step 0/") and "step 1: moves" in whole and "step 30: moves" in whole


def test_a_carried_basket_shows_on_its_carriers_colour():
    from gatherelay.terminal import COLOURED, LETTERS, PICTOS, grid

    head = {"width": 3, "height": 1, "max_steps": 9, "camp": {"x": 2, "y": 0}}
    tree = {"x": 2, "y": 0, "has_fruit": False}
    frame = {"step": 1, "relays": 0, "banked": {"near": 0, "far": 0}, "ground_baskets": [{"x": 1, "y": 0}], "trees": {"near": tree, "far": tree},
             "agents": [{"id": 0, "x": 0, "y": 0, "basket": {"fruit": 9, "carried": 1}}]}
    picture = grid(head, frame, PICTOS)
    assert PICTOS["carrying"][0] in picture and PICTOS["basket"] in picture and PICTOS["agents"][0] not in picture
    frame["agents"].append({"id": 1, "x": 1, "y": 0, "basket": None})
    picture = grid(head, frame, PICTOS)
    assert PICTOS["agents"][1] in picture and PICTOS["carrying"][1] not in picture
    assert PICTOS["carrying"][0] != PICTOS["carrying"][1] and COLOURED["carrying"][0] != COLOURED["carrying"][1]
    assert grid(head, frame, LETTERS).split("\n")[1].startswith("01"), "render_mode='ansi' keeps its letters"


def test_the_two_trees_read_apart_and_empty_ones_turn_to_leaves():
    from gatherelay.terminal import COLOURED, LETTERS, PICTOS, grid

    assert (PICTOS["near"], PICTOS["far"]) == ("\U0001F34F", "\U0001F34B"), "green near and yellow far"
    assert COLOURED["near"] != LETTERS["near"]
    head = {"width": 3, "height": 1, "max_steps": 9, "camp": {"x": 1, "y": 0}}
    frame = {"step": 0, "relays": 0, "banked": {"near": 0, "far": 0}, "ground_baskets": [], "agents": [],
             "trees": {"near": {"x": 0, "y": 0, "has_fruit": False}, "far": {"x": 2, "y": 0, "has_fruit": True}}}
    assert PICTOS["bare_near"] in grid(head, frame, PICTOS) and PICTOS["far"] in grid(head, frame, PICTOS)
    assert grid(head, frame, LETTERS).endswith(",CF"), "render_mode='ansi' keeps its letters"


def test_the_two_gatherers_read_apart():
    from gatherelay.terminal import COLOURED, PICTOS, LiveMap

    assert PICTOS["agents"][0] != PICTOS["agents"][1]
    ant = "\U0001F41C"
    assert all(mark.count(ant) == 1 for mark in PICTOS["agents"]), "one species, one shape"
    assert COLOURED["agents"][0][:5] != COLOURED["agents"][1][:5]
    letters = Console("cp1252")
    LiveMap("C3", 42, stream=letters, pace=0)
    assert "\x1b[94m1\x1b[0m" in letters.text
    letters.text.encode("cp1252")


def test_the_pictures_fall_back_to_letters():
    from gatherelay.terminal import LETTERS, PICTOS, LiveMap, supports_pictos

    assert not supports_pictos(Console("cp1252"), environ={"WT_SESSION": "1"}, name="nt")
    assert not supports_pictos(Console("utf-8"), environ={}, name="nt")
    assert supports_pictos(Console("utf-8"), environ={"WT_SESSION": "1"}, name="nt")
    assert supports_pictos(Console("utf-8"), environ={}, name="posix")
    assert LETTERS.keys() == PICTOS.keys()
    LiveMap("C3", 42, stream=Console("cp1252"), pace=0).draw()


def test_a_redirected_game_draws_no_map(tmp_path):
    out = run_cli("play", "--cell", "C1", "--dry", "--out", str(tmp_path))
    assert "step 0/" not in out.stderr and "\x1b[" not in out.stdout + out.stderr


def test_help_shows_what_a_first_game_needs():
    text = run_cli("play", "--help").stdout
    for shown in ("--cell", "--seed", "--llm", "--marl", "--track", "--parity", "--out"):
        assert shown in text
    for hidden in ("--jokers", "--memory", "--seat-calls", "--provider", "--dry"):
        assert hidden not in text
    assert "report" not in run_cli("--help").stdout
    assert "--jokers" in open(__import__("gatherelay.cli").cli.__file__, encoding="utf-8").read()


def test_masked_action_preserves_partner_reward_and_state():
    import numpy as np
    env = gatherelay.make("Gatherelay-C1-v1")
    env.reset(seed=11)
    total = 0
    for tick, (a, b) in enumerate([(4, 3), (3, 3), (4, 4), (2, 2), (2, 2), (5, 5)], 1):
        total += env.step({"gatherer_0": a, "gatherer_1": b})[1]["gatherer_0"]
        np.testing.assert_array_equal(env.state(), env._env.state())
        assert env.scorecard()["steps"] == tick
        assert env._replayed_game().replay()[-1]["step"] == tick
    assert total == 1 == env.scorecard()["score"]["near"]


def test_history_distinguishes_terminal_reasons(tmp_path):
    from gatherelay import cli, history
    for end in ("refused", "stopped", "done", "in play", "interrupted"):
        (tmp_path / (end + ".json")).write_text(json.dumps(gatherelay.Game("C1", 11).replay()))
        (tmp_path / (end + ".scorecard.json")).write_text(json.dumps(
            {"answer": {"track": "duo", "end": end, "model": "fake"}}))
    headers = {g["name"]: g["data"][0] for g in history.replays([tmp_path], cli._label)}
    assert set(headers) == {"refused.json", "stopped.json", "done.json"}
    assert headers["refused.json"]["plan_refused"]
    assert headers["stopped.json"]["budget_stopped"]


def test_c5_parity_and_corrupt_card(tmp_path, capsys):
    from gatherelay import cli
    assert cli.main(["play", "--cell", "C5", "--dry", "--parity", "--quiet",
                     "--effort", "high", "--out", str(tmp_path)]) == 0
    card = json.loads(next(tmp_path.glob("*.scorecard.json")).read_text())["answer"]
    assert card["settings"]["demos"] is False
    assert card["settings"]["effort_requested"] == "high"
    assert card["settings"]["effort_sent"] is None
    (tmp_path / "bad.scorecard.json").write_text("{}")
    assert cli.main(["report", str(tmp_path)]) == 0
    output = capsys.readouterr()
    assert "bad.scorecard.json" in output.err and "| done |" in output.out
    assert cli.main(["play", "--seed", str(2**64)]) == 1


def test_local_model_path_is_private_and_remote_key_required(monkeypatch, tmp_path, capsys):
    from gatherelay import cli
    assert cli._label("x.json", {"cell": "C1"}, {"model": "D:/models/my-model"}).startswith("my-model ·")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_has_terminal", lambda: False)
    args = ["play", "--llm", "fake", "--out", str(tmp_path), "--base-url"]
    assert cli.main(args + ["https://example.invalid/v1"]) == 2
    assert cli.main(args + ["https://user:secret@example.invalid/v1"]) == 1
    assert "secret" not in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_terminal_episode_freezes_rewards_state_and_score():
    import numpy as np
    env = gatherelay.make("Gatherelay-C1-v1")
    env.reset(seed=11)
    actions = {a: 0 for a in env.possible_agents}
    for _ in range(300):
        env.step(actions)
    assert not env.agents
    before, state = env.scorecard(), env.state().copy()
    assert before["steps"] == 300
    for target in (env, env._env):
        for move in (3, 3, 4, 2, 2, 5):
            assert target.step({a: move for a in actions}) == ({}, {}, {}, {}, {})
    assert env.scorecard() == before
    np.testing.assert_array_equal(env.state(), state)
    env.reset(seed=11)
    assert env.step(actions)[1]
