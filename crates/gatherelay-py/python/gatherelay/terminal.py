"""The world drawn in a terminal, while a language model plays. It only places what a replay holds."""

import collections
import os
import shutil
import sys
import threading
import time

from .game import Game

LETTERS = {"empty": ".", "camp": "C", "near": "n", "far": "F", "bare_near": ",", "bare_far": ",", "basket": "b", "agents": ("0", "1"), "carrying": ("0", "1")}
PICTOS = {"empty": "⬛", "camp": "⛺", "near": "🍏", "far": "🍋", "bare_near": "🍂", "bare_far": "🍂", "basket": "🧺", "agents": ("\x1b[48;5;196m🐜\x1b[0m", "\x1b[48;5;33m🐜\x1b[0m"),
          "carrying": ("\x1b[48;5;196m🧺\x1b[0m", "\x1b[48;5;33m🧺\x1b[0m")}
# The two gatherers are one species and one shape, and read apart at a glance: red and blue, in pictures as in letters.
COLOURED = {**LETTERS, "near": "\x1b[92mn\x1b[0m", "far": "\x1b[93mF\x1b[0m",
            "bare_near": "\x1b[92m,\x1b[0m", "bare_far": "\x1b[93m,\x1b[0m", "agents": ("\x1b[91m0\x1b[0m", "\x1b[94m1\x1b[0m"),
            "carrying": ("\x1b[91mb\x1b[0m", "\x1b[94mb\x1b[0m")}


def grid(head, frame, marks=LETTERS):
    """A replay's header and one of its frames, as lines of text under a title."""
    rows = [[marks["empty"]] * head["width"] for _ in range(head["height"])]

    def put(thing, mark):
        rows[thing["y"]][thing["x"]] = mark

    put(head["camp"], marks["camp"])
    trees = frame["trees"]
    # Green near and yellow far, as in the replay player's legend.
    put(trees["near"], marks["near"] if trees["near"]["has_fruit"] else marks["bare_near"])
    put(trees["far"], marks["far"] if trees["far"]["has_fruit"] else marks["bare_far"])
    for basket in frame["ground_baskets"]:
        put(basket, marks["basket"])
    for agent in frame["agents"]:
        # A gatherer with a basket shows the basket, on its own colour: the relay reads at a glance.
        put(agent, marks["carrying" if agent.get("basket") else "agents"][agent["id"]])
    banked = frame["banked"]
    title = f"step {frame['step']}/{head['max_steps']}  near {banked['near']}  far {banked['far']}  relays {frame['relays']}"
    return "\n".join([title, *("".join(row) for row in rows)])


def tick_line(before, frame, moves, marks=LETTERS):
    """One tick as a line: what each gatherer was told, then what it brought."""
    seats = "  ".join(f"{mark} {move}" for mark, move in zip(marks["agents"], moves))
    gains = []
    if frame["relays"] > before["relays"]:
        gains.append("relay")
    for fruit in ("near", "far"):
        gain = frame["banked"][fruit] - before["banked"][fruit]
        if gain:
            gains.append(f"{fruit} +{gain}")
    return f"step {frame['step']}: {seats}" + (f"  -> {', '.join(gains)}" if gains else "")


def is_console(stream):
    """A person is at this stream. On Windows the null device also says `isatty`."""
    if not stream.isatty():
        return False
    if os.name != "nt":
        return True
    import ctypes
    import msvcrt

    mode = ctypes.c_ulong()
    return bool(ctypes.windll.kernel32.GetConsoleMode(msvcrt.get_osfhandle(stream.fileno()), ctypes.byref(mode)))


def supports_pictos(stream, environ=os.environ, name=os.name):
    """Whether pictograms can be written here. On Windows, only the terminals known to draw them."""
    try:
        "".join(PICTOS[k] for k in ("camp", "near", "bare_far", "basket")).encode(stream.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return False
    return name != "nt" or "WT_SESSION" in environ or "TERM_PROGRAM" in environ


class LiveMap:
    """A second copy of the game, fed the plans the world played. Its steps wait in a queue and show
    one by one at a steady pace, so the map keeps moving while the model thinks, and slows nothing."""

    STEP = 0.35  # seconds per step
    HURRY = 0.1  # when the queue has fallen far behind the game
    FAR_BEHIND = 10
    LAST_STEPS = 2.0  # seconds at most for what is left once the game is over

    def __init__(self, cell, seed, stream=None, pace=None):
        self.game, self.stream = Game(cell, seed), stream or sys.stderr
        self.pace = self.STEP if pace is None else pace
        self.marks = PICTOS if supports_pictos(self.stream) else COLOURED
        self.status, self.lines, self.alive = "", 0, True
        self.ticks, self.whole_list = [], False
        self.head = self.game.replay()[0]
        self.shown = self.game.replay()[-1]
        self.queue = collections.deque()
        self.lock = threading.Lock()
        self.dirty = False
        self.close_deadline = None
        if os.name == "nt":
            os.system("")  # asks the Windows console to read the escape codes that redraw in place
        self.draw()
        self.thread = None
        if self.pace:
            self.thread = threading.Thread(target=self._show, daemon=True)
            self.thread.start()

    def draw(self, line=None):
        """Redraws in place: the board never moves, and the ticks that fit the window list below it."""
        if not self.alive:
            return
        if line:
            self.ticks.append(line)
        size = shutil.get_terminal_size()
        text = grid(self.head, self.shown, self.marks)
        if self.status:
            text += "\n" + self.status[: size.columns - 1]
        room = max(1, size.lines - text.count("\n") - 2)
        shown = self.ticks if self.whole_list else self.ticks[-room:]
        if shown:
            text += "\n" + "\n".join(shown)
        up = f"\x1b[{self.lines}F\x1b[J" if self.lines else ""
        try:
            self.stream.write(up + text + "\n")
            self.stream.flush()
        except (ValueError, OSError):
            self.alive = False
        self.lines = text.count("\n") + 1

    def _show(self):
        while self.alive:
            with self.lock:
                frame, line = self.queue.popleft() if self.queue else (None, None)
                behind = len(self.queue)
                deadline = self.close_deadline
                dirty, self.dirty = self.dirty, False
                if frame is None and deadline is not None:
                    return
                if frame is not None:
                    self.shown = frame
            if frame is not None or dirty:
                self.draw(line)
            if frame is not None:
                wait = self.pace if behind < self.FAR_BEHIND else min(self.pace, self.HURRY)
                if deadline is not None:
                    # Share one closing budget across all frames, including drawing
                    # time and scheduler delays. Keep the final state and tick log.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        with self.lock:
                            if self.queue:
                                self.shown = self.queue[-1][0]
                                self.ticks.extend(line for _, line in self.queue)
                                self.queue.clear()
                        return
                    wait = min(wait, remaining / (behind + 1))
                time.sleep(wait)
            else:
                time.sleep(0.05)

    def log(self, line):
        self.status = line
        if self.thread:
            with self.lock:
                self.dirty = True
        else:
            self.draw()

    def series(self, plans):
        """Plays one series again and queues its steps. A map that fails never stops the game."""
        if not self.alive:
            return
        try:
            seen = len(self.game.replay())
            self.game.run_plans(plans)
            replay = self.game.replay()
            frames = replay[seen:]
            steps = []
            for k, frame in enumerate(frames):
                moves = [plan[k] if k < len(plan) else "-" for plan in plans]
                steps.append((frame, tick_line(replay[seen + k - 1], frame, moves, self.marks)))
        except ValueError:
            self.alive = False
            return
        if self.thread:
            with self.lock:
                self.queue.extend(steps)
        else:
            for frame, line in steps:
                self.shown = frame
                self.draw(line)

    def close(self, skip=False):
        """Lets the last steps show, or jumps to the end with ``skip`` or Ctrl+C; then the whole list."""
        if self.thread:
            with self.lock:
                self.close_deadline = time.monotonic() + self.LAST_STEPS
            try:
                while not skip and self.thread.is_alive():
                    self.thread.join(0.1)
            except KeyboardInterrupt:
                skip = True
            if skip:
                self.alive = False
                self.thread.join(1)
                self.alive = True
                with self.lock:
                    if self.queue:
                        self.shown = self.queue[-1][0]
                        self.ticks.extend(line for _, line in self.queue)
                    self.queue.clear()
        self.whole_list = True
        self.draw()
