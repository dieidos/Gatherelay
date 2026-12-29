"""The arena's two tracks, played LOCALLY — no server of ours, the player's own key.

- ``duo`` (MAPPO's shape): one call writes a TEAM PLAN from the rules alone, then it is
  frozen; each gatherer is its own context — the rules, the plan, ITS OWN local view and
  ITS OWN recent plans. Nothing of one seat reaches the other.
- ``coordinated`` (ARC-AGI-3's shape): one context holds both gatherers and sees the union
  of their two LOCAL views — never the global state.

This is a HARNESS, not a rule: the world, a plan's stop, every refusal and the score are
``gatherelay::play``'s. And the duo harness itself — the prompts, when a seat is asked,
the notes, the call budget — is ``gatherelay::play::duo``, in Rust: the very one the arena
page runs through wasm. Python only carries a prompt to the player's model and its text
back. An answer that is not a plan is asked for once more; then the seat REFUSES — it never
plays an action it did not choose.
"""

import json
import os
import re
import sys
import threading
import time
from importlib import resources

from .gatherelay_py import _Seat, check_settings as _check_settings, own_plan_prompt as _own_plan_prompt, play_duo as _play_duo, team_plan_prompt as _team_plan_prompt

_RULES_TEXT = resources.files("gatherelay").joinpath("assets/arena_rules.json").read_text(encoding="utf-8")
RULES = json.loads(_RULES_TEXT)

#: a duo seat's default call budget — `play::duo::SEAT_CALLS`
SEAT_CALLS = 150


def _sdk(name):
    try:
        return __import__(name)
    except ImportError:
        raise SystemExit(f"playing a model needs its SDK: pip install {name}") from None


def _ask_together(provider, calls):
    """Every seat of one decision at once, as the page does (``Promise.all``). Each call is
    ``(system, user, who, step)``; the answers come back in the order of the calls, and the
    transcript keeps that order whatever answered first."""
    if len(calls) < 2 or not getattr(provider, "together", False):
        return [provider.ask(s, u, who=w, step=st) for s, u, w, st in calls]
    answers, errors = [None] * len(calls), [None] * len(calls)

    def one(i, call):
        try:
            answers[i] = provider.ask(call[0], call[1], who=call[2], step=call[3])
        except Exception as e:
            errors[i] = e

    threads = [threading.Thread(target=one, args=(i, c), daemon=True) for i, c in enumerate(calls)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(0.1)  # a short wait: Ctrl+C stays heard
    for e in errors:
        if e is not None:
            raise e
    provider.settle(len(calls))
    return answers


class Provider:
    """The player's own model. ``openai`` covers OpenAI, OpenRouter and any compatible
    ``base_url``; ``anthropic`` uses the official SDK. The key is read from the
    environment (``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY``) and never printed."""

    together = True  # its calls may overlap: the seats of one decision are asked at once

    def __init__(self, kind: str, model: str, base_url=None, effort=None):
        self.effort_sent = None
        self.kind, self.model, self.calls, self.effort = kind, model, 0, effort
        # The recording: every call as it went — who asked, what it saw, what it
        # answered, what it cost. Written next to the replay by `gatherelay play`.
        self.transcript = []
        self._lock = threading.Lock()
        if kind == "openai":
            openai = _sdk("openai")

            self.client = openai.OpenAI(base_url=base_url or None, timeout=60.0, max_retries=1)
        elif kind == "anthropic":
            anthropic = _sdk("anthropic")

            self.client = anthropic.Anthropic(timeout=60.0, max_retries=1)
        else:
            raise SystemExit(f"provider must be openai or anthropic, not {kind!r}")

    def settle(self, n):
        """The last ``n`` calls overlapped: the transcript files them by seat, not by who answered first."""
        rows = sorted(self.transcript[-n:], key=lambda r: r["who"])
        first = min(r["call"] for r in rows)
        for i, r in enumerate(rows):
            r["call"] = first + i
        self.transcript[-n:] = rows

    def ask(self, system: str, user: str, who: str = "", step=None) -> str:
        with self._lock:
            self.calls += 1
            call = self.calls
        t0 = time.time()
        if self.kind == "openai":
            # Reasoning models on OpenAI reject max_tokens. Other compatible
            # servers may still require it, so preserve their existing contract.
            official = str(self.client.base_url).rstrip("/") == "https://api.openai.com/v1"
            if official and self.model.endswith("-astra"):
                self.effort_sent = self.effort or "low"
                r = self.client.responses.create(
                    model=self.model, instructions=system, input=user, store=False,
                    max_output_tokens=2048, reasoning={"effort": self.effort or "low"},
                )
                text = r.output_text or ""
                usage = {"input": getattr(r.usage, "input_tokens", None),
                         "output": getattr(r.usage, "output_tokens", None)}
            else:
                limit = "max_completion_tokens" if official else "max_tokens"
                r = self.client.chat.completions.create(
                    model=self.model, **{limit: 2048},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                text = r.choices[0].message.content or ""
                u = getattr(r, "usage", None)
                usage = {"input": getattr(u, "prompt_tokens", None), "output": getattr(u, "completion_tokens", None)}
        else:
            # the stable prefix (rules, settings, team plan) is cached — the same for both seats
            self.effort_sent = self.effort
            r = self.client.messages.create(
                model=self.model, max_tokens=16000,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                **({"output_config": {"effort": self.effort}} if self.effort else {}),
            )
            text = "".join(b.text for b in r.content if b.type == "text")
            usage = {"input": r.usage.input_tokens, "output": r.usage.output_tokens,
                     "cache_read": r.usage.cache_read_input_tokens or 0,
                     "cache_write": r.usage.cache_creation_input_tokens or 0}
        with self._lock:
            self.transcript.append({"call": call, "who": who, "step": step, "seconds": round(time.time() - t0, 2),
                                    "usage": usage, "user": user, "answer": text})
        return text


class DryProvider:
    """No model: the first legal action — the bench's ``llm-dry``, for testing the wire."""

    model, calls = "llm-dry", 0

    def __init__(self):
        self.transcript = []


class Settings:
    """The player's choices for one game — HARNESS, never a rule of the world, and
    written into the scorecard so a board can file games by setting and never mix them.

    - ``team_plan``: a team plan written by the human; ``None`` lets the model write it;
    - ``plan_max``: the longest plan a seat may answer, 1..20 (patient or bold);
    - ``memory``: how many of its own past plans each seat is shown again, 0..12;
    - ``lesson``: a lesson written by the human, given to every context of the model;
    - ``jokers``: how many gestures of the public tutor the model may ask for, 0..100 — each
      one given is counted in ``jokers_given`` as ``[tick, seat]`` and written in the scorecard;
    - ``seat_by``: how a duo seat decides — ``series`` (asked every series) or ``smart`` (asked
      again only when its plan ran out, a note is due, or what it sees changed) or ``tools`` (it
      answers intentions the harness carries out tick by tick — `play::duo`'s tools seat);
    - ``seat_calls``: a duo seat's call budget, 1..1000 — spent, the episode stops;
    - ``bare``: the conditions of the closed seat in the bench — no rules of the world,
      actions by number, the team's reward in every view;
    - ``demos``: the lesson is recorded demonstrations (``bench/fixtures/demos/<cell>.txt``);
    - ``stop_at_verdict``: the episode stops once the verdict is won;
    - ``laws``: softening step 2 of a bare seat — the world's laws without a hint, actions by name;
    - ``team_plan_mode``: ``shared`` (one plan read by both seats) or ``per_seat`` (the strict parity,
      P-duo: each seat writes its own, alone, and the other never reads it — no channel, as for Risen Learning).

    The bounds are the harness's (``play::duo::Settings::check``), never restated here.
    """

    def __init__(self, team_plan=None, plan_max=20, memory=12, lesson=None, jokers=0, seat_by="smart", seat_calls=SEAT_CALLS,
                 bare=False, demos=False, stop_at_verdict=False, laws=False, team_plan_mode="shared"):
        if seat_by not in ("series", "smart", "tools"):
            raise SystemExit(f"seat_by must be series, smart or tools, not {seat_by!r}")
        if team_plan_mode not in ("shared", "per_seat"):
            raise SystemExit(f"team_plan_mode must be shared or per_seat, not {team_plan_mode!r}")
        if team_plan_mode == "per_seat" and team_plan is not None:
            raise SystemExit("a team plan written by you is read by both seats: it is not the parity (per_seat)")
        self.team_plan_mode = team_plan_mode
        self.team_plan, self.plan_max, self.memory, self.lesson = team_plan, int(plan_max), int(memory), lesson
        self.jokers, self.jokers_given = int(jokers), []
        self.seat_by, self.seat_calls = seat_by, int(seat_calls)
        self.bare, self.demos, self.stop_at_verdict, self.laws = bool(bare), bool(demos), bool(stop_at_verdict), bool(laws)
        try:
            _check_settings(self.harness_json())
        except ValueError as e:
            raise SystemExit(str(e)) from None

    def harness_json(self):
        """What the Rust harness reads of these settings."""
        return json.dumps({"plan_max": self.plan_max, "memory": self.memory, "lesson": self.lesson is not None,
                           "jokers": self.jokers, "seat_by": self.seat_by, "seat_calls": self.seat_calls,
                           "bare": self.bare, "demos": self.demos, "stop_at_verdict": self.stop_at_verdict, "laws": self.laws,
                           **({"team_plan": self.team_plan_mode} if self.team_plan_mode != "shared" else {})})

    def as_card(self, track="duo"):
        card = {"team_plan_by": "human" if self.team_plan is not None else "model",
                "plan_max": self.plan_max, "memory": self.memory, "lesson": self.lesson is not None, "jokers": self.jokers}
        if track == "duo":  # the Worker's rule: a duo seat's harness, attested on the duo only
            card.update(seat_by=self.seat_by, seat_calls=self.seat_calls)
            if self.bare or self.demos or self.stop_at_verdict or self.laws:
                card.update(bare=self.bare, demos=self.demos, stop_at_verdict=self.stop_at_verdict, laws=self.laws)
            if self.team_plan_mode != "shared":
                card.update(team_plan=self.team_plan_mode)
        return card

    def system(self, text):
        """The coordinated track's context: the rules, the cap, the lesson and the jokers said
        once, plainly."""
        out = text
        if self.plan_max < 20:
            out += "\n\n" + RULES["plan_cap"].format(n=self.plan_max)
        if self.lesson:
            out += "\n\n" + RULES["lesson"] + self.lesson
        if self.jokers:
            out += "\n\n" + RULES["joker"].format(n=self.jokers)
        return out

    def joker(self, game, seat):
        """🃏 ``play``'s joker for ``seat``, counted against the budget — or the refusal, as data."""
        if len(self.jokers_given) >= self.jokers:
            return None, {"refused": "jokers_spent", "used": len(self.jokers_given), "budget": self.jokers}
        try:
            action = game.joker(seat)
        except ValueError as e:
            return None, json.loads(str(e))
        self.jokers_given.append([game.observe(seat)["step"], seat])
        return action, None


def parse_plan(text: str, cap: int = 20):
    """The last JSON array in the answer — the plan; anything else is no plan. A plan longer
    than the game's cap keeps its first ``cap`` steps, as a plan of 21 always kept 20."""
    found = re.findall(r"\[[^\[\]]*\]", text or "")
    if not found:
        return None
    try:
        plan = json.loads(found[-1])
    except ValueError:
        return None
    if isinstance(plan, list) and plan and all(isinstance(a, str) for a in plan):
        return plan[:cap]
    if isinstance(plan, list) and plan and all(isinstance(a, dict) for a in plan):
        return plan[:cap]
    return None


def _record(provider, plans, out):
    """The world's answer to one series, as `play` gave it — next to the calls that chose it."""
    provider.transcript.append({"world": True, "plans": plans, "ticks": out["ticks"],
                                "events": out["events"], "refusal": out["refusal"]})
    watch = getattr(provider, "watch", None)
    if watch:
        watch(plans)


def _seat_plans(provider, settings):
    """01/11 — the strict parity, P-duo: each seat writes its own plan, alone (`play::duo::own_plan_prompt`);
    neither ever reads the other's. A dry seat writes none."""
    if isinstance(provider, DryProvider):
        return ["", ""]
    prompts = [json.loads(_own_plan_prompt(_RULES_TEXT, settings.harness_json(), settings.lesson or "", seat)) for seat in (0, 1)]
    return _ask_together(provider, [(p["system"], p["user"], f"plan_{seat}", None) for seat, p in enumerate(prompts)])


def demos_of(cell):
    """The tutor's recorded demonstrations for a cell (``bench/fixtures/demos/<cell>.txt``, shipped byte for byte); C1R and
    C2R read C1's and C2's, respectively. This lookup does not establish historical training conditions."""
    base = cell.upper().rstrip("R")
    try:
        return resources.files("gatherelay").joinpath(f"assets/demos/{base}.txt").read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError(f"no recorded demonstrations for {cell}: C1 to C4 have them") from None


def _team_plan(provider, settings):
    if settings.team_plan is not None:
        return settings.team_plan
    if isinstance(provider, DryProvider):
        return ""
    p = json.loads(_team_plan_prompt(_RULES_TEXT, settings.harness_json(), settings.lesson or ""))
    return provider.ask(p["system"], p["user"], who="team_plan")


def play_duo(game, provider, log=print, settings=None):
    """The duo — ``play::duo::play_local`` on this game: both seats plan on their own views,
    a seat with no plan is asked once more, a joker is the tutor's gesture, a refusal at
    tick 0 asks the refused seat once more, a spent call budget stops the episode. The
    harness's counters land in ``provider.harness``."""
    settings = settings or Settings()
    # 01/11 — the strict parity (P-duo): each seat's own plan, asked of it alone, and no plan read by both
    per_seat = settings.team_plan_mode == "per_seat"
    team_plan = _seat_plans(provider, settings) if per_seat else _team_plan(provider, settings)

    started = time.time()

    def ask(asks):
        answers = _ask_together(provider, [(system, user, f"gatherer_{seat}", json.loads(user)["step"]) for seat, system, user in asks])
        if getattr(provider, "together", False):
            log(f"{provider.calls} calls, {time.time() - started:.0f} s")
        return answers

    def record(plans, outcome):
        _record(provider, json.loads(plans), json.loads(outcome))

    out = json.loads(_play_duo(game._g, _RULES_TEXT, settings.harness_json(), settings.lesson or "",
                               "" if per_seat else team_plan, isinstance(provider, DryProvider), ask, record, log,
                               seat_plans=tuple(team_plan) if per_seat else None))
    provider.harness = out["stats"]
    settings.jokers_given.extend(out["jokers_given"])
    return out["end"], team_plan


def play_coordinated(game, provider, log=print, settings=None):
    settings = settings or Settings()
    while not game.done:
        both = game.observe_both()
        if isinstance(provider, DryProvider):
            plans = [[both[0]["legal"][0]], [both[1]["legal"][0]]]
        else:
            text = provider.ask(settings.system(RULES["coordinated"]), json.dumps({"gatherers": both}) +
                                '\nAnswer with a JSON array of {"gatherer_0": action, "gatherer_1": action}.',
                                who="controller", step=both[0]["step"])
            plan = parse_plan(text, settings.plan_max)
            if not plan or not all(isinstance(p, dict) for p in plan):
                log("no plan — the controller refuses")
                return "refused"
            plans = [[p.get("gatherer_0", "") for p in plan], [p.get("gatherer_1", "") for p in plan]]
            for s in (0, 1):
                if plans[s] == ["joker"]:
                    action, refusal = settings.joker(game, s)
                    if action is None:
                        log(f"joker refused: {json.dumps(refusal)}")
                        return "refused"
                    plans[s] = [action]
        out = game.run_plans(plans)
        if out["refusal"] and out["ticks"] == 0:
            log(f"refused by the world: {json.dumps(out['refusal'])}")
            return "refused"
        _record(provider, plans, out)
        log(f"+{out['ticks']} {' '.join(e['kind'] for e in out['events'])}")
    return "done"


def _ask_on_stderr(prompt):
    """The prompt goes to stderr: stdout carries the result line and nothing else. The end of
    the input is a `quit`, never an endless wait."""
    sys.stderr.write(prompt)
    sys.stderr.flush()
    line = sys.stdin.readline()
    return line if line else "quit"


def play_human(game, provider, human_seat=0, log=print, settings=None, ask=_ask_on_stderr):
    """a human holds one gatherer, the model the other — no channel. The
    human types one or more actions (a plan); the model's seat is ``play::duo::Seat``, on
    its own view; the series stops when either plan runs out, as `play` decides. The team
    plan, if any, is frozen before the game, exactly as in the duo."""
    settings = settings or Settings()
    team_plan = _team_plan(provider, settings)
    if team_plan:
        log(f"team plan (frozen): {team_plan}")
    model_seat = 1 - human_seat
    mind = _Seat(_RULES_TEXT, settings.harness_json(), settings.lesson or "", team_plan, model_seat,
                 isinstance(provider, DryProvider))

    def model_plan(view, note=None):
        d = json.loads(mind.decide(json.dumps(view), note))
        if "plan" in d:
            return d["plan"]
        if "spent" in d:
            return None
        text = provider.ask(d["ask"]["system"], d["ask"]["user"], who=f"gatherer_{model_seat}", step=view["step"])
        return json.loads(mind.answer(text))

    while not game.done:
        view = game.observe(human_seat)
        log(f"step {view['step']} - you are gatherer_{human_seat} - legal: {' '.join(view['legal'])}")
        log(json.dumps(view["obs"]))
        mine = ask("your plan (actions separated by spaces, or quit) > ").split()
        if mine == ["quit"]:
            return "stopped", team_plan
        if not mine:
            continue
        theirs_view = game.observe(model_seat)
        theirs = model_plan(theirs_view)
        if theirs is None:
            theirs = model_plan(theirs_view, "Your last answer contained no JSON array of action names.")
        if theirs is None:
            log(f"gatherer_{model_seat}: no plan — the model's seat refuses")
            return "refused", team_plan
        plans = [mine, theirs] if human_seat == 0 else [theirs, mine]
        out = game.run_plans(plans)
        if out["refusal"] and out["ticks"] == 0:
            log(f"refused by the world: {json.dumps(out['refusal'])} — play again")
            continue
        _record(provider, plans, out)
        log(f"+{out['ticks']} {' '.join(e['kind'] for e in out['events'])}")
    return "done", team_plan


def provider_from(args):
    if args.dry:
        return DryProvider()
    return Provider(args.provider, args.model, args.base_url or os.environ.get("LLM_SEAT_BASE_URL"), getattr(args, "effort", None))
