"""``gatherelay.seat`` — a Python learner, seated on the bench's agent protocol.

    python -m gatherelay.seat                      # the trivial learner: random among the legal
    python -m gatherelay.seat my_module:MyLearner  # yours, built with no argument

The bench drives the seat; this module only carries lines. It reads one request on stdin,
asks your learner, writes one reply on stdout — line-delimited JSON, the wire
`bin/wire_agent.rs` documents. **Everything for a human goes to stderr**: a line on stdout
that is not a reply is refused by the driver, never skipped.

A learner is any object with ``act(features, legal, exam, obs=None) -> int``. It may also
have ``reset(episode)``, ``observe(action, reward, next_features, done)``, ``close()`` and a
``name``. ``legal`` is the mask, sent with every request: an action outside it is refused
by the bench, not repaired. ``exam`` is True during the exam — stop exploring there.

The bench spawns one process per gatherer: two seats are two independent learners, as for
every arm of the bench. Nothing here scores or judges.
"""

import importlib
import json
import random
import sys


class RandomMasked:
    """Learns nothing, wins by luck: a uniform choice among the legal actions."""

    name = "random-masked"

    def __init__(self, seed=None):
        self._rng = random.Random(seed)

    def act(self, features, legal, exam, obs=None):
        return self._rng.choice(legal)


def serve(learner, stdin=None, stdout=None):
    """Answer the bench's requests with ``learner`` until it says bye or closes the pipe."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    name = getattr(learner, "name", type(learner).__name__)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        t = req["t"]
        if t == "hello":
            # v1 is enough: `features` and `legal` cross on every wire; `obs` only on v2,
            # and only if the learner asks for it by declaring `wants_obs`.
            proto = req["protocol"] if getattr(learner, "wants_obs", False) else 1
            reply = {"t": "hello", "protocol": proto, "name": name}
        elif t == "act":
            reply = {"t": "act", "action": int(learner.act(req["features"], req["legal"], req["exam"], req.get("obs")))}
        else:
            if t == "reset" and hasattr(learner, "reset"):
                learner.reset(req["episode"])
            elif t == "observe" and hasattr(learner, "observe"):
                learner.observe(req["action"], req["reward"], req["next_features"], req["done"])
            reply = {"t": "ack"}
        stdout.write(json.dumps(reply) + "\n")
        stdout.flush()
        if t == "bye":
            if hasattr(learner, "close"):
                learner.close()
            return


def _load(spec):
    module, _, attr = spec.partition(":")
    if not attr:
        raise SystemExit(f"gatherelay.seat: expected module:Class, got {spec!r}")
    return getattr(importlib.import_module(module), attr)()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    learner = _load(argv[0]) if argv else RandomMasked()
    print(f"[gatherelay.seat] {getattr(learner, 'name', type(learner).__name__)} seated", file=sys.stderr, flush=True)
    serve(learner)
    return 0


if __name__ == "__main__":
    sys.exit(main())
