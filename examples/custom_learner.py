"""A minimal every-visit Monte-Carlo learner for the Gatherelay wire protocol.

From the repository root, after installing the Python package:
    gatherelay exam --agent "python examples/custom_learner.py" --cells C1 --seeds 11

This teaching example uses encoded features as keys. The D1 reference uses
structured observations. Each gatherer runs in a separate process.
"""

from gatherelay.seat import serve


class RelayLearner:
    name = "example-monte-carlo"

    def __init__(self):
        self.values = {}
        self.trajectory = []
        self.pending = None

    def reset(self, episode):
        # The harness also sends reset after a time limit, when done is false.
        self._finish_episode()
        self.pending = None

    def act(self, features, legal, exam, obs=None):
        state = tuple(features)
        self.pending = None if exam else state
        # The wire supplies legal indices, unlike the PettingZoo binary mask.
        # Ties go to the first legal action. No exploration or writes during exams.
        return max(legal, key=lambda action: self.values.get((state, action), 0.0))

    def observe(self, action, reward, next_features, done):
        if self.pending is None:
            return
        # The tutor may have overridden our proposal. Credit the executed action.
        self.trajectory.append(((self.pending, action), reward))
        self.pending = None
        if done:
            self._finish_episode()

    def _finish_episode(self):
        total = 0.0
        for key, reward_at_step in reversed(self.trajectory):
            total = reward_at_step + 0.95 * total
            old = self.values.get(key, 0.0)
            self.values[key] = old + 0.1 * (total - old)
        self.trajectory.clear()


if __name__ == "__main__":
    serve(RelayLearner())
