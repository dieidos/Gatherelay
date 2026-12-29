"""A first agent: no key, no model. Run it with `python examples/first_agent.py`."""

import gatherelay

env = gatherelay.make("Gatherelay-C1-v1")
observations, infos = env.reset(seed=11)
while env.agents:
    # Replace this line with your own policy.
    actions = {agent: env.action_space(agent).sample(infos[agent]["action_mask"]) for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()

score = env.scorecard()["score"]
print(f"far fruit {score['far']} of {score['oracle_far']}, relays {score['relays']}: a random policy relays almost by accident.")
