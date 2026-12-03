import numpy as np
from gymnasium.wrappers import TimeLimit
from learning.gymnasium_env import FlightmareEnv

env = TimeLimit(
    FlightmareEnv(randomize_initial_state=True),
    max_episode_steps=250,
)

coeff = {
    "Position": -0.002,
    "Attitude": -0.002,
    "Linear velocity": -0.0002,
    "Angular velocity": -0.0002,
    "Action": -0.0002,
}

episodes = 10
all_components = {key: [] for key in coeff}
episode_results = []

for ep in range(episodes):
    obs, _ = env.reset(seed=1000 + ep)

    totals = {key: 0.0 for key in coeff}
    steps = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = np.zeros(4, dtype=np.float32)

        obs, reward, terminated, truncated, _ = env.step(action)

        errors = {
            "Position": obs[0:3] - np.array([0, 0, 5]),
            "Attitude": obs[3:6],
            "Linear velocity": obs[6:9],
            "Angular velocity": obs[9:12],
        }

        for key, error in errors.items():
            value = coeff[key] * np.sum(error ** 2)
            totals[key] += value

        totals["Action"] += (
            coeff["Action"] * np.linalg.norm(action)
        )

        steps += 1

    for key in coeff:
        all_components[key].append(totals[key])

    episode_results.append({
        "steps": steps,
        "terminated": terminated,
        "truncated": truncated,
        "total": sum(totals.values()) + 0.1 * steps,
    })

    print(
        f"Episode {ep + 1:02d}: "
        f"steps={steps:3d}, "
        f"terminated={terminated}, "
        f"truncated={truncated}, "
        f"return={episode_results[-1]['total']:.5f}"
    )

print("\n========== Average Episode Reward Components ==========")

for key, values in all_components.items():
    print(f"{key:20s}: {np.mean(values): .8f}")

print(f"{'Survival':20s}: {np.mean([0.1 * x['steps'] for x in episode_results]): .8f}")

print("\n========== Average Episode Statistics ==========")
print("Average steps:", np.mean([x["steps"] for x in episode_results]))
print("Average return:", np.mean([x["total"] for x in episode_results]))
print("Termination rate:", np.mean([x["terminated"] for x in episode_results]))
print("Truncation rate:", np.mean([x["truncated"] for x in episode_results]))

env.close()
