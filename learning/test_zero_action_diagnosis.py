import numpy as np
from gymnasium.wrappers import TimeLimit
from learning.gymnasium_env import FlightmareEnv


def run_case(name, seed, randomize):
    env = TimeLimit(
        FlightmareEnv(
            randomize_initial_state=randomize
        ),
        max_episode_steps=250,
    )

    obs, _ = env.reset(seed=seed)

    print(f"\n========== {name} ==========")
    print("Initial position:", np.round(obs[:3], 4))
    print("Initial attitude:", np.round(obs[3:6], 4))
    print("Initial velocity:", np.round(obs[6:9], 4))
    print("Initial angular velocity:", np.round(obs[9:12], 4))

    action = np.zeros(4, dtype=np.float32)

    for step in range(1, 251):
        obs, reward, terminated, truncated, _ = env.step(action)

        if step % 25 == 0 or terminated or truncated:
            print(
                f"Step {step:3d} | "
                f"Pos={np.round(obs[:3], 3)} | "
                f"Att={np.round(obs[3:6], 3)} | "
                f"Vel={np.round(obs[6:9], 3)} | "
                f"Omega={np.round(obs[9:12], 3)} | "
                f"Reward={reward:.4f}"
            )

        if terminated or truncated:
            print(
                "Episode ended:",
                "terminated =", terminated,
                "truncated =", truncated,
            )
            break

    env.close()


run_case("A: Fixed Initial State", 42, False)
run_case("B: Random Initial State", 1000, True)

print("\nPASS: Zero-action diagnosis completed.")
