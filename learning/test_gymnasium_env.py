import gymnasium as gym
from stable_baselines3.common.env_checker import check_env

from gymnasium.wrappers import TimeLimit
from gymnasium_env import FlightmareEnv


def main():
    base_env = FlightmareEnv()

    # 5 seconds / 0.02 seconds = 250 steps
    env = TimeLimit(base_env, max_episode_steps=250)

    print("========== Gymnasium Environment ==========")
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    print("Max episode steps:", env._max_episode_steps)

    print("\n========== SB3 Environment Check ==========")
    check_env(env, warn=True)
    print("PASS: Gymnasium environment check")

    print("\n========== Episode Test ==========")
    obs, info = env.reset(seed=42)

    print("Initial observation:", obs)
    print("Observation shape:", obs.shape)

    terminated = False
    truncated = False
    steps = 0
    total_reward = 0.0

    while not (terminated or truncated):
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        steps += 1
        total_reward += reward

        if steps % 50 == 0 or terminated or truncated:
            print(
                f"Step={steps:3d}, "
                f"Reward={reward:.4f}, "
                f"Terminated={terminated}, "
                f"Truncated={truncated}"
            )

    print("\n========== Episode Result ==========")
    print("Steps:", steps)
    print("Simulation time:", steps * 0.02, "s")
    print("Total reward:", total_reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)

    env.close()


if __name__ == "__main__":
    main()
