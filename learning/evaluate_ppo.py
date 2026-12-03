import numpy as np
from pathlib import Path
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO

from learning.gymnasium_env import FlightmareEnv


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "learning/runs/ppo_hover_v2_20261203_214753"
    / "best_model/best_model.zip"
)

N_EPISODES = 10
MAX_STEPS = 250


def main():
    model = PPO.load(str(MODEL_PATH), device="cpu")

    env = TimeLimit(
        FlightmareEnv(randomize_initial_state=True),
        max_episode_steps=MAX_STEPS,
    )

    results = []

    print("========== PPO Policy Evaluation ==========")

    try:
        for episode in range(N_EPISODES):
            obs, _ = env.reset(seed=1000 + episode)

            initial_pos = obs[:3].copy()
            initial_altitude = obs[2]

            total_reward = 0.0
            max_horizontal_error = 0.0
            max_altitude_error = 0.0
            max_attitude = 0.0
            max_velocity = 0.0

            terminated = False
            truncated = False
            steps = 0

            while not (terminated or truncated):
                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                obs, reward, terminated, truncated, _ = (
                    env.step(action)
                )

                steps += 1
                total_reward += reward

                position = obs[:3]
                attitude = obs[3:6]
                velocity = obs[6:9]

                horizontal_error = np.linalg.norm(
                    position[:2] - initial_pos[:2]
                )

                altitude_error = abs(
                    position[2] - initial_altitude
                )

                attitude_deg = np.rad2deg(
                    np.linalg.norm(attitude)
                )

                speed = np.linalg.norm(velocity)

                max_horizontal_error = max(
                    max_horizontal_error,
                    horizontal_error,
                )

                max_altitude_error = max(
                    max_altitude_error,
                    altitude_error,
                )

                max_attitude = max(
                    max_attitude,
                    attitude_deg,
                )

                max_velocity = max(
                    max_velocity,
                    speed,
                )

            result = {
                "steps": steps,
                "reward": total_reward,
                "horizontal_error": max_horizontal_error,
                "altitude_error": max_altitude_error,
                "attitude_deg": max_attitude,
                "velocity": max_velocity,
                "terminated": terminated,
                "truncated": truncated,
            }

            results.append(result)

            print(
                f"\nEpisode {episode + 1:02d}"
                f"\n  Steps: {steps}"
                f"\n  Reward: {total_reward:.4f}"
                f"\n  Max horizontal deviation: "
                f"{max_horizontal_error:.4f} m"
                f"\n  Max altitude deviation: "
                f"{max_altitude_error:.4f} m"
                f"\n  Max attitude magnitude: "
                f"{max_attitude:.2f} deg"
                f"\n  Max velocity: "
                f"{max_velocity:.4f} m/s"
                f"\n  Terminated: {terminated}"
                f"\n  Truncated: {truncated}"
            )

        print("\n========== Overall Statistics ==========")

        for key, label in [
            ("reward", "Average reward"),
            ("steps", "Average episode length"),
            ("horizontal_error", "Average max horizontal deviation"),
            ("altitude_error", "Average max altitude deviation"),
            ("attitude_deg", "Average max attitude magnitude"),
            ("velocity", "Average max velocity"),
        ]:
            values = [r[key] for r in results]
            print(
                f"{label}: {np.mean(values):.4f}"
                f" +/- {np.std(values):.4f}"
            )

        print(
            "Episodes reaching time limit:",
            sum(r["truncated"] for r in results),
            "/", N_EPISODES,
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()
