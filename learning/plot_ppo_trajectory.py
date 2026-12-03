import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO

from learning.gymnasium_env import FlightmareEnv


ROOT = Path(__file__).resolve().parent.parent

RUN_DIR = (
    ROOT / "learning/runs/ppo_hover_v2_20261203_214753"
)

MODEL_PATH = RUN_DIR / "best_model/best_model.zip"
OUTPUT_DIR = RUN_DIR / "evaluation"

SEED = 1004
DT = 0.02
MAX_STEPS = 250


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = PPO.load(str(MODEL_PATH), device="cpu")

    env = TimeLimit(
        FlightmareEnv(randomize_initial_state=True),
        max_episode_steps=MAX_STEPS,
    )

    try:
        obs, _ = env.reset(seed=SEED)

        initial_pos = obs[:3].copy()

        states = [obs.copy()]
        actions = []
        rewards = []

        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, _ = (
                env.step(action)
            )

            states.append(obs.copy())
            actions.append(action.copy())
            rewards.append(reward)

        states = np.asarray(states)
        actions = np.asarray(actions)

        time = np.arange(len(states)) * DT
        action_time = time[:-1]

        # Position relative to initial position.
        position_error = states[:, :3] - initial_pos

        attitude_deg = np.rad2deg(states[:, 3:6])
        velocity = states[:, 6:9]

        print("========== Trajectory Summary ==========")
        print("Initial position:", initial_pos)
        print("Final position:", states[-1, :3])
        print("Final position error:", position_error[-1])
        print("Final attitude [deg]:", attitude_deg[-1])
        print("Final velocity:", velocity[-1])
        print("Total reward:", sum(rewards))
        print("Steps:", len(actions))
        print("Terminated:", terminated)
        print("Truncated:", truncated)

        # Save raw trajectory.
        data = np.column_stack([
            time,
            position_error,
            states[:, 3:6],
            attitude_deg,
            velocity,
            states[:, 9:12],
        ])

        header = (
            "time,"
            "dx,dy,dz,"
            "yaw,pitch,roll,"
            "yaw_deg,pitch_deg,roll_deg,"
            "vx,vy,vz,"
            "wx,wy,wz"
        )

        csv_path = OUTPUT_DIR / f"trajectory_seed_{SEED}.csv"

        np.savetxt(
            csv_path,
            data,
            delimiter=",",
            header=header,
            comments="",
        )

        # Plot trajectory.
        fig, axes = plt.subplots(
            4, 1,
            figsize=(12, 13),
            sharex=True,
        )

        labels = ["X", "Y", "Z"]
        for i in range(3):
            axes[0].plot(
                time,
                position_error[:, i],
                label=labels[i],
            )

        axes[0].set_ylabel("Position error (m)")
        axes[0].set_title("Position deviation from initial state")
        axes[0].legend()
        axes[0].grid(True)

        for i, label in enumerate(
            ["Yaw", "Pitch", "Roll"]
        ):
            axes[1].plot(
                time,
                attitude_deg[:, i],
                label=label,
            )

        axes[1].set_ylabel("Attitude (deg)")
        axes[1].legend()
        axes[1].grid(True)

        for i, label in enumerate(["Vx", "Vy", "Vz"]):
            axes[2].plot(
                time,
                velocity[:, i],
                label=label,
            )

        axes[2].set_ylabel("Velocity (m/s)")
        axes[2].legend()
        axes[2].grid(True)

        for i in range(actions.shape[1]):
            axes[3].plot(
                action_time,
                actions[:, i],
                label=f"Motor {i + 1}",
            )

        axes[3].set_ylabel("Normalized action")
        axes[3].set_xlabel("Time (s)")
        axes[3].legend(ncol=4)
        axes[3].grid(True)

        fig.suptitle(f"PPO Flight Trajectory (Seed {SEED})")
        fig.tight_layout()

        png_path = OUTPUT_DIR / f"trajectory_seed_{SEED}.png"
        fig.savefig(png_path, dpi=160)
        plt.close(fig)

        print("\nSaved:")
        print(csv_path)
        print(png_path)

    finally:
        env.close()


if __name__ == "__main__":
    main()
