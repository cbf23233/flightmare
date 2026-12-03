import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO

from learning.gymnasium_env import FlightmareEnv


ROOT = Path(__file__).resolve().parent.parent

RUN_DIR = ROOT / "learning/runs/ppo_baseline_20261203_204128"
MODEL_PATH = RUN_DIR / "best_model/best_model.zip"
OUTPUT_DIR = RUN_DIR / "evaluation"

MAX_STEPS = 250
DT = 0.02
SEED = 1004

TARGET = np.array([0.0, 0.0, 5.0])

# State order:
# [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
CASES = {
    "A_hover": np.array([
        0, 0, 5,
        1, 0, 0, 0,
        0, 0, 0,
        0, 0, 0
    ], dtype=np.float32),

    "B_horizontal": np.array([
        0, 0, 5,
        1, 0, 0, 0,
        0.5, 0, 0,
        0, 0, 0
    ], dtype=np.float32),

    "C_vertical": np.array([
        0, 0, 5,
        1, 0, 0, 0,
        0, 0, -0.5,
        0, 0, 0
    ], dtype=np.float32),
}


def run_case(model, name, initial_state):
    env = TimeLimit(
        FlightmareEnv(
            initial_state=initial_state,
            randomize_initial_state=False,
        ),
        max_episode_steps=MAX_STEPS,
    )

    obs, _ = env.reset(seed=SEED)

    observations = [obs.copy()]
    actions = []
    rewards = []

    terminated = False
    truncated = False

    for step in range(MAX_STEPS):
        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        action = np.asarray(action, dtype=np.float32)

        obs, reward, terminated, truncated, _ = env.step(action)

        observations.append(obs.copy())
        actions.append(action.copy())
        rewards.append(float(reward))

        if terminated or truncated:
            break

    env.close()

    observations = np.asarray(observations)
    actions = np.asarray(actions)
    rewards = np.asarray(rewards)

    positions = observations[:, :3]
    attitudes = observations[:, 3:6]
    velocities = observations[:, 6:9]

    position_error = positions - TARGET

    horizontal_error = np.linalg.norm(
        position_error[:, :2], axis=1
    )

    velocity_norm = np.linalg.norm(velocities, axis=1)

    result = {
        "name": name,
        "steps": len(actions),
        "reward": rewards.sum(),
        "terminated": terminated,
        "truncated": truncated,
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "horizontal_error": horizontal_error,
        "position_error": position_error,
        "velocity_norm": velocity_norm,
    }

    return result


def save_csv(results):
    csv_path = OUTPUT_DIR / "ppo_disturbance_tests.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "case", "time",
            "x", "y", "z",
            "yaw", "pitch", "roll",
            "vx", "vy", "vz",
            "action_1", "action_2",
            "action_3", "action_4",
        ])

        for result in results:
            for i, obs in enumerate(result["observations"]):
                action = (
                    result["actions"][i]
                    if i < result["steps"]
                    else [np.nan] * 4
                )

                writer.writerow([
                    result["name"],
                    i * DT,
                    *obs,
                    *action,
                ])

    return csv_path


def plot_results(results):
    fig, axes = plt.subplots(
        3, 3,
        figsize=(16, 11),
        sharex="col",
    )

    for col, result in enumerate(results):
        times = np.arange(result["steps"] + 1) * DT
        action_times = np.arange(result["steps"]) * DT

        obs = result["observations"]
        actions = result["actions"]

        # Position deviation
        for i, label in enumerate(["X", "Y", "Z"]):
            axes[0, col].plot(
                times,
                obs[:, i] - TARGET[i],
                label=label,
            )

        axes[0, col].set_title(result["name"])
        axes[0, col].set_ylabel("Position error (m)")
        axes[0, col].grid(True)
        axes[0, col].legend()

        # Velocity
        for i, label in enumerate(["Vx", "Vy", "Vz"]):
            axes[1, col].plot(
                times,
                obs[:, 6 + i],
                label=label,
            )

        axes[1, col].set_ylabel("Velocity (m/s)")
        axes[1, col].grid(True)
        axes[1, col].legend()

        # Motor actions
        for i in range(4):
            axes[2, col].plot(
                action_times,
                actions[:, i],
                label=f"M{i+1}",
            )

        axes[2, col].set_ylabel("Normalized action")
        axes[2, col].set_xlabel("Time (s)")
        axes[2, col].grid(True)
        axes[2, col].legend(ncol=2)

    fig.suptitle("PPO Controlled Initial-State Tests")
    fig.tight_layout()

    path = OUTPUT_DIR / "ppo_disturbance_tests.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)

    return path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = PPO.load(
        str(MODEL_PATH),
        device="cpu",
    )

    results = []

    for name, state in CASES.items():
        print(f"\n========== {name} ==========")

        result = run_case(model, name, state)
        results.append(result)

        obs = result["observations"]
        vel = obs[:, 6:9]

        print("Initial position:", obs[0, :3])
        print("Initial velocity:", obs[0, 6:9])
        print("Final position:", obs[-1, :3])
        print("Final velocity:", vel[-1])

        print(
            "Maximum horizontal deviation:",
            f"{result['horizontal_error'].max():.4f} m"
        )

        print(
            "Maximum altitude deviation:",
            f"{np.abs(result['position_error'][:, 2]).max():.4f} m"
        )

        print(
            "Final velocity magnitude:",
            f"{np.linalg.norm(vel[-1]):.4f} m/s"
        )

        print("Episode reward:", f"{result['reward']:.4f}")
        print("Steps:", result["steps"])
        print("Terminated:", result["terminated"])
        print("Truncated:", result["truncated"])

    print("\n========== Comparison ==========")

    print(
        f"{'Test':<18}"
        f"{'Reward':>12}"
        f"{'Max XY(m)':>12}"
        f"{'Final |V|(m/s)':>18}"
    )

    for r in results:
        final_velocity = np.linalg.norm(
            r["observations"][-1, 6:9]
        )

        print(
            f"{r['name']:<18}"
            f"{r['reward']:>12.4f}"
            f"{r['horizontal_error'].max():>12.4f}"
            f"{final_velocity:>18.4f}"
        )

    csv_path = save_csv(results)
    plot_path = plot_results(results)

    print("\n========== Saved Files ==========")
    print(csv_path)
    print(plot_path)


if __name__ == "__main__":
    main()
