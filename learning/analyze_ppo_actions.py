import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from ruamel.yaml import YAML
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO

from learning.gymnasium_env import FlightmareEnv


ROOT = Path(__file__).resolve().parent.parent

RUN_DIR = ROOT / "learning/runs/ppo_hover_v2_20261203_214753"
MODEL_PATH = RUN_DIR / "best_model/best_model.zip"
OUTPUT_DIR = RUN_DIR / "evaluation"

SEED = 1004
MAX_STEPS = 250

CONFIG_PATH = ROOT / "flightlib/configs/quadrotor_env.yaml"


def load_dynamics():
    with open(CONFIG_PATH, "r") as f:
        cfg = YAML().load(f)

    dyn = cfg["quadrotor_dynamics"]

    mass = float(dyn["mass"])
    omega_min = float(dyn["motor_omega_min"])
    omega_max = float(dyn["motor_omega_max"])

    k0, k1, k2 = map(float, dyn["thrust_map"])

    # Flightmare constructor initializes motor_omega_max_ to 2000.
    # updateParams() changes motor_omega_max_ but does not recompute
    # thrust_max_. This reproduces the current C++ thrust clamp.
    constructor_omega_max = 2000.0

    thrust_max = (
        k0 * constructor_omega_max**2
        + k1 * constructor_omega_max
        + k2
    )

    mean = mass * 9.81 / 4.0
    std = mass * 2.0 * 9.81 / 4.0

    return {
        "mass": mass,
        "omega_min": omega_min,
        "omega_max": omega_max,
        "k0": k0,
        "k1": k1,
        "k2": k2,
        "thrust_max": thrust_max,
        "mean": mean,
        "std": std,
    }


def thrust_to_omega(thrust, p):
    k0 = p["k0"]
    k1 = p["k1"]
    k2 = p["k2"]

    discriminant = k1**2 - 4.0 * k0 * (k2 - thrust)

    omega = (
        -k1 + np.sqrt(np.maximum(discriminant, 0.0))
    ) / (2.0 * k0)

    return np.clip(
        omega,
        p["omega_min"],
        p["omega_max"],
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    params = load_dynamics()

    model = PPO.load(str(MODEL_PATH), device="cpu")

    env = TimeLimit(
        FlightmareEnv(randomize_initial_state=True),
        max_episode_steps=MAX_STEPS,
    )

    obs, _ = env.reset(seed=SEED)

    records = []
    total_reward = 0.0

    for step in range(MAX_STEPS):

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        # Normalized action -> desired motor thrust.
        thrust_raw = (
            action * params["std"] + params["mean"]
        )

        # Reproduce Flightmare's thrust saturation.
        thrust = np.clip(
            thrust_raw,
            0.0,
            params["thrust_max"],
        )

        # Desired motor thrust -> desired motor speed.
        omega = thrust_to_omega(thrust, params)

        next_obs, reward, terminated, truncated, _ = env.step(action)

        records.append({
            "time": (step + 1) * 0.02,
            "action": action.copy(),
            "thrust_raw": thrust_raw.copy(),
            "thrust": thrust.copy(),
            "omega": omega.copy(),
            "position": next_obs[:3].copy(),
            "attitude": next_obs[3:6].copy(),
            "velocity": next_obs[6:9].copy(),
            "reward": reward,
        })

        total_reward += reward
        obs = next_obs

        if terminated or truncated:
            break

    env.close()

    # Convert records into arrays.
    actions = np.array([r["action"] for r in records])
    thrusts = np.array([r["thrust"] for r in records])
    raw_thrusts = np.array([r["thrust_raw"] for r in records])
    omegas = np.array([r["omega"] for r in records])

    times = np.array([r["time"] for r in records])

    positions = np.array([r["position"] for r in records])
    attitudes = np.array([r["attitude"] for r in records])
    velocities = np.array([r["velocity"] for r in records])

    # Save CSV.
    csv_path = OUTPUT_DIR / f"actions_seed_{SEED}.csv"

    header = [
        "time",
        *[f"action_m{i+1}" for i in range(4)],
        *[f"raw_thrust_m{i+1}" for i in range(4)],
        *[f"thrust_m{i+1}" for i in range(4)],
        *[f"omega_m{i+1}" for i in range(4)],
        "x", "y", "z",
        "yaw", "pitch", "roll",
        "vx", "vy", "vz",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for i, r in enumerate(records):
            writer.writerow([
                r["time"],
                *r["action"],
                *r["thrust_raw"],
                *r["thrust"],
                *r["omega"],
                *r["position"],
                *r["attitude"],
                *r["velocity"],
            ])

    # Plot.
    fig, axes = plt.subplots(4, 1, figsize=(13, 13), sharex=True)

    labels = [f"Motor {i+1}" for i in range(4)]

    for i in range(4):
        axes[0].plot(times, actions[:, i], label=labels[i])

    axes[0].set_ylabel("Normalized action")
    axes[0].set_title("PPO Motor Actions")
    axes[0].legend(ncol=4)
    axes[0].grid(True)

    for i in range(4):
        axes[1].plot(times, thrusts[:, i], label=labels[i])

    axes[1].set_ylabel("Thrust (N)")
    axes[1].set_title("Desired Motor Thrust")
    axes[1].legend(ncol=4)
    axes[1].grid(True)

    for i in range(4):
        axes[2].plot(times, omegas[:, i], label=labels[i])

    axes[2].set_ylabel("Motor speed")
    axes[2].set_title("Desired Motor Speed")
    axes[2].legend(ncol=4)
    axes[2].grid(True)

    for i, label in enumerate(["X", "Y", "Z"]):
        axes[3].plot(
            times,
            positions[:, i] - positions[0, i],
            label=label,
        )

    axes[3].set_ylabel("Position deviation (m)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Position Response")
    axes[3].legend()
    axes[3].grid(True)

    fig.suptitle(f"PPO Action Analysis (Seed {SEED})")
    fig.tight_layout()

    plot_path = OUTPUT_DIR / f"actions_seed_{SEED}.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    # Statistics.
    print("\n========== PPO Action Statistics ==========")

    for i in range(4):
        print(f"\nMotor {i+1}")
        print(f"  Action mean: {actions[:, i].mean():.5f}")
        print(f"  Action std:  {actions[:, i].std():.5f}")
        print(f"  Action min:  {actions[:, i].min():.5f}")
        print(f"  Action max:  {actions[:, i].max():.5f}")
        print(f"  Thrust mean: {thrusts[:, i].mean():.5f} N")
        print(f"  Thrust range: [{thrusts[:, i].min():.5f}, "
              f"{thrusts[:, i].max():.5f}] N")
        print(f"  Omega mean: {omegas[:, i].mean():.3f}")

    print("\n========== Flight Summary ==========")
    print("Initial position:", positions[0])
    print("Final position:", positions[-1])
    print("Final attitude [deg]:", np.rad2deg(attitudes[-1]))
    print("Final velocity:", velocities[-1])
    print("Total reward:", total_reward)
    print("Steps:", len(records))

    print("\n========== Saved Files ==========")
    print(csv_path)
    print(plot_path)


if __name__ == "__main__":
    main()
