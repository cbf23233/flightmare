import numpy as np
from pathlib import Path
from stable_baselines3 import PPO

from learning.gymnasium_env import FlightmareEnv

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "learning/runs/ppo_baseline_20261203_204128"
    / "best_model/best_model.zip"
)

model = PPO.load(str(MODEL_PATH), device="cpu")

# State: position, quaternion [w,x,y,z],
#        linear velocity, angular velocity
states = {
    "Hover": [
        0, 0, 5, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0
    ],
    "Descending": [
        0, 0, 5, 1, 0, 0, 0,
        0, 0, -0.5, 0, 0, 0
    ],
    "Lower altitude": [
        0, 0, 3.5, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0
    ],
}

mass = 0.73
mean = mass * 9.81 / 4
std = mass * 2 * 9.81 / 4
hover_thrust = mass * 9.81

print("========== PPO Vertical Control Diagnosis ==========")

for name, state in states.items():

    env = FlightmareEnv(
        initial_state=np.asarray(state, dtype=np.float32),
        randomize_initial_state=False,
    )

    try:
        obs, _ = env.reset(seed=42)

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        action = np.asarray(action, dtype=np.float64)
        thrust = action * std + mean
        collective = float(thrust.sum())

        print(f"\n========== {name} ==========")
        print("Initial position:", np.round(obs[:3], 5))
        print("Initial attitude:", np.round(obs[3:6], 5))
        print("Initial velocity:", np.round(obs[6:9], 5))

        print("Normalized action:", np.round(action, 6))
        print("Motor thrust (N):", np.round(thrust, 5))

        print(f"Collective thrust: {collective:.5f} N")
        print(f"Hover thrust:      {hover_thrust:.5f} N")
        print(f"Thrust difference: {collective-hover_thrust:+.5f} N")

    finally:
        env.close()

print("\n========== Diagnosis Complete ==========")
