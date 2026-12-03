import numpy as np
from pathlib import Path
from ruamel.yaml import YAML

# Load original reward coefficients.
config_path = (
    Path(__file__).parent.parent
    / "flightlib"
    / "configs"
    / "quadrotor_env.yaml"
)

with open(config_path, "r") as f:
    cfg = YAML().load(f)

rl = cfg["rl"]

coefficients = {
    "Position": float(rl["pos_coeff"]),
    "Attitude": float(rl["ori_coeff"]),
    "Linear velocity": float(rl["lin_vel_coeff"]),
    "Angular velocity": float(rl["ang_vel_coeff"]),
    "Action": float(rl["act_coeff"]),
}

# Observation:
# [x, y, z, yaw, pitch, roll, vx, vy, vz, wx, wy, wz]
goal = np.array(
    [0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    dtype=np.float64,
)

def calculate_reward(obs, action):
    """Reproduce the reward calculation in QuadrotorEnv::step."""

    errors = {
        "Position": obs[0:3] - goal[0:3],
        "Attitude": obs[3:6] - goal[3:6],
        "Linear velocity": obs[6:9] - goal[6:9],
        "Angular velocity": obs[9:12] - goal[9:12],
    }

    components = {}

    for name, error in errors.items():
        components[name] = (
            coefficients[name] * np.sum(error ** 2)
        )

    components["Action"] = (
        coefficients["Action"] * np.linalg.norm(action)
    )

    components["Survival"] = 0.1

    return components, sum(components.values())


def print_result(name, obs, action):
    components, total = calculate_reward(obs, action)

    print(f"\n{name}")
    for key, value in components.items():
        print(f"  {key:20s}: {value: .8f}")

    print(f"  {'Total reward':20s}: {total: .8f}")

    return total


print("========== Reward Coefficients ==========")
for name, value in coefficients.items():
    print(f"{name:20s}: {value}")

print("\n========== Individual Error Tests ==========")

action = np.zeros(4, dtype=np.float64)

# Ideal hover.
r0 = print_result("Ideal hover", goal.copy(), action)

# Position error: 0.5 m.
obs = goal.copy()
obs[0] += 0.5
r_position = print_result("Position error: 0.5 m", obs, action)

# Attitude error: 5 degrees.
obs = goal.copy()
obs[5] = np.deg2rad(5)
r_attitude = print_result("Roll error: 5 deg", obs, action)

# Linear velocity error: 0.2 m/s.
obs = goal.copy()
obs[6] = 0.2
r_velocity = print_result("Linear velocity error: 0.2 m/s", obs, action)

# Angular velocity error: 0.1 rad/s.
obs = goal.copy()
obs[9] = 0.1
r_angular = print_result("Angular velocity error: 0.1 rad/s", obs, action)

print("\n========== Error Scaling Test ==========")

for scale in [0.5, 1.0, 2.0]:
    obs = goal.copy()
    obs[0] = 0.5 * scale

    print_result(
        f"Position error: {0.5 * scale:.2f} m",
        obs,
        action,
    )

print("\n========== Action Penalty Test ==========")

obs = goal.copy()

for magnitude in [0.0, 0.25, 0.5, 1.0]:
    action = np.full(4, magnitude)
    print_result(
        f"Action magnitude: {magnitude}",
        obs,
        action,
    )

print("\n========== Combined Error Test ==========")

obs = goal.copy()
obs[0] = 0.5
obs[5] = np.deg2rad(5)
obs[6] = 0.2
obs[9] = 0.1

print_result("Combined perturbations", obs, np.zeros(4))

print("\n========== Basic Assertions ==========")

assert r0 > r_position
assert r0 > r_attitude
assert r0 > r_velocity
assert r0 > r_angular

print("PASS: Ideal hover has the highest reward in these tests.")
print("PASS: Individual state errors decrease reward.")
print("PASS: Reward calculation completed.")
