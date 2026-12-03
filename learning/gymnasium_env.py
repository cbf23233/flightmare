import numpy as np
import gymnasium as gym
from gymnasium import spaces
import flightgym
from pathlib import Path


class FlightmareEnv(gym.Env):
    """Gymnasium interface for Flightmare Quadrotor."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path=None,
        initial_state=None,
        randomize_initial_state=True,
    ):
        super().__init__()

        if config_path is None:
            config_path = (
                Path(__file__).parent
                / "configs"
                / "vec_env_ppo.yaml"
            )

        self.env = flightgym.QuadrotorEnv_v1(str(config_path))

        self.num_envs = self.env.getNumOfEnvs()
        self.obs_dim = self.env.getObsDim()
        self.act_dim = self.env.getActDim()

        if self.num_envs != 1:
            self.env.close()
            raise ValueError(
                "FlightmareEnv requires exactly one environment."
            )

        # Nominal state: stationary hover at (0, 0, 5).
        if initial_state is None:
            initial_state = [
                0, 0, 5,
                1, 0, 0, 0,
                0, 0, 0,
                0, 0, 0,
            ]

        self.initial_state = np.asarray(
            initial_state, dtype=np.float32
        ).copy()

        if self.initial_state.shape != (13,):
            self.env.close()
            raise ValueError("Initial state must contain 13 elements.")

        if not np.all(np.isfinite(self.initial_state)):
            self.env.close()
            raise ValueError("Initial state must be finite.")

        q_norm = np.linalg.norm(self.initial_state[3:7])

        if q_norm < 1e-6:
            self.env.close()
            raise ValueError("Initial quaternion cannot be zero.")

        self.initial_state[3:7] /= q_norm

        self.randomize_initial_state = randomize_initial_state

        # Initial-state randomization ranges.
        self.position_noise = 0.5       # m, X/Y
        self.altitude_noise = 0.5       # m, +/- around nominal
        self.attitude_noise = np.deg2rad(5.0)
        self.velocity_noise = 0.2       # m/s
        self.angular_velocity_noise = 0.1  # rad/s

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.act_dim,),
            dtype=np.float32,
        )

        self._state = self.initial_state.reshape(1, 13).copy()
        self._obs = np.zeros(
            (1, self.obs_dim), dtype=np.float32
        )
        self._reward = np.zeros(1, dtype=np.float32)
        self._done = np.zeros(1, dtype=np.bool_)
        self._extra_info = np.zeros(
            (1, 0), dtype=np.float32
        )

        self._closed = False

    @staticmethod
    def _euler_to_quaternion(roll, pitch, yaw):
        """Convert ZYX Euler angles to quaternion [w, x, y, z]."""

        cr = np.cos(roll / 2)
        sr = np.sin(roll / 2)
        cp = np.cos(pitch / 2)
        sp = np.sin(pitch / 2)
        cy = np.cos(yaw / 2)
        sy = np.sin(yaw / 2)

        return np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dtype=np.float32)

    def _sample_initial_state(self):
        state = self.initial_state.copy()

        # Position: X/Y +/- 0.5 m, Z +/- 0.5 m.
        state[0] += self.np_random.uniform(
            -self.position_noise, self.position_noise
        )
        state[1] += self.np_random.uniform(
            -self.position_noise, self.position_noise
        )
        state[2] += self.np_random.uniform(
            -self.altitude_noise, self.altitude_noise
        )

        # Small attitude perturbations around nominal attitude.
        roll, pitch, yaw = self.np_random.uniform(
            -self.attitude_noise,
            self.attitude_noise,
            size=3,
        )

        state[3:7] = self._euler_to_quaternion(
            roll, pitch, yaw
        )

        # Linear velocity.
        state[7:10] += self.np_random.uniform(
            -self.velocity_noise,
            self.velocity_noise,
            size=3,
        )

        # Body angular velocity.
        state[10:13] += self.np_random.uniform(
            -self.angular_velocity_noise,
            self.angular_velocity_noise,
            size=3,
        )

        return state

    def _policy_observation(self):
        return self._obs[0].copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if self._closed:
            raise RuntimeError("Environment is closed.")

        if seed is not None:
            self.env.setSeed(int(seed))

        randomize = self.randomize_initial_state

        if options is not None:
            randomize = options.get("randomize", randomize)

        if randomize:
            self._state[0] = self._sample_initial_state()
        else:
            self._state[0] = self.initial_state

        if not self.env.resetState(self._state, self._obs):
            raise RuntimeError("Flightmare resetState failed.")

        return self._policy_observation(), {}

    def step(self, action):
        if self._closed:
            raise RuntimeError("Environment is closed.")

        action = np.asarray(action, dtype=np.float32)

        if action.shape != (self.act_dim,):
            raise ValueError(
                f"Expected action shape {(self.act_dim,)}, "
                f"got {action.shape}"
            )

        if not np.all(np.isfinite(action)):
            raise ValueError("Action contains non-finite values.")

        action = np.clip(
            action, -1.0, 1.0
        ).reshape(1, self.act_dim)

        if not self.env.step(
            action,
            self._obs,
            self._reward,
            self._done,
            self._extra_info,
        ):
            raise RuntimeError("Flightmare step failed.")

        return (
            self._policy_observation(),
            float(self._reward[0]),
            bool(self._done[0]),
            False,
            {},
        )

    def close(self):
        if not self._closed:
            self.env.close()
            self._closed = True


class HoverErrorEnv(FlightmareEnv):
    """Hover policy observation with altitude relative to the 5 m target."""

    def _policy_observation(self):
        obs = super()._policy_observation()
        obs[2] -= 5.0
        return obs
