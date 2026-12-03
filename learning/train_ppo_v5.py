import argparse
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import TimeLimit

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor

from learning.gymnasium_env import HoverErrorEnv as FlightmareEnv
from learning.hover_policy import HoverCenteredPolicy


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "learning" / "runs"

MAX_EPISODE_STEPS = 250


def make_env(seed=None, randomize=True, monitor_file=None):
    """Create one independent Flightmare Gymnasium environment."""

    env = FlightmareEnv(
        randomize_initial_state=randomize,
    )

    env = TimeLimit(
        env,
        max_episode_steps=MAX_EPISODE_STEPS,
    )

    if monitor_file is not None:
        env = Monitor(env, filename=str(monitor_file))
    else:
        env = Monitor(env)

    return env


def main():
    parser = argparse.ArgumentParser(
        description="Train a PPO policy on Flightmare."
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--eval-freq",
        type=int,
        default=5_000,
    )

    parser.add_argument(
        "--save-freq",
        type=int,
        default=20_000,
    )

    args = parser.parse_args()

    # Create an independent directory for this experiment.
    run_name = datetime.now().strftime(
        "ppo_hover_v5_%Y%m%d_%H%M%S"
    )

    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_dir = run_dir / "checkpoints"
    best_model_dir = run_dir / "best_model"
    eval_log_dir = run_dir / "evaluation"

    checkpoint_dir.mkdir()
    best_model_dir.mkdir()
    eval_log_dir.mkdir()

    train_monitor = run_dir / "train_monitor.csv"
    eval_monitor = run_dir / "eval_monitor.csv"

    print("========== PPO Training Configuration ==========")
    print("Run directory:", run_dir)
    print("Algorithm: PPO")
    print("Policy: HoverCenteredPolicy")
    print("Actor network: [128, 128]")
    print("Critic network: [128, 128]")
    print("Learning rate: 3e-4")
    print("Gamma: 0.99")
    print("GAE lambda: 0.95")
    print("Rollout steps: 2048")
    print("Batch size: 256")
    print("Epochs: 10")
    print("Total timesteps:", args.timesteps)
    print("Evaluation frequency:", args.eval_freq)
    print("Random seed:", args.seed)

    config = {
        "algorithm": "PPO",
        "policy": "HoverCenteredPolicy",
        "policy_kwargs": {
            "net_arch": {
                "pi": [128, 128],
                "vf": [128, 128],
            }
        },
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "n_steps": 2048,
        "batch_size": 256,
        "n_epochs": 10,
        "total_timesteps": args.timesteps,
        "seed": args.seed,
        "max_episode_steps": MAX_EPISODE_STEPS,
    }

    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    # Training environment.
    train_env = make_env(
        seed=args.seed,
        randomize=True,
        monitor_file=train_monitor,
    )

    # Independent evaluation environment.
    eval_env = make_env(
        seed=args.seed + 1000,
        randomize=True,
        monitor_file=eval_monitor,
    )

    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=args.save_freq,
            save_path=str(checkpoint_dir),
            name_prefix="ppo_flightmare",
        ),

        EvalCallback(
            eval_env,
            best_model_save_path=str(best_model_dir),
            log_path=str(eval_log_dir),
            eval_freq=args.eval_freq,
            n_eval_episodes=5,
            deterministic=True,
            render=False,
        ),
    ])

    # Enable TensorBoard only if installed.
    try:
        import tensorboard  # noqa: F401
        tensorboard_log = str(run_dir / "tensorboard")
        print("TensorBoard: enabled")
    except ImportError:
        tensorboard_log = None
        print("TensorBoard: unavailable; Monitor logs remain enabled")

    model = PPO(
        policy=HoverCenteredPolicy,
        env=train_env,

        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,

        gamma=0.99,
        gae_lambda=0.95,

        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,

        policy_kwargs=dict(
            net_arch=dict(
                pi=[128, 128],
                vf=[128, 128],
            )
        ),

        seed=args.seed,
        device="auto",
        verbose=1,
        tensorboard_log=tensorboard_log,
    )

    print("\n========== Training Started ==========\n")

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            tb_log_name="PPO",
        )

        model.save(str(run_dir / "final_model"))

        print("\n========== Training Completed ==========")
        print("Final model:", run_dir / "final_model.zip")
        print("Best model:", best_model_dir / "best_model.zip")
        print("Checkpoints:", checkpoint_dir)
        print("Evaluation logs:", eval_log_dir)
        print("Training monitor:", train_monitor)

    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
