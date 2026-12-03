"""Compare Flightmare hover policies and save a standalone animated HTML replay."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


def rollout(run, remove_bias, dx):
    from stable_baselines3 import PPO
    from learning.gymnasium_env import HoverErrorEnv

    model = PPO.load(run / "best_model/best_model.zip", device="cpu")
    state = np.zeros(13, dtype=np.float32)
    state[0], state[2], state[3] = dx, 5, 1
    env = HoverErrorEnv(initial_state=state, randomize_initial_state=False)
    try:
        obs, _ = env.reset(seed=1004)
        bias = np.zeros(4, dtype=np.float32)
        if remove_bias:
            bias, _ = model.predict(np.zeros_like(obs), deterministic=True)
        rows = [obs.copy()]
        for _ in range(2000):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, truncated, _ = env.step(np.clip(action - bias, -1, 1))
            rows.append(obs.copy())
            if done or truncated:
                break
        return np.asarray(rows)
    finally:
        env.close()


def render(series, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    xy, dist, height, speed = axes.flat
    xy.set(xlabel="X (m)", ylabel="Y (m)", title="Top view")
    xy.set_aspect("equal", adjustable="datalim")
    xy.scatter(0, 0, marker="x", color="black", label="Target")
    for axis, title, unit in [(dist, "Horizontal offset", "m"),
                              (height, "Height error", "m"),
                              (speed, "Horizontal speed", "m/s")]:
        axis.set(xlabel="Time (s)", ylabel=unit, title=title)
        axis.axhline(0, color="0.7", lw=0.8)
    tracks = []
    for label, obs, color in series:
        t = np.arange(len(obs)) * .02
        data = [(obs[:, 0], obs[:, 1]), (t, np.hypot(obs[:, 0], obs[:, 1])),
                (t, obs[:, 2]), (t, np.hypot(obs[:, 6], obs[:, 7]))]
        for axis, (x, y) in zip(axes.flat, data):
            axis.plot(x, y, color=color, alpha=.65, lw=1.7, label=label)
            dot, = axis.plot([], [], "o", ms=6, color=color)
            tracks.append((dot, x, y))
        if len(obs) == 2001:
            print(f"{label} | peaks in (35, 40] s: XY {max(data[1][1][-250:]):.4f} m,"
                  f" speed {max(data[3][1][-250:]):.4f} m/s")
        else:
            print(f"{label} ended at {t[-1]:.2f} s")
    for axis in axes.flat:
        axis.grid(alpha=.2)
    xy.legend(fontsize=8)
    clock = fig.suptitle("Hover replay")
    def update(index):
        clock.set_text(f"Hover replay   |   {index * .02:.1f} s")
        for dot, x, y in tracks:
            if index < len(x):
                dot.set_data([x[index]], [y[index]])
            else:
                dot.set_data([], [])
    last = max(len(obs) for _, obs, _ in series) - 1
    frames = sorted(set(range(0, last + 1, 20)) | {last})
    movie = FuncAnimation(fig, update, frames=frames, interval=100)
    with plt.rc_context({"animation.embed_limit": 100}):
        html = movie.to_jshtml(default_mode="once")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('<meta charset="utf-8"><title>Flightmare hover replay</title>' + html)
    plt.close(fig)
    print(output.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Run directory for a height-error policy")
    p.add_argument("--baseline", type=Path, help="Optional v4 run; subtract its target action")
    p.add_argument("--dx", type=float, default=.5, help="Initial X offset in metres")
    args = p.parse_args()
    series = []
    if args.baseline:
        series.append(("V4 bias-corrected", rollout(args.baseline, True, args.dx), "#d47418"))
    series.append((args.run.name.split("_20")[0], rollout(args.run, False, args.dx), "#186fb4"))
    render(series, args.run / "evaluation" / f"hover_replay_dx_{args.dx:g}.html")
