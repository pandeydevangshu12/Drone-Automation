"""
Visualise what the policy does: draws every episode's path in the arena.

    python plot_paths.py                          # level 4, 24 episodes, contact sheet
    python plot_paths.py --level 2 --episodes 12
    python plot_paths.py --hard                   # 15-20 obstacles
    python plot_paths.py --failures               # only keep failed episodes
    python plot_paths.py --episodes 300 --failures --max-plots 12
    python plot_paths.py --gif 5                  # animated GIF of episode seed 5

Output goes to the 'path_plots' folder.
Colours: green = success, red = collision, orange = timeout.
Dotted circle around the start/goal = just a marker; grey discs = obstacles.
"""
import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

import avoid_env
from avoid_env import AvoidEnv, ARENA, DRONE_R, GOAL_R, N_RAYS, MAX_RANGE

COLORS = {"success": "#2ca02c", "collision": "#d62728", "timeout": "#ff7f0e"}


def run_episode(model, env, seed, deterministic=True):
    obs, info = env.reset(seed=seed)
    layout = dict(centers=env.centers.copy(), radii=env.radii.copy(),
                  start=env.pos.copy(), goal=env.goal.copy())
    path = [env.pos.copy()]
    yaws = [env.yaw]
    min_gap = 1e9
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(action)
        path.append(env.pos.copy())
        yaws.append(env.yaw)
        min_gap = min(min_gap, env._min_obstacle_gap())
        done = term or trunc
    if info["success"]:
        outcome = "success"
    elif info["collision"]:
        outcome = "collision"
    else:
        outcome = "timeout"
    return dict(layout=layout, path=np.array(path), yaws=np.array(yaws), outcome=outcome,
                steps=len(path) - 1, seed=seed, min_gap=min_gap, path_ratio=info["path_ratio"])


def draw(ax, ep, title=True):
    L = ep["layout"]
    ax.set_xlim(0, ARENA)
    ax.set_ylim(0, ARENA)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for c, r in zip(L["centers"], L["radii"]):
        ax.add_patch(Circle(c, r, color="0.55"))
    ax.add_patch(Circle(L["goal"], GOAL_R, fill=False, ec="gold", lw=2))
    ax.plot(*L["goal"], marker="*", color="gold", ms=12, mec="k", mew=0.5, zorder=5)
    p = ep["path"]
    col = COLORS[ep["outcome"]]
    ax.plot(p[:, 0], p[:, 1], color=col, lw=1.6, zorder=4)
    ax.plot(*L["start"], marker="o", color="royalblue", ms=6, zorder=6)
    ax.plot(*p[-1], marker="x" if ep["outcome"] != "success" else "o", color=col, ms=8, mew=2, zorder=6)
    if title:
        ax.set_title(f"seed {ep['seed']}  {ep['outcome']}  {ep['steps']} steps\n"
                     f"closest gap {ep['min_gap']:.2f} m", fontsize=8, color=col)


def contact_sheet(eps, path, cols=4):
    rows = math.ceil(len(eps) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, ep in zip(axes.ravel(), eps):
        ax.axis("on")
        draw(ax, ep)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make_gif(model, env, seed, path):
    from matplotlib.animation import FuncAnimation, PillowWriter
    ep = run_episode(model, env, seed)
    L, p, yaws = ep["layout"], ep["path"], ep["yaws"]
    fig, ax = plt.subplots(figsize=(5, 5))
    draw(ax, dict(ep, path=p[:1]), title=False)
    line, = ax.plot([], [], color=COLORS[ep["outcome"]], lw=1.8, zorder=4)
    dot, = ax.plot([], [], "o", color="royalblue", ms=7, zorder=7)
    rays = [ax.plot([], [], color="deepskyblue", lw=0.4, alpha=0.6, zorder=3)[0] for _ in range(N_RAYS)]
    ang = np.linspace(-avoid_env.FOV / 2, avoid_env.FOV / 2, N_RAYS)

    def update(i):
        line.set_data(p[: i + 1, 0], p[: i + 1, 1])
        dot.set_data([p[i, 0]], [p[i, 1]])
        # approximate ray fan (clean geometry, ignores noise) for intuition only
        for r_line, a in zip(rays, ang):
            d = MAX_RANGE
            dx, dy = math.cos(yaws[i] + a), math.sin(yaws[i] + a)
            for c, rad in zip(L["centers"], L["radii"]):
                oc = p[i] - c
                b = dx * oc[0] + dy * oc[1]
                cc = oc @ oc - rad * rad
                disc = b * b - cc
                if disc >= 0:
                    t = -b - math.sqrt(disc)
                    if 0 < t < d:
                        d = t
            r_line.set_data([p[i, 0], p[i, 0] + d * dx], [p[i, 1], p[i, 1] + d * dy])
        ax.set_title(f"seed {seed}  step {i}/{len(p) - 1}  {ep['outcome']}", fontsize=9)
        return [line, dot, *rays]

    anim = FuncAnimation(fig, update, frames=len(p), interval=100, blit=False)
    anim.save(path, writer=PillowWriter(fps=10))
    plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="final_model.zip")
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--hard", action="store_true", help="15-20 obstacles at level 4")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--failures", action="store_true", help="plot only failed episodes")
    ap.add_argument("--max-plots", type=int, default=24)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--gif", type=int, default=None, metavar="SEED", help="make an animated GIF for this seed")
    ap.add_argument("--out", default="path_plots")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    model = PPO.load(args.model, device="cpu")
    if args.hard:
        avoid_env.LEVELS[4] = (15, 20)
        args.level = 4
    env = AvoidEnv(level=args.level, auto_curriculum=False)
    os.makedirs(args.out, exist_ok=True)

    if args.gif is not None:
        make_gif(model, env, args.gif, os.path.join(args.out, f"episode_seed{args.gif}.gif"))
        return

    eps = [run_episode(model, env, args.seed0 + i, deterministic=not args.stochastic)
           for i in range(args.episodes)]
    counts = {k: sum(e["outcome"] == k for e in eps) for k in COLORS}
    print(f"{args.episodes} episodes:", counts)
    print(f"mean steps {np.mean([e['steps'] for e in eps]):.1f}, "
          f"mean path ratio {np.mean([e['path_ratio'] for e in eps]):.2f} (1.0 = straight line)")
    fails = [e for e in eps if e["outcome"] != "success"]
    for e in fails:
        print(f"  FAIL seed {e['seed']}: {e['outcome']} after {e['steps']} steps")

    chosen = fails if args.failures else eps
    chosen = chosen[: args.max_plots]
    if not chosen:
        print("nothing to plot (no failures)")
        return
    name = "failures.png" if args.failures else "paths.png"
    contact_sheet(chosen, os.path.join(args.out, name))
    print("saved", os.path.join(args.out, name))
    print("re-run a specific one with:  python plot_paths.py --gif <seed>"
          + (" --hard" if args.hard else f" --level {args.level}"))


if __name__ == "__main__":
    main()