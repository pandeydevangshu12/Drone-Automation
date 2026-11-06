"""Tier-1 (synthetic, fast) evaluation of a PPO checkpoint. Results are NEVER to be merged with AirSim results.

    python -m wsp.evaluation.synthetic_eval --model runs/ppo_avoid_dr/final.zip --episodes 200 \
        --split dev --out experiments/E0_baseline/synthetic

Suites
  arena    random curriculum maps at levels 0-4 (stress_test.StressEnv, training-condition sensor model)
  layouts  2D replicas of the 7 AirSim scenarios from airsim_scenarios.SCENARIOS, with small seeded start
           jitter (+-0.25 m lateral, +-5 deg yaw); 'cluster_rand' draws a new 9-pillar layout per episode

Conditions
  train    10 Hz, training sensor model (= stress_test 'baseline (training conditions)')
  rate5hz  each action held for 2 control steps (0.2 s) before the next observation -- approximates the
           4-5 Hz closed-loop rate measured in AirSim. Used to test the timing-mismatch hypothesis.
  airsim_dyn  AirSim-fitted vehicle dynamics (wsp/evaluation/airsim_like_env.py): ~0.3 s control period,
           1-step yaw delay, world-frame momentum (tau 1.1 s), 0.75 m collision envelope, 200 control steps.

Seed splits: dev = 0..N-1, holdout = 10000..10000+N-1. Use dev for diagnosis/patch design, holdout only
for final claims.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from wsp.common import load_ppo, sha256, write_json  # noqa: F401  (sets sys.path to repo root)
import airsim_scenarios  # noqa: E402  (no airsim import at module level)
from stress_test import ARENA_DEFAULT, StressEnv, wilson  # noqa: E402
from wsp.evaluation.airsim_like_env import AIRSIM_DYN, AIRSIM_DYN_V2, AirSimDynamicsMixin  # noqa: E402

SPLIT_OFFSET = {"dev": 0, "holdout": 10_000, "test2": 20_000,   # test2: fresh split for E4 (holdout selected E4)
                "test3": 30_000}                                # test3: E6/E7 confirmatory split (preregistered)
CONDITIONS = {"train": 1, "rate5hz": 2, "airsim_dyn": 1, "airsim_dyn2": 1}   # value = action repeat
LAYOUT_START = np.array([3.0, 10.0])


class LayoutEnv(StressEnv):
    """StressEnv (training sensor model) with a fixed AirSim-scenario layout instead of a random map.

    AirSim (north, east) -> 2D (x, y) = start + (north, -east); body-left is +y, matching avoid_env.
    """

    def __init__(self, scenario: str, **cfg):
        super().__init__(level=0, **cfg)
        self.scenario = scenario

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        rng = self.np_random
        if self.scenario == "cluster_rand":
            spec = dict(goal=(15.0, 0.0), pillars=airsim_scenarios.cluster_pillars(seed=int(rng.integers(1 << 30))))
        else:
            spec = airsim_scenarios.get_scenario(self.scenario)
        start = LAYOUT_START + np.array([0.0, rng.uniform(-0.25, 0.25)])
        self.centers = np.array([[LAYOUT_START[0] + n, LAYOUT_START[1] - e] for n, e, _ in spec["pillars"]]).reshape(-1, 2)
        self.radii = np.array([r for _, _, r in spec["pillars"]], dtype=float)
        self.goal = LAYOUT_START + np.array([spec["goal"][0], -spec["goal"][1]])
        self.pos = start.copy()
        self.yaw = float(rng.uniform(-math.radians(5), math.radians(5)))
        self.v = self.w = 0.0
        self.prev_a = np.zeros(2, dtype=np.float32)
        self.steps, self.path_len = 0, 0.0
        self.prev_dist = self.start_dist = float(np.linalg.norm(self.goal - self.pos))
        self._hist = None
        self.rays = self._cast()
        return self._obs(), self._info(False, False)


def rollout(model, env, seed: int, repeat: int, record: bool):
    obs, info = env.reset(seed=seed)
    done, steps, min_gap, ret = False, 0, float("inf"), 0.0
    traj_obs, traj_act = [], []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        if record:
            traj_obs.append(obs.copy())
            traj_act.append(np.asarray(action, dtype=np.float32).copy())
        for _ in range(repeat):
            obs, r, term, trunc, info = env.step(action)
            ret += r
            min_gap = min(min_gap, env._min_obstacle_gap())
            done = term or trunc
            if done:
                break
        steps += 1
    outcome = "success" if info["success"] else "collision" if info["collision"] else "timeout"
    return {"seed": seed, "outcome": outcome, "steps": steps, "return": ret, "path_ratio": info["path_ratio"],
            "min_obstacle_gap": min_gap if math.isfinite(min_gap) else None}, traj_obs, traj_act


class AirSimDynStressEnv(AirSimDynamicsMixin, StressEnv):
    pass


class AirSimDynLayoutEnv(AirSimDynamicsMixin, LayoutEnv):
    pass


def make_env(suite: str, name: str, condition: str, dyn_override: dict | None = None):
    """dyn_override (calibration only) replaces the dynamics dict of an airsim_dyn* env instance."""
    if condition == "airsim_dyn2":
        env = (AirSimDynStressEnv(int(name[-1]), **ARENA_DEFAULT) if suite == "arena"
               else AirSimDynLayoutEnv(name, **ARENA_DEFAULT))
        env.dyn = AIRSIM_DYN_V2
    else:
        dyn = condition == "airsim_dyn"
        if suite == "arena":
            env = (AirSimDynStressEnv if dyn else StressEnv)(int(name[-1]), **ARENA_DEFAULT)
        else:
            env = (AirSimDynLayoutEnv if dyn else LayoutEnv)(name, **ARENA_DEFAULT)
    if dyn_override is not None:
        env.dyn = dyn_override
    return env


def run(model, suite: str, name: str, condition: str, split: str, episodes: int, record_dir: Path | None):
    env = make_env(suite, name, condition)
    repeat = CONDITIONS[condition]
    eps, all_obs, all_act, ep_idx = [], [], [], []
    for i in range(episodes):
        ep, o, a = rollout(model, env, SPLIT_OFFSET[split] + i, repeat, record_dir is not None)
        eps.append(ep)
        if record_dir is not None:
            all_obs += o
            all_act += a
            ep_idx += [i] * len(o)
    if record_dir is not None:
        record_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(record_dir / f"{suite}_{name}_{condition}_{split}.npz",
                            obs=np.asarray(all_obs, np.float32), action=np.asarray(all_act, np.float32),
                            episode=np.asarray(ep_idx, np.int32),
                            outcome=np.asarray([e["outcome"] for e in eps]),
                            seed=np.asarray([e["seed"] for e in eps], np.int64))
    n = len(eps)
    k = sum(e["outcome"] == "success" for e in eps)
    lo, hi = wilson(k, n)
    gaps = [e["min_obstacle_gap"] for e in eps if e["min_obstacle_gap"] is not None]
    return {"suite": suite, "scenario": name, "condition": condition, "split": split, "episodes": n,
            "success_rate": k / n, "success_ci_low": lo, "success_ci_high": hi,
            "collision_rate": sum(e["outcome"] == "collision" for e in eps) / n,
            "timeout_rate": sum(e["outcome"] == "timeout" for e in eps) / n,
            "mean_steps": float(np.mean([e["steps"] for e in eps])),
            "mean_return": float(np.mean([e["return"] for e in eps])),
            "mean_path_ratio_success": float(np.mean([e["path_ratio"] for e in eps if e["outcome"] == "success"]))
            if k else None,
            "mean_min_obstacle_gap_m": float(np.mean(gaps)) if gaps else None}, eps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--split", choices=list(SPLIT_OFFSET), default="dev")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--suites", nargs="+", default=["arena", "layouts"], choices=["arena", "layouts"])
    ap.add_argument("--layouts", nargs="+", default=list(airsim_scenarios.SCENARIOS) + ["cluster_rand"])
    ap.add_argument("--record", action="store_true", help="save per-step obs/actions (for activation analysis)")
    ap.add_argument("--out", default="experiments/E0_baseline/synthetic")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_ppo(args.model)
    jobs = ([("arena", f"level{l}") for l in range(5)] if "arena" in args.suites else []) + \
           ([("layouts", s) for s in args.layouts] if "layouts" in args.suites else [])
    rows, per_episode = [], []
    t0 = time.time()
    for cond in args.conditions:
        for suite, name in jobs:
            row, eps = run(model, suite, name, cond, args.split, args.episodes,
                           out / "trajectories" if args.record else None)
            rows.append(row)
            per_episode += [{**e, "suite": suite, "scenario": name, "condition": cond} for e in eps]
            print(f"{cond:<8}{suite:<8}{name:<13} success {row['success_rate']:6.1%} "
                  f"[{row['success_ci_low']:.0%}-{row['success_ci_high']:.0%}]  coll {row['collision_rate']:6.1%}  "
                  f"timeout {row['timeout_rate']:6.1%}  steps {row['mean_steps']:6.1f}", flush=True)

    with open(out / f"synthetic_metrics_{args.split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / f"synthetic_episodes_{args.split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_episode[0]))
        w.writeheader()
        w.writerows(per_episode)
    write_json({"tier": "synthetic", "model": args.model, "sha256": sha256(args.model), "split": args.split,
                "seed_offset": SPLIT_OFFSET[args.split], "episodes_per_cell": args.episodes,
                "deterministic": True, "conditions": {c: (f"airsim-fitted dynamics {AIRSIM_DYN}" if c == "airsim_dyn"
                                   else f"action repeat {CONDITIONS[c]}") for c in args.conditions},
                "sensor_model": ARENA_DEFAULT, "wall_time_s": time.time() - t0, "rows": rows},
               out / f"synthetic_summary_{args.split}.json")
    print(f"wrote {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
