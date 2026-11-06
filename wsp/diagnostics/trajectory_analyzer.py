"""Load episodes from either tier into one common per-step representation (read-only).

Common step fields: goal_dist (m), min_depth (m), argmin_ray (0 = right .. 31 = left, or -1), a0, a1, speed (m/s)
Common episode fields: source, scenario, episode, outcome, steps[]

Sources
  synthetic  .npz written by `wsp.evaluation.synthetic_eval --record` (obs/action/episode/outcome)
             -> quantities are decoded from the observation itself (obs[34]*20, min(obs[:32])*8, obs[35]*3)
  airsim     an experiment scenario dir containing diagnostics.csv + results.csv (airsim_transfer_eval)
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from wsp.common import N_RAYS  # noqa: F401  (also sets sys.path)
from avoid_env import MAX_RANGE, VMAX  # noqa: E402


def from_synthetic(npz_path: str | Path, scenario: str | None = None) -> list[dict]:
    d = np.load(npz_path)
    obs, act, ep_idx, outcome = d["obs"], d["action"], d["episode"], d["outcome"].astype(str)
    scen = scenario or Path(npz_path).stem
    out = []
    for e in range(len(outcome)):
        m = ep_idx == e
        o, a = obs[m], np.clip(act[m], -1, 1)
        rays = o[:, :32] * MAX_RANGE
        steps = [{"goal_dist": float(o[i, 34] * 20.0), "min_depth": float(rays[i].min()),
                  "argmin_ray": int(rays[i].argmin()) if rays[i].min() < MAX_RANGE - 1e-3 else -1,
                  "a0": float(a[i, 0]), "a1": float(a[i, 1]), "speed": float(o[i, 35] * VMAX),
                  "obs": o[i]} for i in range(len(o))]
        out.append({"source": "synthetic", "scenario": scen, "episode": e, "outcome": outcome[e], "steps": steps})
    return out


def from_airsim(scenario_dir: str | Path) -> list[dict]:
    sdir = Path(scenario_dir)
    results = {r["episode"]: r for r in csv.DictReader(open(sdir / "results.csv"))}
    by_ep: dict[str, list[dict]] = {}
    for r in csv.DictReader(open(sdir / "diagnostics.csv")):
        by_ep.setdefault(r["episode"], []).append(r)
    out = []
    for ep, rows in sorted(by_ep.items(), key=lambda kv: int(kv[0])):
        steps = []
        for r in rows:
            f = lambda k, default=float("nan"): float(r[k]) if r.get(k) not in (None, "") else default
            steps.append({"goal_dist": f("goal_distance"), "min_depth": f("minimum_obstacle_distance"),
                          "argmin_ray": -1, "a0": float(np.clip(f("action_a0"), -1, 1)),
                          "a1": float(np.clip(f("action_a1"), -1, 1)), "speed": float(np.hypot(f("vx"), f("vy"))),
                          "z": f("z")})
        res = results.get(ep, {})
        out.append({"source": "airsim", "scenario": sdir.name, "episode": int(ep),
                    "outcome": res.get("outcome", "unknown"), "steps": steps})
    return out
