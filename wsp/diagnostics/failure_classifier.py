"""Rule-based failure classification shared by both tiers (read-only).

Classes (rules are explicit so they can be audited; thresholds are module constants):
  success
  collision_late_turn   collision while still commanding >= 50% forward speed over the last 3 steps
                        (a0 > 0.0 means v_cmd > 1.5 m/s) -- the policy did not slow before contact
  collision_slow        collision while already slowed down (stuck / squeezed)
  goal_orbit            timeout with >= 20 steps inside 3 m of the goal (circling, never inside 0.8 m)
  timeout_other         any other timeout (e.g. stalled far from goal, wandering)
  sim_fault             AirSim only: drone left the -2 m altitude hold (z > -0.5)

    python -m wsp.diagnostics.failure_classifier --synthetic experiments/.../trajectories/*.npz \
        --airsim experiments/E0_baseline/airsim/* --out experiments/E2_diagnostics/failure_classes.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import Counter
from pathlib import Path

import numpy as np

from wsp.diagnostics.trajectory_analyzer import from_airsim, from_synthetic

LATE_TURN_A0 = 0.0
LATE_TURN_WINDOW = 3
ORBIT_RADIUS_M = 3.0
ORBIT_MIN_STEPS = 20
GROUND_Z = -0.5


def classify(ep: dict) -> dict:
    steps, outcome = ep["steps"], ep["outcome"]
    zs = [s.get("z", -2.0) for s in steps]
    near = sum(s["goal_dist"] < ORBIT_RADIUS_M for s in steps)
    tail = steps[-LATE_TURN_WINDOW:] if steps else []
    tail_a0 = float(np.mean([s["a0"] for s in tail])) if tail else float("nan")
    if ep["source"] == "airsim" and zs and max(zs) > GROUND_Z:
        cls = "sim_fault"
    elif outcome == "success":
        cls = "success"
    elif outcome == "collision":
        cls = "collision_late_turn" if tail_a0 > LATE_TURN_A0 else "collision_slow"
    elif outcome == "timeout":
        cls = "goal_orbit" if near >= ORBIT_MIN_STEPS else "timeout_other"
    else:
        cls = outcome
    rays = [s["argmin_ray"] for s in tail if s["argmin_ray"] >= 0]
    side = ("right" if np.mean(rays) < 11 else "left" if np.mean(rays) > 20 else "center") if rays else ""
    near_steps = [s for s in steps if s["goal_dist"] < ORBIT_RADIUS_M]
    return {"source": ep["source"], "scenario": ep["scenario"], "episode": ep["episode"], "outcome": outcome,
            "class": cls, "n_steps": len(steps), "steps_within_3m": near,
            "tail_mean_a0": tail_a0, "tail_min_depth_m": min((s["min_depth"] for s in tail), default=float("nan")),
            "obstacle_side_at_end": side,
            "near_goal_mean_a0": float(np.mean([s["a0"] for s in near_steps])) if near_steps else float("nan"),
            "near_goal_mean_speed": float(np.mean([s["speed"] for s in near_steps])) if near_steps else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", nargs="*", default=[])
    ap.add_argument("--airsim", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for pat in args.synthetic:
        for p in sorted(glob.glob(pat)):
            rows += [classify(e) for e in from_synthetic(p)]
    for pat in args.airsim:
        for d in sorted(glob.glob(pat)):
            if (Path(d) / "diagnostics.csv").exists() and (Path(d) / "results.csv").exists():
                rows += [classify(e) for e in from_airsim(d)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups: dict[tuple, Counter] = {}
    for r in rows:
        groups.setdefault((r["source"], r["scenario"]), Counter())[r["class"]] += 1
    for (src, scen), c in sorted(groups.items()):
        print(f"{src:<9} {scen:<40} " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
