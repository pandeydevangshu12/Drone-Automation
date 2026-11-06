"""Calibrate the airsim_dyn v2 yaw-rate ceiling against E0 AirSim outcomes (PARENT only), then check it
out-of-sample against the PT-601 exploratory AirSim run.

    python -m wsp.evaluation.calibrate_dyn2 [--episodes 100]   -> experiments/E7_goal/dyn2_calibration.json

Rule (fixed before running): yaw_cap = argmin over the grid of
    sum over the 7 layouts of |d success| + |d collision| + |d timeout|   (synthetic dev vs E0 AirSim rates).
Also reports v1 (no cap) and checks that v1 code is unchanged by replaying E4 test2 PARENT episodes.
"""
from __future__ import annotations

import argparse
import csv

from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, load_ppo, write_json
from wsp.evaluation.airsim_like_env import AIRSIM_DYN
from wsp.evaluation.synthetic_eval import SPLIT_OFFSET, make_env, rollout

LAYOUTS = ["single", "offset1", "offset2", "gap_wide", "gap_narrow", "slalom", "cluster"]
GRID = [None, 1.3, 1.2, 1.1, 1.0, 0.9]
OUT = REPO_ROOT / "experiments" / "E7_goal"


def airsim_rates(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[r["scenario"]] = {k: float(r[f"{k}_rate"]) for k in ("success", "collision", "timeout")}
    return out


def synth_rates(model, cap, episodes):
    dyn = dict(AIRSIM_DYN, yaw_cap=cap)
    res = {}
    for name in LAYOUTS:
        env = make_env("layouts", name, "airsim_dyn", dyn_override=dyn)
        outs = [rollout(model, env, SPLIT_OFFSET["dev"] + i, 1, False)[0]["outcome"] for i in range(episodes)]
        res[name] = {k: outs.count(k) / episodes for k in ("success", "collision", "timeout")}
    return res


def mismatch(s, a):
    return sum(abs(s[n][k] - a[n][k]) for n in LAYOUTS for k in ("success", "collision", "timeout"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()
    parent = load_ppo(str(ORIGINAL_CHECKPOINT))
    e0 = airsim_rates(REPO_ROOT / "experiments/E0_baseline/airsim/airsim_metrics.csv")
    pt_air = airsim_rates(REPO_ROOT / "experiments/E6/airsim_exploratory_UNREGISTERED/airsim_metrics.csv")

    # v1 unchanged check: replay 30 E4 test2 PARENT episodes on airsim_dyn single
    ref = {int(r["seed"]): r["outcome"] for r in csv.DictReader(open(REPO_ROOT / "experiments/E4_wsp/test2_outcomes.csv"))
           if r["checkpoint"] == "PARENT" and r["condition"] == "airsim_dyn" and r["cell"] == "layouts:single"}
    env = make_env("layouts", "single", "airsim_dyn")
    v1_same = all(rollout(parent, env, s, 1, False)[0]["outcome"] == ref[s] for s in sorted(ref)[:30])
    print("v1 replay of 30 E4 test2 episodes identical:", v1_same, flush=True)

    grid = {}
    for cap in GRID:
        s = synth_rates(parent, cap, args.episodes)
        grid[str(cap)] = {"rates": s, "mismatch": mismatch(s, e0)}
        print(f"cap {cap}: mismatch {grid[str(cap)]['mismatch']:.2f}  "
              + " ".join(f"{n[:6]}:{s[n]['success']:.0%}/{s[n]['collision']:.0%}/{s[n]['timeout']:.0%}" for n in LAYOUTS),
              flush=True)
    best = min(grid, key=lambda c: grid[c]["mismatch"])
    print("E0 AirSim           " + " ".join(f"{n[:6]}:{e0[n]['success']:.0%}/{e0[n]['collision']:.0%}/{e0[n]['timeout']:.0%}"
                                           for n in LAYOUTS))
    cap = None if best == "None" else float(best)

    pt = load_ppo(str(REPO_ROOT / "checkpoints/candidates/PT-601.zip"))
    oos = {"v1": synth_rates(pt, None, args.episodes), f"v2(cap={cap})": synth_rates(pt, cap, args.episodes)}
    oos_mis = {k: mismatch(v, pt_air) for k, v in oos.items()}
    print("OOS PT-601 AirSim   " + " ".join(f"{n[:6]}:{pt_air[n]['success']:.0%}/{pt_air[n]['collision']:.0%}/{pt_air[n]['timeout']:.0%}"
                                           for n in LAYOUTS))
    for k, v in oos.items():
        print(f"OOS {k:<16}" + " ".join(f"{n[:6]}:{v[n]['success']:.0%}/{v[n]['collision']:.0%}/{v[n]['timeout']:.0%}"
                                      for n in LAYOUTS) + f"  mismatch {oos_mis[k]:.2f}")
    write_json({"rule": "argmin mismatch vs E0 AirSim (parent), grid " + str(GRID), "episodes_dev": args.episodes,
                "v1_replay_identical": v1_same, "e0_airsim": e0, "grid": grid, "chosen_yaw_cap": cap,
                "out_of_sample_PT601": {"airsim_exploratory_n5": pt_air, "synthetic": oos, "mismatch": oos_mis,
                                        "caveat": "AirSim side is n=5 per scenario, unregistered"}},
               OUT / "dyn2_calibration.json")


if __name__ == "__main__":
    main()
