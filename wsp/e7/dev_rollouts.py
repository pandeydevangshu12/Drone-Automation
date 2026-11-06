"""Dev-seed closed-loop rollouts of one or more checkpoints on the E7 feasibility cells (dev only, never a claim).

    python -m wsp.e7.dev_rollouts --ids PT-603 [--episodes 60]  -> experiments/E7_goal/dev_rollouts_<ids>.json
"""
from __future__ import annotations

import argparse

import numpy as np

from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, load_ppo, write_json
from wsp.e7.validate_goal_circuit import CELLS
from wsp.evaluation.synthetic_eval import SPLIT_OFFSET, make_env, rollout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=60)
    args = ap.parse_args()
    paths = {i: str(ORIGINAL_CHECKPOINT) if i == "PARENT" else str(REPO_ROOT / f"checkpoints/candidates/{i}.zip")
             for i in args.ids}
    models = {i: load_ppo(p) for i, p in paths.items()}
    res: dict = {}
    for suite, name, cond in CELLS:
        key = f"{cond}:{name}"
        res[key] = {}
        for i, m in models.items():
            env = make_env(suite, name, cond)
            eps = [rollout(m, env, SPLIT_OFFSET["dev"] + s, 1, False)[0] for s in range(args.episodes)]
            oc = [e["outcome"] for e in eps]
            r = {o: oc.count(o) / len(oc) for o in ("success", "collision", "timeout")}
            r["mean_steps_success"] = float(np.mean([e["steps"] for e in eps if e["outcome"] == "success"])) \
                if "success" in oc else None
            res[key][i] = r
        print(f"  {key:<22}" + "  ".join(
            f"{i} {r['success']:.0%}/{r['collision']:.0%}/{r['timeout']:.0%}"
            + (f" ({r['mean_steps_success']:.0f} st)" if r["mean_steps_success"] else "") for i, r in res[key].items()),
            flush=True)
    write_json({"seeds": f"dev 0..{args.episodes - 1}", "format": "success/collision/timeout", "cells": res},
               REPO_ROOT / "experiments/E7_goal" / f"dev_rollouts_{'_'.join(args.ids)}.json")


if __name__ == "__main__":
    main()
