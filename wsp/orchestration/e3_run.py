"""E3 driver: generate patches -> validate/apply -> paired holdout evaluation -> pre-registered gate.

    python -m wsp.orchestration.e3_run [--episodes 200] [--workers 12]

Everything follows experiments/E3_wsp/preregistration.json. The gate is computed by code; the LLM neither
evaluates nor approves candidates.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, write_json
from wsp.editing.checkpoint_manager import REGISTRY, set_status
from wsp.editing.patch_generator import column_edit, make_patch, parent_state
from wsp.editing.weight_editor import CANDIDATES, apply_patch
from wsp.evaluation.candidate_eval import evaluate
from wsp.evaluation.regression_test import gate, paired

E3 = REPO_ROOT / "experiments" / "E3_wsp"
UNITS = [59, 31, 83, 48]
VARIANTS = {"a": (0, 1), "b": (0,), "c": (1,)}
VARIANT_TEXT = {"a": "both action rows", "b": "forward row only", "c": "yaw row only"}


def build_patches(parent: str) -> dict[str, dict]:
    st = parent_state(parent)
    patches, k = {}, 1
    for u in UNITS:
        for v, rows in VARIANTS.items():
            pid = f"PT-{k:03d}"
            patches[pid] = make_patch(
                pid, parent, "DX-001",
                hypothesis=f"Layer-2 unit {u} raises forward speed near obstacles (DX-001 H1/H2); silence its {VARIANT_TEXT[v]}.",
                rationale=f"Phase-2 dev-seed ablation of unit {u} improved airsim_dyn single without train regression.",
                edits=column_edit(st, u, rows), expected_effect="earlier braking under slow dynamics",
                regression_risks=["more timeouts", "train-dynamics regressions"])
            k += 1
    rng = np.random.default_rng(20261104)
    pool = [u for u in range(128) if u not in UNITS]
    for i, u in enumerate(rng.choice(pool, size=20, replace=False)):
        pid = f"PT-{101 + i:03d}"
        patches[pid] = make_patch(pid, parent, "DX-001", hypothesis=f"RANDOM CONTROL: silence layer-2 unit {int(u)}",
                                  rationale="random-edit control of identical type and size (preregistered)",
                                  edits=column_edit(st, int(u), (0, 1)))
    return patches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    prereg = json.load(open(E3 / "preregistration.json"))
    parent = str(ORIGINAL_CHECKPOINT)
    assert prereg["parent"]["sha256"] == __import__("wsp.common", fromlist=["x"]).sha256(parent)

    # 1. patches + candidates (idempotent: reuse existing immutable candidates)
    patches = build_patches(parent)
    (E3 / "patches").mkdir(parents=True, exist_ok=True)
    for pid, p in patches.items():
        write_json(p, E3 / "patches" / f"{pid}.json")
        if not (CANDIDATES / f"{pid}.zip").exists():
            apply_patch(p, parent)
    print(f"{len(patches)} candidates ready ({time.time() - t0:.0f}s)", flush=True)

    # 2. paired holdout evaluation
    ev = prereg["evaluation"]
    full_jobs = ([("airsim_dyn", c) for c in ev["target_cells_airsim_dyn"] + ev["other_cells_airsim_dyn"]]
                 + [("train", c) for c in ev["train_cells"]])
    target_jobs = [("airsim_dyn", c) for c in ev["target_cells_airsim_dyn"]]
    hyp = {pid: str(CANDIDATES / f"{pid}.zip") for pid in patches if int(pid[3:]) < 100}
    rnd = {pid: str(CANDIDATES / f"{pid}.zip") for pid in patches if int(pid[3:]) >= 100}
    out_csv = E3 / "holdout_outcomes.csv"
    evaluate({"PARENT": parent, **hyp}, full_jobs, "holdout", args.episodes, out_csv, args.workers)
    rows = evaluate(rnd, target_jobs, "holdout", args.episodes, out_csv, args.workers)
    print(f"evaluation done ({time.time() - t0:.0f}s)", flush=True)

    # 3. gate
    rand = {pid: paired(rows, "PARENT", pid, "airsim_dyn", ev["target_cells_airsim_dyn"]) for pid in rnd}
    rand_deltas = [v["delta_pp"] for v in rand.values()]
    results = {pid: gate(rows, "PARENT", pid, prereg, rand_deltas, len(hyp)) for pid in hyp}
    for pid, g in results.items():
        set_status(pid, "passed_synthetic_gate" if g["pass"] else "rejected",
                   f"E3 synthetic gate: G1={g['G1']} G2={g['G2']} G3={g['G3']} G4={g['G4']}")
    for pid in rnd:
        set_status(pid, "rejected", "random control (never eligible)")
    write_json({"preregistration": "experiments/E3_wsp/preregistration.json", "split": "holdout",
                "episodes_per_cell": args.episodes, "random_controls": rand,
                "random_delta_pp": {"min": min(rand_deltas), "max": max(rand_deltas),
                                    "mean": float(np.mean(rand_deltas))},
                "candidates": results, "wall_time_s": time.time() - t0}, E3 / "e3_gate_results.json")

    print(f"\nrandom controls: target delta pp min {min(rand_deltas):+.1f} mean {np.mean(rand_deltas):+.1f} "
          f"max {max(rand_deltas):+.1f}")
    print(f"{'id':<8}{'edit':<22}{'target':>16}{'d_pp':>7}{'p':>10}{'train d':>9}  G1 G2 G3 G4 PASS")
    for pid, g in results.items():
        k = int(pid[3:]) - 1
        desc = f"u{UNITS[k // 3]} {VARIANT_TEXT['abc'[k % 3]]}"
        t = g["target_pooled"]
        print(f"{pid:<8}{desc:<22}{t['parent_success']:>7.1%}->{t['cand_success']:<7.1%}{t['delta_pp']:>+7.1f}"
              f"{t['p_mcnemar']:>10.1e}{g['train_pooled']['delta_pp']:>+9.1f}  "
              + "  ".join("Y" if g[x] else "-" for x in ("G1", "G2", "G3", "G4", "pass")))
    print(f"registry: {REGISTRY}")


if __name__ == "__main__":
    main()
