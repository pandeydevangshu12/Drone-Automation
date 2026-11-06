"""E4 driver: combined / graded action_net edits, evaluated on the fresh test2 split.

    python -m wsp.orchestration.e4_run [--workers 1]

Follows experiments/E4_wsp/preregistration.json. Resumable (completed cells are skipped).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import wsp.editing.checkpoint_manager as cm
from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, sha256, write_json
from wsp.editing.patch_generator import column_edit, make_patch, parent_state
from wsp.editing.weight_editor import CANDIDATES, apply_patch
from wsp.evaluation.candidate_eval import evaluate
from wsp.evaluation.regression_test import gate, paired

E4 = REPO_ROOT / "experiments" / "E4_wsp"
U4, U3, U2 = [59, 83, 48, 31], [59, 83, 48], [83, 31]
SPECS = {  # id: (units, rows, scale, description, random family)
    "PT-201": (U4, (0,), 0.0, "fwd x0, 4 units", "A"),
    "PT-202": (U4, (0,), 0.5, "fwd x0.5, 4 units", "B"),
    "PT-203": (U4, (0,), -0.5, "fwd x-0.5, 4 units", "B"),
    "PT-204": (U3, (0,), 0.0, "fwd x0, 3 units", "A"),
    "PT-205": (U4, (0, 1), 0.5, "both x0.5, 4 units", "B"),
    "PT-206": (U2, (0, 1), 0.5, "both x0.5, u83+u31", "B"),
}


def multi(st, units, rows, scale):
    return [e for u in units for e in column_edit(st, u, rows, scale)]


def build(parent: str) -> tuple[dict, dict]:
    st = parent_state(parent)
    patches, family = {}, {}
    for pid, (units, rows, scale, desc, fam) in SPECS.items():
        patches[pid] = make_patch(pid, parent, "DX-001", f"{desc}: combined/graded reduction of units that raise "
                                  "forward speed near obstacles (DX-001)", "E3: forward-row edits clean but small; "
                                  "whole-column edits large but regress orbit/cluster", multi(st, units, rows, scale))
    pool = [u for u in range(128) if u not in U4]
    for fam, seed, base, rows, scale in (("A", 20261105, 301, (0,), 0.0), ("B", 20261106, 321, (0, 1), 0.5)):
        rng = np.random.default_rng(seed)
        for i in range(20):
            units = [int(u) for u in rng.choice(pool, size=4, replace=False)]
            pid = f"PT-{base + i:03d}"
            patches[pid] = make_patch(pid, parent, "DX-001", f"RANDOM CONTROL family {fam}: units {units}",
                                      "preregistered random-edit control", multi(st, units, rows, scale))
            family[pid] = fam
    return patches, family


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    cm.REGISTRY = E4 / "registry.json"
    prereg = json.load(open(E4 / "preregistration.json"))
    parent = str(ORIGINAL_CHECKPOINT)
    assert prereg["parent"]["sha256"] == sha256(parent)
    split = prereg["evaluation"]["split"]

    patches, family = build(parent)
    (E4 / "patches").mkdir(parents=True, exist_ok=True)
    for pid, p in patches.items():
        write_json(p, E4 / "patches" / f"{pid}.json")
        if not (CANDIDATES / f"{pid}.zip").exists():
            apply_patch(p, parent)
    print(f"{len(patches)} candidates ready ({time.time() - t0:.0f}s)", flush=True)

    ev = prereg["evaluation"]
    full_jobs = ([("airsim_dyn", c) for c in ev["target_cells_airsim_dyn"] + ev["other_cells_airsim_dyn"]]
                 + [("train", c) for c in ev["train_cells"]])
    target_jobs = [("airsim_dyn", c) for c in ev["target_cells_airsim_dyn"]]
    hyp = {pid: str(CANDIDATES / f"{pid}.zip") for pid in SPECS}
    rnd = {pid: str(CANDIDATES / f"{pid}.zip") for pid in family}
    out_csv = E4 / "test2_outcomes.csv"
    evaluate({"PARENT": parent, **hyp}, full_jobs, split, args.episodes, out_csv, args.workers)
    rows = evaluate(rnd, target_jobs, split, args.episodes, out_csv, args.workers)
    print(f"evaluation done ({time.time() - t0:.0f}s)", flush=True)

    tcells = ev["target_cells_airsim_dyn"]
    rand = {pid: paired(rows, "PARENT", pid, "airsim_dyn", tcells) for pid in rnd}
    fam_deltas = {f: [rand[p]["delta_pp"] for p in rnd if family[p] == f] for f in ("A", "B")}
    results = {pid: gate(rows, "PARENT", pid, prereg, fam_deltas[SPECS[pid][4]], len(SPECS)) for pid in SPECS}
    for pid, g in results.items():
        cm.set_status(pid, "passed_synthetic_gate" if g["pass"] else "rejected",
                      f"E4 gate: G1={g['G1']} G2={g['G2']} G3={g['G3']} G4={g['G4']}")
    for pid in rnd:
        cm.set_status(pid, "rejected", "random control (never eligible)")
    write_json({"preregistration": "experiments/E4_wsp/preregistration.json", "split": split,
                "episodes_per_cell": args.episodes, "random_controls": rand,
                "random_delta_pp": {f: {"min": min(d), "max": max(d), "mean": float(np.mean(d))}
                                    for f, d in fam_deltas.items()},
                "candidates": results, "wall_time_s": time.time() - t0}, E4 / "e4_gate_results.json")

    for f, d in fam_deltas.items():
        print(f"random family {f}: target d_pp min {min(d):+.1f} mean {np.mean(d):+.1f} max {max(d):+.1f}")
    print(f"{'id':<8}{'edit':<22}{'target':>16}{'d_pp':>7}{'p':>10}{'train d':>9}  G1 G2 G3 G4 PASS  regressions")
    for pid, g in results.items():
        t = g["target_pooled"]
        reg = [f"{k}{c}({v['delta_pp']:+.0f})" for k, cells in (("train:", g["train_cells"]), ("dyn:", g["other_dyn_cells"]))
               for c, v in cells.items() if v["delta_pp"] < 0 and v["p_mcnemar"] < 0.05]
        print(f"{pid:<8}{SPECS[pid][3]:<22}{t['parent_success']:>7.1%}->{t['cand_success']:<7.1%}{t['delta_pp']:>+7.1f}"
              f"{t['p_mcnemar']:>10.1e}{g['train_pooled']['delta_pp']:>+9.1f}  "
              + "  ".join("Y" if g[x] else "-" for x in ("G1", "G2", "G3", "G4", "pass")) + "  " + ", ".join(reg))


if __name__ == "__main__":
    main()
