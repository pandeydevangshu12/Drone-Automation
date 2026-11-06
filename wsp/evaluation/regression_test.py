"""Paired statistics and the pre-registered E3 synthetic gate (experiments/E3_wsp/preregistration.json)."""
from __future__ import annotations

from math import comb


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = parent succeeded & candidate failed, c = the reverse."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, p)


def paired(rows: list[dict], parent: str, cand: str, cond: str, cells: list[str]) -> dict:
    """Pool the given cells; pair episodes by (cell, seed)."""
    idx = {}
    for r in rows:
        if r["condition"] == cond and r["cell"] in cells and r["checkpoint"] in (parent, cand):
            idx.setdefault((r["cell"], r["seed"]), {})[r["checkpoint"]] = r["outcome"] == "success"
    pairs = [(v[parent], v[cand]) for v in idx.values() if parent in v and cand in v]
    n = len(pairs)
    sp = sum(a for a, _ in pairs)
    sc = sum(b for _, b in pairs)
    b = sum(a and not c for a, c in pairs)
    c = sum(c and not a for a, c in pairs)
    return {"n": n, "parent_success": sp / n if n else float("nan"), "cand_success": sc / n if n else float("nan"),
            "delta_pp": 100.0 * (sc - sp) / n if n else float("nan"), "parent_only": b, "cand_only": c,
            "p_mcnemar": mcnemar_exact(b, c)}


def gate(rows, parent, cand, prereg, random_deltas: list[float], n_candidates: int) -> dict:
    ev = prereg["evaluation"]
    target = paired(rows, parent, cand, "airsim_dyn", ev["target_cells_airsim_dyn"])
    g1 = target["delta_pp"] > 0 and target["p_mcnemar"] < 0.01 / n_candidates
    g2 = bool(random_deltas) and all(target["delta_pp"] > d for d in random_deltas)
    train_cells = {c: paired(rows, parent, cand, "train", [c]) for c in ev["train_cells"]}
    train_pool = paired(rows, parent, cand, "train", ev["train_cells"])
    g3 = (not any(v["delta_pp"] < 0 and v["p_mcnemar"] < 0.05 for v in train_cells.values())
          and train_pool["delta_pp"] >= -1.0)
    other = {c: paired(rows, parent, cand, "airsim_dyn", [c]) for c in ev["other_cells_airsim_dyn"]}
    g4 = not any(v["delta_pp"] < 0 and v["p_mcnemar"] < 0.05 for v in other.values())
    target_cells = {c: paired(rows, parent, cand, "airsim_dyn", [c]) for c in ev["target_cells_airsim_dyn"]}
    return {"candidate": cand, "G1": g1, "G2": g2, "G3": g3, "G4": g4, "pass": g1 and g2 and g3 and g4,
            "target_pooled": target, "target_cells": target_cells, "train_pooled": train_pool,
            "train_cells": train_cells, "other_dyn_cells": other}
