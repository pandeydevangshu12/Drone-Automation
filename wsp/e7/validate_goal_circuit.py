"""Independent verification of PT-602 (= PT-601 + goal-proximity brake). Does NOT import the applier.

    python -m wsp.e7.validate_goal_circuit [--rollouts 100]   -> experiments/E7_goal/circuit_validation_PT-602.json

B  diff PT-601 -> PT-602 == PT-602 patch; diff original -> PT-602 == union of both patches; critic/log_std identical
C  round-trip
D  ODD dev states: (PT-602 - PT-601) raw a0 vs intended -c*sigmoid(-kappa(d - d0)); a1 drift; distance sweep;
   PT-601 speed circuit still intact: (PT-602 - parent) - goal term - speed term
F  real AirSim states (PT-601 flight logs, obs logged): commanded speed near the goal under PARENT / PT-601 / PT-602
E  optional dev rollouts under airsim_dyn2 (target tier) and train dynamics: PARENT, PT-601, PT-602
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import tempfile
from pathlib import Path

import numpy as np

from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, load_ppo, sha256, write_json
from wsp.diagnostics.goal_orbit import LOGS, PT601_LOGS, PT601_SCEN
from wsp.e6.states import VMAX, load
from wsp.e6.validate_circuit import CRITIC_PREFIXES, raw_mean, stats
from wsp.evaluation.synthetic_eval import SPLIT_OFFSET, make_env, rollout

E7 = REPO_ROOT / "experiments" / "E7_goal"
CELLS = [("layouts", n, "airsim_dyn2") for n in ("single", "offset1", "offset2", "slalom", "gap_wide", "cluster")] + \
        [("arena", "level4", "airsim_dyn2")] + \
        [("layouts", n, "train") for n in ("single", "offset1", "cluster", "cluster_rand")] + [("arena", "level4", "train")]


def sig(z):
    return 1 / (1 + np.exp(-z))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=int, default=0)
    args = ap.parse_args()
    p2 = json.load(open(E7 / "llm_proposal_PT-602.json"))
    p1 = json.load(open(REPO_ROOT / "experiments/E6/llm_proposal.json"))
    patch2 = json.load(open(E7 / "patches/PT-602.json"))
    patch1 = json.load(open(REPO_ROOT / "experiments/E6/patches/PT-601.json"))
    man = json.load(open(E7 / "patch_manifest_PT-602.json"))
    k2, k1 = p2["circuit"]["constants"], p1["circuit"]["constants"]
    root_sha = sha256(ORIGINAL_CHECKPOINT)
    assert root_sha == p2["root_checkpoint_sha256"]
    paths = {"PARENT": str(ORIGINAL_CHECKPOINT), "PT-601": str(REPO_ROOT / "checkpoints/candidates/PT-601.zip"),
             "PT-602": str(REPO_ROOT / man["candidate"])}
    m = {k: load_ppo(v) for k, v in paths.items()}
    rep: dict = {"candidate": man["candidate"], "proposal": "experiments/E7_goal/llm_proposal_PT-602.json"}

    # B
    sd = {k: {n: t.detach().numpy() for n, t in mm.policy.state_dict().items()} for k, mm in m.items()}
    diff = lambda a, b: {(n, tuple(int(i) for i in idx)) for n in sd[a] for idx in zip(*np.nonzero(sd[a][n] != sd[b][n]))}
    s2 = {(e["tensor"], tuple(e["index"])) for e in patch2["edits"]}
    s1 = {(e["tensor"], tuple(e["index"])) for e in patch1["edits"]}
    d12, d02 = diff("PT-601", "PT-602"), diff("PARENT", "PT-602")
    rep["B_state_dict"] = {
        "n_changed_vs_PT601": len(d12), "changed_vs_PT601_equals_patch": d12 == s2,
        "n_changed_vs_original": len(d02), "changed_vs_original_equals_union": d02 == (s1 | s2),
        "circuit_units_disjoint": not ({p1["circuit"]["K_layer1_unit"], p1["circuit"]["J_layer2_unit"]} &
                                       {p2["circuit"]["K_layer1_unit"], p2["circuit"]["J_layer2_unit"]}),
        "actor_fraction_vs_original": len(d02) / 21892,
        "critic_bit_identical": all(np.array_equal(sd["PARENT"][n], sd["PT-602"][n]) for n in sd["PARENT"]
                                    if n.startswith(CRITIC_PREFIXES)),
        "log_std_bit_identical": bool(np.array_equal(sd["PARENT"]["log_std"], sd["PT-602"]["log_std"]))}
    assert all(v is True for v in rep["B_state_dict"].values() if isinstance(v, bool)), rep["B_state_dict"]

    val = load(parity=1, seed=1)
    X = np.concatenate(list(val.values()))
    # C
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "rt.zip"
        m["PT-602"].save(f)
        rt = load_ppo(str(f))
        rep["C_roundtrip"] = {"actions_identical": bool(np.array_equal(m["PT-602"].predict(X, deterministic=True)[0],
                                                                       rt.predict(X, deterministic=True)[0])),
                              "candidate_sha256_matches_manifest": sha256(paths["PT-602"]) == man["candidate_sha256"]}

    # D
    d = X[:, 34] * 20.0
    v = X[:, 35] * VMAX
    goal_int = -k2["c"] * sig(-k2["kappa_per_m"] * (d - k2["d0_m"]))
    speed_int = -k1["c"] * sig(k1["kappa_per_mps"] * (v - k1["v0_mps"]))
    r0, r1, r2 = (raw_mean(m[k].policy, X) for k in ("PARENT", "PT-601", "PT-602"))
    g = r2[:, 0] - r1[:, 0]
    bands = []
    for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 6), (6, 10), (10, 40)):
        mm = (d >= lo) & (d < hi)
        if mm.any():
            bands.append({"d_m": f"[{lo},{hi})", "n": int(mm.sum()), "d_a0_mean": float(g[mm].mean()),
                          "intended_mean": float(goal_int[mm].mean()), "max_abs_err": float(np.abs(g[mm] - goal_int[mm]).max())})
    rep["D_function_on_dev_states"] = {
        "n": int(len(X)),
        "goal_term_err_vs_intended": stats(g - goal_int),
        "a1_change_vs_PT601_raw": stats(r2[:, 1] - r1[:, 1]),
        "a1_change_vs_original_raw": stats(r2[:, 1] - r0[:, 1]),
        "combined_residual_vs_original(both intended terms)": stats(r2[:, 0] - r0[:, 0] - goal_int - speed_int),
        "by_goal_distance": bands}
    rng = np.random.default_rng(7)
    base = X[rng.choice(len(X), 2000, replace=False)].copy()
    sweep = []
    for dd in np.round(np.arange(0.0, 12.01, 0.25), 2):
        o = base.copy(); o[:, 34] = dd / 20.0
        delta = raw_mean(m["PT-602"].policy, o)[:, 0] - raw_mean(m["PT-601"].policy, o)[:, 0]
        tgt = -k2["c"] * sig(-k2["kappa_per_m"] * (dd - k2["d0_m"]))
        sweep.append({"d_m": float(dd), "d_a0_mean": float(delta.mean()), "intended": float(tgt),
                      "max_abs_err": float(np.abs(delta - tgt).max())})
    rep["D_distance_sweep"] = {"points": sweep, "max_abs_err": max(p["max_abs_err"] for p in sweep)}

    # F: real AirSim states from PT-601 logs
    F = {}
    for name, scen in zip(PT601_LOGS, PT601_SCEN):
        rows = list(csv.DictReader(open(glob.glob(str(LOGS / f"{name}*" / "*.csv"))[0])))
        O = np.array([[float(r[f"obs_{i:02d}"]) for i in range(39)] for r in rows], np.float32)
        near = O[:, 34] * 20 < 3.0
        if near.sum() < 10:
            continue
        F[scen] = {"n_states_lt3m": int(near.sum())}
        for k in ("PARENT", "PT-601", "PT-602"):
            vc = (np.clip(raw_mean(m[k].policy, O[near])[:, 0], -1, 1) + 1) * 1.5
            F[scen][k] = {"v_cmd_median": float(np.median(vc)), "frac_v_cmd_lt_0.8": float((vc < 0.8).mean()),
                          "frac_v_cmd_zero": float((vc < 0.05).mean())}
    rep["F_airsim_states_near_goal"] = {"note": "commanded speed (m/s) on the logged AirSim observations within 3 m "
                                        "of the goal; open-loop (states come from PT-601 flights)", "per_scenario": F}

    # E
    if args.rollouts:
        res = {}
        for suite, name, cond in CELLS:
            key = f"{cond}:{name}"
            res[key] = {}
            for k, mm in m.items():
                env = make_env(suite, name, cond)
                eps = [rollout(mm, env, SPLIT_OFFSET["dev"] + i, 1, False)[0] for i in range(args.rollouts)]
                oc = [e["outcome"] for e in eps]
                res[key][k] = {o: oc.count(o) / len(oc) for o in ("success", "collision", "timeout")}
                res[key][k]["mean_steps_success"] = float(np.mean([e["steps"] for e in eps if e["outcome"] == "success"])) \
                    if "success" in oc else None
            print(f"  E {key:<22}" + "  ".join(f"{k} {res[key][k]['success']:.0%}/{res[key][k]['collision']:.0%}/"
                                               f"{res[key][k]['timeout']:.0%}" for k in m), flush=True)
        rep["E_dev_rollouts"] = {"seeds": f"dev 0..{args.rollouts - 1}", "cells": res,
                                 "note": "feasibility only (dev seeds); success/collision/timeout"}

    assert sha256(ORIGINAL_CHECKPOINT) == root_sha
    write_json(rep, E7 / "circuit_validation_PT-602.json")
    print("B", rep["B_state_dict"]); print("C", rep["C_roundtrip"])
    D = rep["D_function_on_dev_states"]
    print("D goal err", D["goal_term_err_vs_intended"], "\n  a1 vs PT-601", D["a1_change_vs_PT601_raw"],
          "\n  combined residual", D["combined_residual_vs_original(both intended terms)"],
          "\n  sweep max err", rep["D_distance_sweep"]["max_abs_err"])
    for b in D["by_goal_distance"]:
        print("  ", b)
    for s, f_ in F.items():
        print(f"F {s:<10} n={f_['n_states_lt3m']:<4}" + "  ".join(
            f"{k}: v_med {f_[k]['v_cmd_median']:.2f} <0.8 {f_[k]['frac_v_cmd_lt_0.8']:.0%} stop {f_[k]['frac_v_cmd_zero']:.0%}"
            for k in ("PARENT", "PT-601", "PT-602")))


if __name__ == "__main__":
    main()
