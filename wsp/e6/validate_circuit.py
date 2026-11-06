"""E6 independent circuit verification (does NOT import the applier).

    python -m wsp.e6.validate_circuit [--rollouts 100]     -> experiments/E6/circuit_validation.json

Checks
  A. architecture + observation semantics of the parent (layer types/shapes, Tanh, obs[35] meaning)
  B. state-dict diff: changed entries == patch manifest exactly; critic + log_std bit-identical; dtypes
  C. checkpoint round-trip: save -> reload -> identical actions; candidate sha256 == manifest
  D. function: on ODD dev episodes (not used for neuron selection), compare candidate - parent pre-clip a0 with
       (i)  the implemented formula  -(c/2)(1 + tanh(beta*tanh(alpha*(s - s0))))    -> isolates collateral error
       (ii) the intended formula     -c * sigmoid(kappa * (v - v0))                -> adds shape error
     plus a controlled speed sweep (obs[35] overwritten on real states), unintended a1 changes, and agreement
     with the E5a oracle hook (hard gate v > 1 m/s, removes the DX-001 forward contribution).
  E. optional dev rollouts (seeds 0..N-1) on the six E5a cells, next to the E5a oracle numbers. Feasibility only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from wsp.common import OBS_FEATURES, ORIGINAL_CHECKPOINT, REPO_ROOT, load_ppo, sha256, write_json
from wsp.diagnostics.unit_context import CELLS, gated_forward_edit, run_cell
from wsp.e6.states import SPEED_IDX, VMAX, load

E6 = REPO_ROOT / "experiments" / "E6"
CRITIC_PREFIXES = ("mlp_extractor.value_net.", "value_net.")


def raw_mean(pol, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return pol.action_net(pol.mlp_extractor.forward_actor(torch.as_tensor(obs))).numpy()


def stats(x: np.ndarray) -> dict:
    a = np.abs(x)
    return {"mean_abs": float(a.mean()), "p99_abs": float(np.quantile(a, 0.99)), "max_abs": float(a.max()),
            "mean_signed": float(x.mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=int, default=100, help="dev episodes per cell for part E (0 = skip)")
    args = ap.parse_args()
    prop = json.load(open(E6 / "llm_proposal.json"))
    man = json.load(open(E6 / "patch_manifest.json"))
    patch = json.load(open(E6 / "patches" / f"{man['id']}.json"))
    k = prop["circuit"]["constants"]
    cand_path = REPO_ROOT / man["candidate"]
    rep: dict = {"candidate": man["candidate"], "proposal": "experiments/E6/llm_proposal.json"}
    parent_sha = sha256(ORIGINAL_CHECKPOINT)
    assert parent_sha == prop["parent_sha256"]

    parent, cand = load_ppo(str(ORIGINAL_CHECKPOINT)), load_ppo(str(cand_path))
    pp, pc = parent.policy, cand.policy

    # A. architecture / semantics
    net = pp.mlp_extractor.policy_net
    arch = [f"{type(m).__name__}{tuple(m.weight.shape) if hasattr(m, 'weight') else ''}" for m in net]
    rep["A_architecture"] = {
        "actor": arch + [f"action_net{tuple(pp.action_net.weight.shape)}"],
        "ok": arch == ["Linear(128, 39)", "Tanh", "Linear(128, 128)", "Tanh"]
              and tuple(pp.action_net.weight.shape) == (2, 128),
        "features_extractor": type(pp.features_extractor).__name__,
        "obs35": OBS_FEATURES[SPEED_IDX],
        "obs35_sources": ["avoid_env._obs: self.v / VMAX", "stress_test.StressEnv.step: forward ground speed / VMAX",
                          "airsim_like_env: self.v = vel . heading -> obs[35], obs clipped to [-2, 2]"],
        "action_mapping": "v = (a0+1)/2*3 m/s, yaw = a1*1.5 rad/s, actions clipped to [-1, 1] (unchanged)"}
    assert rep["A_architecture"]["ok"]

    # B. state-dict diff
    sp = {n: t.detach().numpy() for n, t in pp.state_dict().items()}
    sc = {n: t.detach().numpy() for n, t in pc.state_dict().items()}
    changed = {(n, tuple(int(i) for i in idx)) for n in sp for idx in zip(*np.nonzero(sp[n] != sc[n]))}
    expected = {(e["tensor"], tuple(e["index"])) for e in patch["edits"]}
    values_ok = all(abs(float(sc[e["tensor"]][tuple(e["index"])]) - e["new_value"]) < 1e-7 for e in patch["edits"])
    rep["B_state_dict"] = {
        "n_changed": len(changed), "changed_equals_manifest": changed == expected, "new_values_match": values_ok,
        "critic_bit_identical": all(np.array_equal(sp[n], sc[n]) for n in sp if n.startswith(CRITIC_PREFIXES)),
        "log_std_bit_identical": bool(np.array_equal(sp["log_std"], sc["log_std"])),
        "dtypes_identical": all(sp[n].dtype == sc[n].dtype for n in sp),
        "changed_tensors": sorted({n for n, _ in changed})}
    assert all(v is True for kk, v in rep["B_state_dict"].items() if isinstance(v, bool))

    # D needs states; C uses them too
    val = load(parity=1, seed=1)
    allobs = np.concatenate(list(val.values()))

    # C. round-trip
    with tempfile.TemporaryDirectory() as td:
        p2 = Path(td) / "roundtrip.zip"
        cand.save(p2)
        re = load_ppo(str(p2))
        same = np.array_equal(cand.predict(allobs, deterministic=True)[0], re.predict(allobs, deterministic=True)[0])
        sd_same = all(np.array_equal(sc[n], t.detach().numpy()) for n, t in re.policy.state_dict().items())
    rep["C_roundtrip"] = {"candidate_sha256": sha256(cand_path), "matches_manifest": sha256(cand_path) == man["candidate_sha256"],
                          "reloaded_state_dict_identical": sd_same, "reloaded_actions_identical": bool(same),
                          "n_states": int(len(allobs))}

    # D. function
    s = allobs[:, SPEED_IDX].astype(np.float64)
    v = s * VMAX
    implemented = -(k["c"] / 2) * (1 + np.tanh(k["beta"] * np.tanh(k["alpha"] * (s - k["s0"]))))
    intended = -k["c"] / (1 + np.exp(-k["kappa_per_mps"] * (v - k["v0_mps"])))
    ra, rc = raw_mean(pp, allobs), raw_mean(pc, allobs)
    d0, d1 = rc[:, 0] - ra[:, 0], rc[:, 1] - ra[:, 1]
    ca, cc = np.clip(ra, -1, 1), np.clip(rc, -1, 1)
    bins = [(-1, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 2.0), (2.0, 3.5)]
    by_bin = []
    for lo, hi in bins:
        m = (v >= lo) & (v < hi)
        if m.any():
            by_bin.append({"v_mps": f"[{lo},{hi})", "n": int(m.sum()), "d_a0_mean": float(d0[m].mean()),
                           "intended_mean": float(intended[m].mean()),
                           "err_vs_intended_max": float(np.abs(d0[m] - intended[m]).max()),
                           "d_a1_max_abs": float(np.abs(d1[m]).max())})
    rep["D_function_on_dev_states"] = {
        "states": "ODD dev episodes (validation half), train + airsim_dyn, 26 cells",
        "n": int(len(allobs)),
        "a0_err_vs_implemented_formula(collateral)": stats(d0 - implemented),
        "a0_err_vs_intended_sigmoid": stats(d0 - intended),
        "a1_unintended_change_raw": stats(d1),
        "a1_unintended_change_clipped": stats(cc[:, 1] - ca[:, 1]),
        "a0_change_when_slow_v<0.5": stats(d0[v < 0.5]) if (v < 0.5).any() else None,
        "by_speed_bin": by_bin,
        "per_cell_max_abs_err_vs_intended": {c: float(np.abs((raw_mean(pc, o)[:, 0] - raw_mean(pp, o)[:, 0]) -
                                                             (-k["c"] / (1 + np.exp(-k["kappa_per_mps"] * (o[:, SPEED_IDX] * VMAX - k["v0_mps"])))))
                                                      .max()) for c, o in val.items()}}

    # controlled sweep: overwrite obs[35] on 2000 real states
    rng = np.random.default_rng(7)
    base = allobs[rng.choice(len(allobs), 2000, replace=False)].copy()
    sweep = []
    for vv in np.round(np.arange(-0.5, 3.01, 0.1), 2):
        o = base.copy(); o[:, SPEED_IDX] = vv / VMAX
        dd = raw_mean(pc, o)[:, 0] - raw_mean(pp, o)[:, 0]
        tgt = -k["c"] / (1 + np.exp(-k["kappa_per_mps"] * (vv - k["v0_mps"])))
        sweep.append({"v_mps": float(vv), "d_a0_mean": float(dd.mean()), "d_a0_std": float(dd.std()),
                      "intended": float(tgt), "max_abs_err": float(np.abs(dd - tgt).max())})
    rep["D_speed_sweep"] = {"n_states_per_point": 2000, "points": sweep,
                            "max_abs_err_over_sweep": max(p["max_abs_err"] for p in sweep)}

    # oracle agreement (clipped actions, the ones the env applies)
    gate = lambda o: o[:, SPEED_IDX] * VMAX > 1.0
    with gated_forward_edit(pp, gate):
        oa = np.clip(raw_mean(pp, allobs), -1, 1)
    do, dc = oa[:, 0] - ca[:, 0], cc[:, 0] - ca[:, 0]
    rep["D_oracle_agreement_clipped_a0"] = {
        "oracle": "E5a hook: remove DX-001 forward contribution when v > 1 m/s (hard step, state-dependent size)",
        "mean_d_a0_oracle": float(do.mean()), "mean_d_a0_circuit": float(dc.mean()),
        "abs_diff": stats(dc - do), "corr": float(np.corrcoef(dc, do)[0, 1]),
        "agree_brake_gt_0.5": float(((dc < -0.5) == (do < -0.5)).mean()),
        "clipped_action_v_cmd_mps_mean": {"parent": float(((ca[:, 0] + 1) * 1.5).mean()),
                                          "oracle": float(((oa[:, 0] + 1) * 1.5).mean()),
                                          "circuit": float(((cc[:, 0] + 1) * 1.5).mean())}}

    # E. dev rollouts
    if args.rollouts:
        e5a = json.load(open(REPO_ROOT / "experiments/E5a_context/e5a_report.json"))["oracle_gates"]["success"]
        res = {}
        for suite, name, cond in CELLS:
            outs, _ = run_cell(cand, suite, name, cond, args.rollouts)
            key = f"{cond}:{name}"
            res[key] = {"circuit": outs.count("success") / args.rollouts,
                        "timeout": outs.count("timeout") / args.rollouts,
                        "oracle_speed>1.0_E5a": e5a["speed>1.0"][key], "parent_E5a": e5a["parent"][key],
                        "PT-201_E5a": e5a["always (=PT-201)"][key]}
            print(f"  E {key:<22} circuit {res[key]['circuit']:.0%}  oracle {res[key]['oracle_speed>1.0_E5a']:.0%}  "
                  f"parent {res[key]['parent_E5a']:.0%}", flush=True)
        rep["E_dev_rollouts"] = {"seeds": f"dev 0..{args.rollouts - 1}", "note": "feasibility only; same seeds as "
                                 "E5a, which chose the threshold -> not evidence for any claim", "cells": res}

    assert sha256(ORIGINAL_CHECKPOINT) == parent_sha
    rep["parent_sha256_unchanged"] = True
    write_json(rep, E6 / "circuit_validation.json")
    D = rep["D_function_on_dev_states"]
    print("B", {kk: vv for kk, vv in rep["B_state_dict"].items() if kk != "changed_tensors"})
    print("C", rep["C_roundtrip"])
    print("D collateral", D["a0_err_vs_implemented_formula(collateral)"], "\n  vs intended", D["a0_err_vs_intended_sigmoid"],
          "\n  a1 raw", D["a1_unintended_change_raw"], "\n  slow", D["a0_change_when_slow_v<0.5"])
    for b in D["by_speed_bin"]:
        print("  ", b)
    print("sweep max err", rep["D_speed_sweep"]["max_abs_err_over_sweep"])
    print("oracle", rep["D_oracle_agreement_clipped_a0"])


if __name__ == "__main__":
    main()
