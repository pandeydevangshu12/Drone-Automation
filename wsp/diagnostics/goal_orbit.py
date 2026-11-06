"""DX-002 quantification: why does the drone circle the goal in AirSim? (read-only)

    python -m wsp.diagnostics.goal_orbit        -> experiments/E7_goal/dx002_quant.json

A. AirSim, PT-601 exploratory flight logs (they carry the exact 39-dim policy observation per step):
   raw (pre-clip) a0/a1 of PARENT and PT-601 on the real AirSim states near the goal, measured speed,
   achieved vs commanded yaw rate (with the 1-step delay), effective turn radius.
B. AirSim, E0 parent flight logs (no obs): same speed / yaw / radius quantities.
C. Synthetic dev recordings (airsim_dyn, train): same quantities, to see why airsim_dyn under-predicts orbits.
"""
from __future__ import annotations

import csv
import glob
import math
from pathlib import Path

import numpy as np
import torch

from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, load_ppo, sha256, write_json

OUT = REPO_ROOT / "experiments" / "E7_goal"
LOGS = REPO_ROOT / "airsim_results" / "ppo_flight_logs"
PT601_LOGS = ["flight_20261104T171751_442250Z", "flight_20261104T172334_462554Z", "flight_20261104T172500_894501Z",
              "flight_20261104T172747_812840Z", "flight_20261104T172905_815215Z", "flight_20261104T173428_158545Z",
              "flight_20261104T173931_626352Z"]
PT601_SCEN = ["single", "gap_narrow", "slalom", "gap_wide", "offset1", "offset2", "cluster"]
BANDS = [(0.8, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 6.0), (6.0, 10.0)]
NEAR = 4.0


def raw_actions(pol, obs):
    with torch.no_grad():
        return pol.action_net(pol.mlp_extractor.forward_actor(torch.as_tensor(obs, dtype=torch.float32))).numpy()


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "p10": float(np.percentile(x, 10)), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "mean": float(x.mean())} if len(x) else {"n": 0}


def read_log(name):
    f = glob.glob(str(LOGS / f"{name}*" / "*.csv"))[0]
    return list(csv.DictReader(open(f)))


def yaw_kinematics(rows):
    """Per step: achieved yaw rate (rad/s, from consecutive pre_yaw), commanded (t) and (t-1), speed, goal dist."""
    out = []
    by_ep: dict = {}
    for r in rows:
        by_ep.setdefault(r["episode"], []).append(r)
    for ep, rs in by_ep.items():
        rs.sort(key=lambda r: int(r["step"]))
        for i in range(1, len(rs) - 1):
            try:
                dt = float(rs[i + 1]["observation_timestamp"]) - float(rs[i]["observation_timestamp"])
                if not 0.1 < dt < 0.6:            # skip takeoff gap / stalls
                    continue
                dyaw = (float(rs[i + 1]["pre_yaw"]) - float(rs[i]["pre_yaw"]) + 180) % 360 - 180
                # pre_yaw: AirSim degrees, clockwise +; commands: policy convention, left + (rad/s)
                out.append({"ep": ep, "dt": dt, "w_ach": -math.radians(dyaw) / dt,
                            "w_cmd": float(rs[i]["actual_command_yaw_rate"]),
                            "w_cmd_prev": float(rs[i - 1]["actual_command_yaw_rate"]),
                            "v": float(rs[i]["pre_body_forward_velocity"]), "d": float(rs[i]["pre_goal_distance"])})
            except (ValueError, KeyError):
                continue
    return out


def yaw_fit(k):
    """Least squares w_ach = g0*w_cmd + g1*w_cmd_prev (no intercept)."""
    X = np.array([[s["w_cmd"], s["w_cmd_prev"]] for s in k])
    y = np.array([s["w_ach"] for s in k])
    g, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - ((y - X @ g) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"gain_current": float(g[0]), "gain_prev": float(g[1]), "total_gain": float(g.sum()), "r2": float(r2),
            "n": int(len(y))}


def near_goal_summary(k):
    nk = [s for s in k if s["d"] < NEAR and s["dt"] > 0]
    v = np.array([s["v"] for s in nk])
    w = np.abs([s["w_ach"] for s in nk])
    return {"speed_mps": q(v), "abs_yaw_rate_achieved": q(w), "abs_yaw_rate_cmd": q(np.abs([s["w_cmd"] for s in nk])),
            "turn_radius_m": q(v / np.maximum(w, 1e-3)), "dt_s": q([s["dt"] for s in nk])}


def main() -> None:
    before = sha256(ORIGINAL_CHECKPOINT)
    par = load_ppo(str(ORIGINAL_CHECKPOINT)).policy
    pt = load_ppo(str(REPO_ROOT / "checkpoints/candidates/PT-601.zip")).policy
    rep: dict = {"diagnostic": "DX-002 goal orbit", "parent_sha256": before, "near_goal_m": NEAR,
                 "goal_radius_m": 0.8}

    # A. PT-601 AirSim logs with obs
    A = {}
    k601 = []
    for name, scen in zip(PT601_LOGS, PT601_SCEN):
        rows = read_log(name)
        k601 += yaw_kinematics(rows)          # per log: episode ids restart in every log
        obs = np.array([[float(r[f"obs_{i:02d}"]) for i in range(39)] for r in rows], np.float32)
        d = np.array([float(r["pre_goal_distance"]) for r in rows])
        rp, rc = raw_actions(par, obs), raw_actions(pt, obs)
        bands = {}
        for lo, hi in BANDS:
            m = (d >= lo) & (d < hi)
            if m.sum() >= 5:
                bands[f"{lo}-{hi}m"] = {"n": int(m.sum()), "parent_raw_a0": q(rp[m, 0]), "pt601_raw_a0": q(rc[m, 0]),
                                        "pt601_abs_raw_a1": q(np.abs(rc[m, 1])),
                                        "obs_speed_mps": q(obs[m, 35] * 3)}
        A[scen] = {"steps": len(rows), "bands": bands}
    rep["A_airsim_PT601_with_obs"] = {"per_scenario": A, "yaw_fit": yaw_fit(k601), "near_goal": near_goal_summary(k601)}

    # B. E0 parent AirSim logs (no obs)
    e0 = sorted(p.name for p in LOGS.glob("flight_20261104*") if p.name < "flight_20261104T171751")
    k0 = []
    for n in e0:
        try:
            k0 += yaw_kinematics(read_log(n))
        except (IndexError, KeyError):
            pass
    rep["B_airsim_E0_parent"] = {"n_logs": len(e0), "yaw_fit": yaw_fit(k0), "near_goal": near_goal_summary(k0),
                                 "note": "all flight_20261104 logs before the PT-601 run (includes the contaminated "
                                         "concurrent-run logs; kinematics only)"}

    # C. synthetic dev recordings
    C = {}
    for cond, pat in (("airsim_dyn", "experiments/E2_diagnostics/synthetic_airsim_dyn/trajectories/layouts_{}_airsim_dyn_dev.npz"),
                      ("train", "experiments/E0_baseline/synthetic/trajectories/layouts_{}_train_dev.npz")):
        for scen in ("single", "offset1", "offset2"):
            obs = np.load(REPO_ROOT / pat.format(scen))["obs"]
            d = obs[:, 34] * 20
            m = d < NEAR
            v, w = obs[m, 35] * 3, np.abs(obs[m, 36] * 1.5)
            rp = raw_actions(par, obs[m])
            C[f"{cond}:{scen}"] = {"n": int(m.sum()), "speed_mps": q(v), "abs_yaw_rate": q(w),
                                   "turn_radius_m": q(v / np.maximum(w, 1e-3)), "parent_raw_a0": q(rp[:, 0]),
                                   "pt601_raw_a0": q(raw_actions(pt, obs[m])[:, 0])}
    rep["C_synthetic_dev"] = C

    # sizing: brake needed to command <= 0.75 m/s (a0 = -0.5) near the goal
    near = [b for s in A.values() for k, b in s["bands"].items() if k in ("0.8-1.5m", "1.5-2.5m", "2.5-4.0m")]
    rep["sizing_note"] = ("required extra reduction = PT-601 raw a0 - (-0.5); see per-band pt601_raw_a0 p50/p90 "
                          "in A for single/offset1/offset2")
    assert sha256(ORIGINAL_CHECKPOINT) == before
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(rep, OUT / "dx002_quant.json")

    print("A. AirSim PT-601 logs: raw a0 by goal distance (parent median | PT-601 median / p90), obs speed")
    for scen in ("single", "offset1", "offset2", "gap_wide", "slalom"):
        for b, v in A[scen]["bands"].items():
            print(f"   {scen:<9}{b:<9} n={v['n']:<4} parent {v['parent_raw_a0']['median']:+.2f} | PT-601 "
                  f"{v['pt601_raw_a0']['median']:+.2f} / {v['pt601_raw_a0']['p90']:+.2f}  speed {v['obs_speed_mps']['median']:.2f}"
                  f"  |a1| {v['pt601_abs_raw_a1']['median']:.2f}")
    for lab, kk in (("A PT-601", rep["A_airsim_PT601_with_obs"]), ("B E0", rep["B_airsim_E0_parent"])):
        ng = kk["near_goal"]
        print(f"{lab}: yaw fit {kk['yaw_fit']}  near goal: v {ng['speed_mps'].get('median', float('nan')):.2f} m/s, "
              f"|w| ach {ng['abs_yaw_rate_achieved'].get('median', float('nan')):.2f} vs cmd "
              f"{ng['abs_yaw_rate_cmd'].get('median', float('nan')):.2f} rad/s, radius {ng['turn_radius_m'].get('median', float('nan')):.2f} m, "
              f"dt {ng['dt_s'].get('median', float('nan')):.2f}")
    print("C. synthetic near goal (<4 m): speed / |w| / radius / parent raw a0 / PT-601 raw a0 (medians)")
    for kk, v in C.items():
        print(f"   {kk:<20} n={v['n']:<5} {v['speed_mps']['median']:.2f} / {v['abs_yaw_rate']['median']:.2f} / "
              f"{v['turn_radius_m']['median']:.2f} / {v['parent_raw_a0']['median']:+.2f} / {v['pt601_raw_a0']['median']:+.2f}")


if __name__ == "__main__":
    main()
