"""Causal / interventional diagnostics on the actor (Phase 2). Checkpoint files are never modified:
interventions are forward hooks on an in-memory model and are removed after each measurement.

    python -m wsp.diagnostics.policy_diagnostics --out experiments/E2_diagnostics/policy_diagnostics.json

Analyses
  1. speed_profile        commanded forward action a0 vs minimum depth (m), per source -- does the policy slow
                          down near obstacles at all?
  2. matched_activation   hidden units that differ between crash and success episodes at the SAME clearance band
                          (1.0-2.5 m), removing the context confound of a last-k-steps comparison
  3. ablation_screen      offline: zero each hidden unit (tanh output) and measure the change of a0 on near-obstacle
                          states vs open-space states -> units that specifically control speed near obstacles
  4. ablation_rollouts    online: for the top screened units, success/collision on dev seeds under airsim_dyn
                          (target) and train dynamics (regression check). Dev seeds only -- not a final claim.
"""
from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
import torch

from wsp.common import load_ppo, sha256, write_json
from wsp.diagnostics.trajectory_analyzer import from_synthetic
from wsp.evaluation.synthetic_eval import make_env, rollout

DEPTH_BINS = [0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.01]
NEAR = (1.0, 2.5)


@contextlib.contextmanager
def ablate(policy, layer: int, units: list[int], value: float | np.ndarray = 0.0):
    """Force tanh outputs of actor layer (1 or 2) units to `value` during forward passes."""
    mod = policy.mlp_extractor.policy_net[1 if layer == 1 else 3]
    idx = torch.as_tensor(units, dtype=torch.long)
    val = torch.as_tensor(value, dtype=torch.float32)

    def hook(_m, _inp, out):
        out = out.clone()
        out[..., idx] = val if val.ndim == 0 else val[idx]
        return out

    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def actor(policy, obs: np.ndarray):
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32)
        net = policy.mlp_extractor.policy_net
        h1 = net[1](net[0](x))
        h2 = net[3](net[2](h1))
        return h1.numpy(), h2.numpy(), policy.action_net(h2).numpy()


def speed_profile(episodes: list[dict]) -> list[dict]:
    md = np.array([s["min_depth"] for e in episodes for s in e["steps"]])
    a0 = np.array([s["a0"] for e in episodes for s in e["steps"]])
    rows = []
    for lo, hi in zip(DEPTH_BINS, DEPTH_BINS[1:]):
        m = (md >= lo) & (md < hi)
        if m.sum():
            rows.append({"depth_bin_m": f"{lo:g}-{hi:g}", "n": int(m.sum()), "a0_mean": float(a0[m].mean()),
                         "v_cmd_mean_mps": float(((a0[m] + 1) / 2 * 3).mean())})
    return rows


def near_states(episodes, outcome_filter=None):
    obs = [s["obs"] for e in episodes for s in e["steps"]
           if NEAR[0] <= s["min_depth"] < NEAR[1] and (outcome_filter is None or outcome_filter(e["outcome"]))]
    return np.asarray(obs, np.float32)


def matched_activation(model, episodes: list[dict], top: int = 12) -> dict:
    fail = near_states(episodes, lambda o: o == "collision")
    succ = near_states(episodes, lambda o: o == "success")
    if len(fail) < 20 or len(succ) < 20:
        return {"skipped": f"too few matched states (fail={len(fail)}, success={len(succ)})"}
    out = {"clearance_band_m": list(NEAR), "n_fail_states": len(fail), "n_success_states": len(succ)}
    hf1, hf2, af = actor(model.policy, fail)
    hs1, hs2, as_ = actor(model.policy, succ)
    out["a0_mean"] = {"crash_episodes": float(af[:, 0].mean()), "success_episodes": float(as_[:, 0].mean())}
    out["a1_abs_mean"] = {"crash_episodes": float(np.abs(af[:, 1]).mean()),
                          "success_episodes": float(np.abs(as_[:, 1]).mean())}
    for name, hf, hs in (("layer1", hf1, hs1), ("layer2", hf2, hs2)):
        d = hf.mean(0) - hs.mean(0)
        sd = np.sqrt(0.5 * (hf.var(0) + hs.var(0))) + 1e-8
        eff = d / sd
        order = np.argsort(-np.abs(eff))[:top]
        out[name] = [{"unit": int(i), "cohens_d": float(eff[i]), "mean_crash": float(hf.mean(0)[i]),
                      "mean_success": float(hs.mean(0)[i])} for i in order]
    return out


def ablation_screen(model, near: np.ndarray, open_: np.ndarray) -> list[dict]:
    rows = []
    _, _, base_n = actor(model.policy, near)
    _, _, base_o = actor(model.policy, open_)
    for layer in (1, 2):
        for u in range(128):
            with ablate(model.policy, layer, [u]):
                _, _, an = actor(model.policy, near)
                _, _, ao = actor(model.policy, open_)
            rows.append({"layer": layer, "unit": u,
                         "d_a0_near": float((np.clip(an[:, 0], -1, 1) - np.clip(base_n[:, 0], -1, 1)).mean()),
                         "d_a0_open": float((np.clip(ao[:, 0], -1, 1) - np.clip(base_o[:, 0], -1, 1)).mean()),
                         "d_absa1_near": float((np.abs(np.clip(an[:, 1], -1, 1)) - np.abs(np.clip(base_n[:, 1], -1, 1))).mean())})
    for r in rows:   # specificity: slows near obstacles while leaving open-space speed alone
        r["near_specific_slowdown"] = -r["d_a0_near"] + min(0.0, r["d_a0_open"])
    return sorted(rows, key=lambda r: -r["near_specific_slowdown"])


def eval_cells(model, cells, episodes):
    res = {}
    for suite, name, cond in cells:
        env = make_env(suite, name, cond)
        outs = [rollout(model, env, s, 1, False)[0]["outcome"] for s in range(episodes)]
        res[f"{cond}:{name}"] = {"success": outs.count("success") / episodes,
                                 "collision": outs.count("collision") / episodes}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--train-rec", default="experiments/E0_baseline/synthetic/trajectories")
    ap.add_argument("--dyn-rec", default="experiments/E2_diagnostics/synthetic_airsim_dyn/trajectories")
    ap.add_argument("--rollout-units", type=int, default=6)
    ap.add_argument("--rollout-episodes", type=int, default=100)
    ap.add_argument("--out", default="experiments/E2_diagnostics/policy_diagnostics.json")
    args = ap.parse_args()
    t0 = time.time()
    before = sha256(args.model)
    model = load_ppo(args.model)

    tr = Path(args.train_rec)
    dy = Path(args.dyn_rec)
    train_eps = sum((from_synthetic(p) for p in sorted(tr.glob("*_train_dev.npz"))), [])
    dyn_eps = sum((from_synthetic(p) for p in sorted(dy.glob("*_airsim_dyn_dev.npz"))), [])
    rep: dict = {"model": args.model, "sha256": before, "seeds": "dev split only",
                 "note": "interventions are runtime forward hooks; no checkpoint was modified"}

    rep["speed_profile"] = {"train_dynamics": speed_profile(train_eps), "airsim_dyn": speed_profile(dyn_eps)}
    print("speed profile (a0 by min depth):")
    for k, rows in rep["speed_profile"].items():
        print(f"  {k:<15}" + " ".join(f"{r['depth_bin_m']}:{r['a0_mean']:+.2f}" for r in rows))

    rep["matched_activation_airsim_dyn"] = matched_activation(model, dyn_eps)
    rep["matched_activation_train"] = matched_activation(model, train_eps)
    for k in ("matched_activation_airsim_dyn", "matched_activation_train"):
        m = rep[k]
        if "a0_mean" in m:
            print(f"{k}: a0 crash {m['a0_mean']['crash_episodes']:+.2f} vs success {m['a0_mean']['success_episodes']:+.2f}; "
                  f"top L2 units {[u['unit'] for u in m['layer2'][:6]]}")

    near = near_states(train_eps + dyn_eps)
    open_ = np.asarray([s["obs"] for e in train_eps for s in e["steps"] if s["min_depth"] >= 6.0], np.float32)
    rng = np.random.default_rng(0)
    near = near[rng.permutation(len(near))[:4000]]
    open_ = open_[rng.permutation(len(open_))[:4000]]
    screen = ablation_screen(model, near, open_)
    rep["ablation_screen"] = {"n_near_states": len(near), "n_open_states": len(open_), "top20": screen[:20],
                              "most_speed_increasing_near": sorted(screen, key=lambda r: -r["d_a0_near"])[:10]}
    print("ablation screen, top near-specific slowdown units:",
          [(f"L{r['layer']}u{r['unit']}", round(r['d_a0_near'], 3), round(r['d_a0_open'], 3)) for r in screen[:6]])

    cells = [("layouts", "cluster", "airsim_dyn"), ("layouts", "cluster_rand", "airsim_dyn"),
             ("layouts", "single", "airsim_dyn"), ("arena", "level4", "airsim_dyn"),
             ("arena", "level4", "train"), ("layouts", "cluster", "train")]
    n = args.rollout_episodes
    rollouts = {"baseline": eval_cells(model, cells, n)}
    for r in screen[:args.rollout_units]:
        with ablate(model.policy, r["layer"], [r["unit"]]):
            rollouts[f"L{r['layer']}u{r['unit']}=0"] = eval_cells(model, cells, n)
        print(f"  rollout L{r['layer']}u{r['unit']}=0 done ({time.time() - t0:.0f}s)", flush=True)
    rep["ablation_rollouts"] = {"episodes_per_cell": n, "results": rollouts}
    print(f"{'intervention':<14}" + "".join(f"{c[2][:6]}:{c[1]:<13}" for c in cells))
    for k, v in rollouts.items():
        print(f"{k:<14}" + "".join(f"{v[f'{c[2]}:{c[1]}']['success']:<20.0%}" for c in cells))

    assert sha256(args.model) == before
    rep["wall_time_s"] = time.time() - t0
    write_json(rep, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
