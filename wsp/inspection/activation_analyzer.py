"""Actor activation analysis on recorded observations (read-only).

    python -m wsp.inspection.activation_analyzer --model runs/ppo_avoid_dr/final.zip \
        --record experiments/E0_baseline/synthetic/trajectories/layouts_cluster_train_dev.npz \
        --out experiments/E2_activations/cluster_train_dev.json

Input: an .npz with `obs` (T, 39), `episode` (T,) and per-episode `outcome` (as written by
wsp.evaluation.synthetic_eval --record), or a plain `obs` array.

Reports per hidden unit: mean activation, tanh saturation (|h| > 0.95), and the success-vs-failure mean
difference over the LAST k steps of each episode; plus the input-group Jacobian of each action.
Correlation with failure is NOT causation; follow up with controlled interventions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from wsp.common import OBS_GROUPS, load_ppo, sha256, write_json


def actor_forward(policy, obs: torch.Tensor):
    net = policy.mlp_extractor.policy_net
    z1 = net[0](obs); h1 = net[1](z1)
    z2 = net[2](h1); h2 = net[3](z2)
    return h1, h2, policy.action_net(h2)


def group_jacobian(policy, obs: np.ndarray) -> dict:
    x = torch.as_tensor(obs, dtype=torch.float32).requires_grad_(True)
    _, _, a = actor_forward(policy, x)
    out = {}
    for i, name in enumerate(["forward", "yaw"]):
        g, = torch.autograd.grad(a[:, i].sum(), x, retain_graph=True)   # analysis only; weights untouched
        g = g.abs().mean(0).numpy()
        out[name] = {grp: float(g[idx].sum()) for grp, idx in OBS_GROUPS.items()}
        out[name]["per_feature_mean_abs"] = g.tolist()
    return out


def unit_table(h: np.ndarray, mask_fail: np.ndarray | None, top: int = 15) -> dict:
    res = {"mean": h.mean(0).tolist(), "saturation_frac": (np.abs(h) > 0.95).mean(0).tolist(),
           "overall_saturation_frac": float((np.abs(h) > 0.95).mean()),
           "dead_units_std_lt_0.01": [int(i) for i in np.where(h.std(0) < 0.01)[0]]}
    if mask_fail is not None and mask_fail.any() and (~mask_fail).any():
        d = h[mask_fail].mean(0) - h[~mask_fail].mean(0)
        pooled = np.sqrt(0.5 * (h[mask_fail].var(0) + h[~mask_fail].var(0))) + 1e-8
        eff = d / pooled
        order = np.argsort(-np.abs(eff))[:top]
        res["fail_minus_success_top_units"] = [{"unit": int(i), "mean_diff": float(d[i]), "cohens_d": float(eff[i])}
                                               for i in order]
    return res


def analyze(model, data: dict, last_k: int = 10) -> dict:
    obs = np.asarray(data["obs"], np.float32)
    mask_fail = None
    if "episode" in data and "outcome" in data:
        ep = np.asarray(data["episode"])
        outcome = np.asarray(data["outcome"]).astype(str)
        tail = np.zeros(len(obs), bool)
        for e in np.unique(ep):
            idx = np.where(ep == e)[0]
            tail[idx[-last_k:]] = True
        fail_ep = np.isin(ep, np.where(outcome != "success")[0])
        sel = tail
        obs_sel, mask_fail = obs[sel], fail_ep[sel]
    else:
        obs_sel = obs
    with torch.no_grad():
        h1, h2, a = (t.numpy() for t in actor_forward(model.policy, torch.as_tensor(obs_sel)))
    rep = {"n_steps_analyzed": int(len(obs_sel)), "window": f"last {last_k} steps of each episode"
           if mask_fail is not None else "all steps",
           "n_fail_steps": int(mask_fail.sum()) if mask_fail is not None else None,
           "layer1": unit_table(h1, mask_fail), "layer2": unit_table(h2, mask_fail),
           "action_mean": a.mean(0).tolist(), "action_std": a.std(0).tolist(),
           "jacobian_by_input_group": group_jacobian(model.policy, obs_sel[:2000])}
    if mask_fail is not None and mask_fail.any() and (~mask_fail).any():
        rep["action_mean_fail"] = a[mask_fail].mean(0).tolist()
        rep["action_mean_success"] = a[~mask_fail].mean(0).tolist()
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--record", required=True)
    ap.add_argument("--last-k", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = dict(np.load(args.record, allow_pickle=False))
    rep = analyze(load_ppo(args.model), data, args.last_k)
    rep.update(model=args.model, sha256=sha256(args.model), record=args.record,
               caveat="Activation differences are correlational. Verify with controlled interventions.")
    write_json(rep, args.out)
    print(f"steps={rep['n_steps_analyzed']} fail_steps={rep['n_fail_steps']} "
          f"sat L1={rep['layer1']['overall_saturation_frac']:.3f} L2={rep['layer2']['overall_saturation_frac']:.3f}")
    for k in ("forward", "yaw"):
        j = rep["jacobian_by_input_group"][k]
        print(k, {g: round(v, 3) for g, v in j.items() if g != "per_feature_mean_abs"})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
