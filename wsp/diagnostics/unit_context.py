"""E5a: read-only context analysis of the DX-001 speed units {59, 83, 48, 31} (dev seeds only).

    python -m wsp.diagnostics.unit_context [--episodes 100]

Question: the forward-row edit (PT-201) fixes single-pillar overshoot under airsim_dyn but freezes the drone in
`cluster` under training dynamics (E4: 200/200 timeouts). Do the units' inputs carry a context signal that separates
"fast approach to an obstacle" (edit wanted) from "pushing through clutter" (edit harmful)?

Parts
  1. state sets   approach  = parent, airsim_dyn target cells, 1 m <= min depth < 4 m
                  commit    = parent, train cluster/cluster_rand SUCCESS episodes, 1 m <= min depth < 4 m
                  freeze    = edited policy (PT-201 effect), train cluster, speed < 0.3 m/s
  2. separability AUC of single observation features / derived features: approach vs commit and approach vs freeze
  3. upstream     layer-1 contributions to each unit's pre-activation and grad x input over obs groups
  4. oracle gates RUNTIME-ONLY interventions (forward hooks, no checkpoint written): remove the 4 forward weights'
                  contribution only when a context predicate holds. Tells us whether ANY context-dependent version of
                  the edit escapes the trade-off before we try to realise it as a weight patch. Not a candidate.
"""
from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
import torch

from wsp.common import ORIGINAL_CHECKPOINT, OBS_FEATURES, REPO_ROOT, load_ppo, sha256, write_json
from wsp.diagnostics.policy_diagnostics import actor
from wsp.evaluation.synthetic_eval import CONDITIONS, SPLIT_OFFSET, make_env, rollout

U4 = [59, 83, 48, 31]
OUT = REPO_ROOT / "experiments" / "E5a_context"
DYN_REC = REPO_ROOT / "experiments" / "E2_diagnostics" / "synthetic_airsim_dyn" / "trajectories"
TRAIN_REC = REPO_ROOT / "experiments" / "E0_baseline" / "synthetic" / "trajectories"
TARGETS = ["layouts_single", "layouts_slalom", "layouts_gap_narrow", "arena_level3", "arena_level4"]
GROUPS = ["rays_right", "rays_center", "rays_left", "goal", "ego_motion", "prev_action"]


# ---------- derived features ----------
def derived(obs: np.ndarray) -> dict[str, np.ndarray]:
    rays = obs[:, :32] * 8.0
    return {"speed_mps": obs[:, 35] * 3.0, "min_depth_m": rays.min(1), "center_min_m": rays[:, 11:21].min(1),
            "n_rays_lt2m": (rays < 2.0).sum(1).astype(float), "n_rays_lt3m": (rays < 3.0).sum(1).astype(float),
            "side_min_m": np.minimum(rays[:, :11].min(1), rays[:, 21:].min(1)),
            "goal_dist_m": obs[:, 34] * 20.0, "goal_fwd": obs[:, 32], "prev_a0": obs[:, 37],
            "abs_yaw_rate": np.abs(obs[:, 36])}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) via ranks (ties = 0.5)."""
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort").astype(float)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = sums[inv] / cnt[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


def load_states(npz: Path, outcome: str | None = None, depth=(1.0, 4.0)) -> np.ndarray:
    d = np.load(npz)
    obs, ep, out = d["obs"], d["episode"], d["outcome"].astype(str)
    keep = np.ones(len(obs), bool) if outcome is None else np.isin(ep, np.where(out == outcome)[0])
    md = (obs[:, :32] * 8.0).min(1)
    return obs[keep & (md >= depth[0]) & (md < depth[1])]


# ---------- runtime-only context-gated intervention ----------
@contextlib.contextmanager
def gated_forward_edit(policy, gate):
    """Subtract sum_u W[0,u] h2_u from a0 for states where gate(obs) is True. Hooks only; weights untouched."""
    net, store = policy.mlp_extractor.policy_net, {}
    w0 = policy.action_net.weight[0, U4].detach().clone()
    idx = torch.as_tensor(U4)

    def pre(_m, inp):
        store["obs"] = inp[0].detach().cpu().numpy()

    def post(_m, inp, out):
        g = torch.as_tensor(gate(np.atleast_2d(store["obs"])), dtype=torch.float32)
        out = out.clone()
        out[..., 0] = out[..., 0] - g.reshape(out[..., 0].shape) * (inp[0][..., idx] @ w0)
        return out

    hs = [net.register_forward_pre_hook(pre), policy.action_net.register_forward_hook(post)]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def gates() -> dict:
    f = lambda key, op, thr: (lambda o: op(derived(o)[key], thr))
    return {
        "always (=PT-201)": lambda o: np.ones(len(o), bool),
        "speed>0.5": f("speed_mps", np.greater, 0.5),
        "speed>1.0": f("speed_mps", np.greater, 1.0),
        "speed>1.5": f("speed_mps", np.greater, 1.5),
        "n_rays<2m<=4": f("n_rays_lt2m", np.less_equal, 4),
        "n_rays<3m<=8": f("n_rays_lt3m", np.less_equal, 8),
        "side_min>=2m": f("side_min_m", np.greater_equal, 2.0),
    }


CELLS = [("layouts", "single", "airsim_dyn"), ("layouts", "slalom", "airsim_dyn"), ("arena", "level4", "airsim_dyn"),
         ("layouts", "cluster", "train"), ("layouts", "cluster_rand", "train"), ("arena", "level4", "train")]


def run_cell(model, suite, name, cond, episodes, record=False):
    env = make_env(suite, name, cond)
    outs, obs = [], []
    for i in range(episodes):
        ep, o, _ = rollout(model, env, SPLIT_OFFSET["dev"] + i, CONDITIONS[cond], record)
        outs.append(ep["outcome"])
        obs += o
    return outs, np.asarray(obs, np.float32)


def summary(o: np.ndarray, model) -> dict:
    d = derived(o)
    _, h2, a = actor(model.policy, o)
    w0 = model.policy.action_net.weight[0].detach().numpy()
    s = {k: float(np.median(v)) for k, v in d.items()}
    s["n"] = len(o)
    s["a0_mean"] = float(np.clip(a[:, 0], -1, 1).mean())
    s["fwd_contrib_U4_mean"] = float((h2[:, U4] @ w0[U4]).mean())
    s["fwd_contrib_per_unit"] = {u: float((h2[:, u] * w0[u]).mean()) for u in U4}
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(2)
    before = sha256(ORIGINAL_CHECKPOINT)
    model = load_ppo(str(ORIGINAL_CHECKPOINT))
    pol = model.policy
    rep: dict = {"experiment": "E5a context analysis (read-only, dev seeds 0..%d)" % (args.episodes - 1),
                 "parent_sha256": before, "units": U4,
                 "note": "all interventions are runtime forward hooks; no checkpoint was written"}

    # 1. state sets
    approach = np.concatenate([load_states(DYN_REC / f"{c}_airsim_dyn_dev.npz") for c in TARGETS])
    commit = np.concatenate([load_states(TRAIN_REC / f"layouts_{c}_train_dev.npz", "success")
                             for c in ("cluster", "cluster_rand")])
    with gated_forward_edit(pol, gates()["always (=PT-201)"]):
        frz_out, frz_obs = run_cell(model, "layouts", "cluster", "train", args.episodes, record=True)
    freeze = frz_obs[derived(frz_obs)["speed_mps"] < 0.3]
    rep["edited_train_cluster_outcomes"] = {k: frz_out.count(k) for k in set(frz_out)}
    sets = {"approach": approach, "commit": commit, "freeze": freeze}
    rep["state_sets"] = {k: summary(v, model) for k, v in sets.items()}
    print(f"[1] states: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items())
          + f"; edited train-cluster outcomes {rep['edited_train_cluster_outcomes']}  ({time.time()-t0:.0f}s)")
    for k, s in rep["state_sets"].items():
        print(f"    {k:<9} speed {s['speed_mps']:.2f} m/s  min_depth {s['min_depth_m']:.2f}  side_min {s['side_min_m']:.2f}"
              f"  n<2m {s['n_rays_lt2m']:.0f}  n<3m {s['n_rays_lt3m']:.0f}  a0 {s['a0_mean']:+.2f}"
              f"  U4 fwd contrib {s['fwd_contrib_U4_mean']:+.2f}")

    # 2. separability
    da, dc, dfz = derived(approach), derived(commit), derived(freeze)
    rep["auc"] = {k: {"approach_vs_commit": auc(da[k], dc[k]), "approach_vs_freeze": auc(da[k], dfz[k])} for k in da}
    for i, f in enumerate(OBS_FEATURES):
        rep["auc"][f["name"]] = {"approach_vs_commit": auc(approach[:, i], commit[:, i]),
                                 "approach_vs_freeze": auc(approach[:, i], freeze[:, i])}
    rank = sorted(rep["auc"].items(), key=lambda kv: -abs(kv[1]["approach_vs_commit"] - 0.5))
    print("[2] most separating features (AUC approach vs commit / vs freeze):")
    for k, v in rank[:8]:
        print(f"    {k:<14} {v['approach_vs_commit']:.2f} / {v['approach_vs_freeze']:.2f}")

    # 3. upstream attribution
    W1 = pol.mlp_extractor.policy_net[2].weight.detach().numpy()
    h1a, _, _ = actor(pol, approach)
    h1c, _, _ = actor(pol, commit)
    up = {}
    for u in U4:
        ca, cc = (h1a * W1[u]).mean(0), (h1c * W1[u]).mean(0)
        diff = ca - cc
        top = np.argsort(-np.abs(diff))[:5]
        up[u] = {"z_mean_approach": float(ca.sum() + pol.mlp_extractor.policy_net[2].bias[u].item()),
                 "z_mean_commit": float(cc.sum() + pol.mlp_extractor.policy_net[2].bias[u].item()),
                 "top_layer1_diff": [{"l1_unit": int(k), "contrib_approach": float(ca[k]), "contrib_commit": float(cc[k])}
                                     for k in top]}
        ga = {}
        for name, o in (("approach", approach), ("commit", commit)):
            x = torch.tensor(o, dtype=torch.float32, requires_grad=True)
            net = pol.mlp_extractor.policy_net
            z = net[2](net[1](net[0](x)))[:, u].sum()
            g, = torch.autograd.grad(z, x)
            gi = (g * x).detach().numpy()
            ga[name] = {grp: float(gi[:, [f["index"] for f in OBS_FEATURES if f["group"] == grp]].sum(1).mean())
                        for grp in GROUPS}
        up[u]["grad_x_input_by_group"] = ga
    rep["upstream"] = up
    print("[3] unit pre-activation z (approach vs commit) and grad x input by group (approach | commit):")
    for u, v in up.items():
        print(f"    u{u}: z {v['z_mean_approach']:+.2f} vs {v['z_mean_commit']:+.2f}  "
              + " ".join(f"{g[:8]}:{v['grad_x_input_by_group']['approach'][g]:+.2f}|{v['grad_x_input_by_group']['commit'][g]:+.2f}"
                         for g in GROUPS))

    # 4. oracle gated interventions
    res = {"parent": {}}
    for suite, name, cond in CELLS:
        o, _ = run_cell(model, suite, name, cond, args.episodes)
        res["parent"][f"{cond}:{name}"] = o.count("success") / args.episodes
    for gname, g in gates().items():
        res[gname] = {}
        with gated_forward_edit(pol, g):
            for suite, name, cond in CELLS:
                o, _ = run_cell(model, suite, name, cond, args.episodes)
                res[gname][f"{cond}:{name}"] = o.count("success") / args.episodes
        print(f"    gate {gname} done ({time.time()-t0:.0f}s)", flush=True)
    rep["oracle_gates"] = {"episodes_per_cell": args.episodes, "success": res,
                           "caveat": "runtime-only; thresholds chosen a priori, not tuned; dev seeds; NOT a candidate"}
    print("[4] oracle gated edit, success rate (dev seeds):")
    keys = list(res["parent"])
    print(f"    {'gate':<18}" + "".join(f"{k.replace('airsim_dyn', 'dyn'):>20}" for k in keys))
    for g, v in res.items():
        print(f"    {g:<18}" + "".join(f"{v[k]:>20.0%}" for k in keys))

    assert sha256(ORIGINAL_CHECKPOINT) == before
    rep["wall_time_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(rep, OUT / "e5a_report.json")
    print("wrote", OUT / "e5a_report.json")


if __name__ == "__main__":
    main()
