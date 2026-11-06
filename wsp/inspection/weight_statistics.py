"""LLM-readable weight statistics for a PPO checkpoint (read-only).

    python -m wsp.inspection.weight_statistics --model runs/ppo_avoid_dr/final.zip --out experiments/E1_weights/original

Weight magnitude is NOT evidence of behavioural importance; these numbers are descriptive only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from wsp.common import OBS_GROUPS, load_ppo, sha256, tensor_role, write_json


def describe(a: np.ndarray) -> dict:
    a = a.astype(np.float64).ravel()
    q = np.quantile(a, [0.01, 0.25, 0.5, 0.75, 0.99])
    sd = a.std()
    return {"numel": int(a.size), "mean": a.mean(), "std": sd, "min": a.min(), "max": a.max(),
            "abs_mean": np.abs(a).mean(), "l2": float(np.linalg.norm(a)),
            "q01": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q99": q[4],
            "n_beyond_4std": int((np.abs(a - a.mean()) > 4 * sd).sum()) if sd > 0 else 0,
            "frac_near_zero_1e-3": float((np.abs(a) < 1e-3).mean())}


def top_k(a: np.ndarray, k: int = 10) -> list[dict]:
    idx = np.argsort(-np.abs(a).ravel())[:k]
    return [{"index": list(map(int, np.unravel_index(i, a.shape))), "value": float(a.ravel()[i])} for i in idx]


def statistics(model, path: str) -> dict:
    sd = {k: v.detach().cpu().numpy() for k, v in model.policy.state_dict().items()}
    per_tensor = {k: {"role": tensor_role(k), "shape": list(v.shape), **describe(v), "top10_abs": top_k(v)}
                  for k, v in sd.items()}

    w1 = sd["mlp_extractor.policy_net.0.weight"]          # (128, 39)
    w2 = sd["mlp_extractor.policy_net.2.weight"]          # (128, 128)
    wo = sd["action_net.weight"]                          # (2, 128)
    col_norm = np.linalg.norm(w1, axis=0)                 # per input feature
    input_groups = {g: {"features": idx, "col_l2_mean": float(col_norm[idx].mean()),
                        "col_l2_sum": float(col_norm[idx].sum())} for g, idx in OBS_GROUPS.items()}

    # Linear-path proxy (ignores tanh saturation!): how strongly each input projects to each action through
    # the weight matrices alone. Useful for orientation, not causal attribution.
    linear_path = wo @ w2 @ w1                            # (2, 39)
    out_head = {"action0_forward": {"weight_l2": float(np.linalg.norm(wo[0])), "bias": float(sd["action_net.bias"][0]),
                                    "top_hidden2_units": top_k(wo[0], 10)},
                "action1_yaw": {"weight_l2": float(np.linalg.norm(wo[1])), "bias": float(sd["action_net.bias"][1]),
                                "top_hidden2_units": top_k(wo[1], 10)},
                "cosine_between_action_rows": float(wo[0] @ wo[1] / (np.linalg.norm(wo[0]) * np.linalg.norm(wo[1])))}

    neurons_l1 = [{"unit": i, "in_l2": float(np.linalg.norm(w1[i])), "bias": float(sd["mlp_extractor.policy_net.0.bias"][i]),
                   "dominant_group": max(OBS_GROUPS, key=lambda g: float(np.abs(w1[i, OBS_GROUPS[g]]).sum())),
                   "out_l2": float(np.linalg.norm(w2[:, i]))} for i in range(w1.shape[0])]
    neurons_l2 = [{"unit": j, "in_l2": float(np.linalg.norm(w2[j])), "bias": float(sd["mlp_extractor.policy_net.2.bias"][j]),
                   "to_forward": float(wo[0, j]), "to_yaw": float(wo[1, j])} for j in range(w2.shape[0])]

    # Left/right symmetry of the ray inputs: does yaw respond antisymmetrically to mirrored rays?
    rays = np.array(OBS_GROUPS["rays_right"] + OBS_GROUPS["rays_center"] + OBS_GROUPS["rays_left"])
    lp_yaw_rays = linear_path[1, rays]
    sym = {"yaw_linear_path_rays": lp_yaw_rays.tolist(),
           "antisymmetry_corr": float(np.corrcoef(lp_yaw_rays, -lp_yaw_rays[::-1])[0, 1])}

    return {"checkpoint": str(path), "sha256": sha256(path),
            "caveat": "Descriptive statistics only. Large weights do not imply importance; linear_path ignores tanh.",
            "per_tensor": per_tensor,
            "actor_input_groups": input_groups,
            "actor_input_column_l2": col_norm.tolist(),
            "actor_linear_path_action_x_input": {"forward": linear_path[0].tolist(), "yaw": linear_path[1].tolist()},
            "ray_symmetry": sym,
            "actor_output_head": out_head,
            "actor_layer1_neurons": neurons_l1,
            "actor_layer2_neurons": neurons_l2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--out", default="experiments/E1_weights/original")
    args = ap.parse_args()
    st = statistics(load_ppo(args.model), args.model)
    write_json(st, Path(args.out) / "weight_statistics.json")
    for k, v in st["per_tensor"].items():
        print(f"{k:<38}{v['role']:<8}{str(v['shape']):<12} mean={v['mean']:+.4f} std={v['std']:.4f} "
              f"min={v['min']:+.3f} max={v['max']:+.3f}")
    print("input-group mean column L2:", {g: round(d['col_l2_mean'], 3) for g, d in st['actor_input_groups'].items()})
    print("yaw-ray antisymmetry corr:", round(st["ray_symmetry"]["antisymmetry_corr"], 3))
    print(f"wrote {Path(args.out) / 'weight_statistics.json'}")


if __name__ == "__main__":
    main()
