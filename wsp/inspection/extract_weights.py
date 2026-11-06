"""Extract weights + architecture metadata from an SB3 PPO checkpoint (read-only).

    python -m wsp.inspection.extract_weights --model runs/ppo_avoid_dr/final.zip --out experiments/E1_weights/original

Writes:
    weights.npz               every policy tensor, keyed by state_dict name
    architecture_report.json  layers, activations, action distribution, roles (actor/critic), obs/action semantics
and verifies that the exported tensors reproduce the checkpoint's deterministic actions bit-exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from wsp.common import (ACTIONS, OBS_FEATURES, OBS_GROUPS, load_ppo, sha256, tensor_role, write_json)


def architecture_report(model, path: str) -> dict:
    pol = model.policy
    sd = pol.state_dict()
    tensors = []
    for name, t in sd.items():
        tensors.append({"name": name, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                        "numel": int(t.numel()), "role": tensor_role(name)})
    count = lambda role: int(sum(x["numel"] for x in tensors if x["role"] == role))

    def seq(module) -> list[dict]:
        out = []
        for i, m in enumerate(module):
            d = {"index": i, "type": type(m).__name__}
            if isinstance(m, torch.nn.Linear):
                d.update(in_features=m.in_features, out_features=m.out_features, bias=m.bias is not None)
            out.append(d)
        return out

    return {
        "checkpoint": str(path),
        "sha256": sha256(path),
        "framework": "stable-baselines3",
        "algorithm": type(model).__name__,
        "policy_class": type(pol).__name__,
        "num_timesteps": int(model.num_timesteps),
        "observation_space": {"type": type(model.observation_space).__name__,
                              "shape": list(model.observation_space.shape),
                              "low": float(model.observation_space.low.min()),
                              "high": float(model.observation_space.high.max())},
        "action_space": {"type": type(model.action_space).__name__, "shape": list(model.action_space.shape),
                         "low": model.action_space.low.tolist(), "high": model.action_space.high.tolist()},
        "features_extractor": type(pol.features_extractor).__name__,
        "features_extractor_params": int(sum(p.numel() for p in pol.features_extractor.parameters())),
        "share_features_extractor": bool(pol.share_features_extractor),
        "shared_learned_layers": False,  # FlattenExtractor has no parameters; actor/critic trunks are separate
        "actor": {"trunk": seq(pol.mlp_extractor.policy_net),
                  "head": {"name": "action_net", "in": pol.action_net.in_features, "out": pol.action_net.out_features}},
        "critic": {"trunk": seq(pol.mlp_extractor.value_net),
                   "head": {"name": "value_net", "in": pol.value_net.in_features, "out": pol.value_net.out_features}},
        "action_distribution": {
            "type": type(pol.action_dist).__name__,
            "use_sde": bool(model.use_sde),
            "squash_output": bool(pol.squash_output),
            "log_std": pol.log_std.detach().cpu().numpy().tolist(),
            "std": pol.log_std.detach().exp().cpu().numpy().tolist(),
            "state_dependent_std": False,
            "deterministic_action": "mean = action_net(actor_trunk(obs)); env clips to [-1, 1]",
        },
        "ortho_init": bool(pol.ortho_init),
        "observation_normalization": "none in the model (no VecNormalize); fixed scaling inside env _obs()",
        "hyperparameters": {"learning_rate": float(model.learning_rate) if not callable(model.learning_rate) else "schedule",
                            "gamma": model.gamma, "gae_lambda": model.gae_lambda, "ent_coef": model.ent_coef,
                            "vf_coef": model.vf_coef, "n_steps": model.n_steps, "batch_size": model.batch_size,
                            "n_epochs": model.n_epochs},
        "parameter_counts": {"total": count("actor") + count("critic") + count("shared"),
                             "actor": count("actor"), "critic": count("critic"), "shared": count("shared")},
        "tensors": tensors,
        "observation_features": OBS_FEATURES,
        "observation_groups": OBS_GROUPS,
        "actions": ACTIONS,
    }


def export(model, out: Path) -> Path:
    sd = model.policy.state_dict()
    path = out / "weights.npz"
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in sd.items()})
    return path


def verify_roundtrip(path: str, npz_path: Path, n: int = 1000, seed: int = 0) -> dict:
    """Load a second copy, scramble it, restore from npz, and check deterministic actions match bit-exactly."""
    ref, fresh = load_ppo(path), load_ppo(path)
    with torch.no_grad():
        for p in fresh.policy.parameters():
            p.zero_()
    data = np.load(npz_path)
    fresh.policy.load_state_dict({k: torch.as_tensor(data[k]) for k in data.files})
    obs = np.random.default_rng(seed).uniform(-1, 1, size=(n, 39)).astype(np.float32)
    a_ref, _ = ref.predict(obs, deterministic=True)
    a_new, _ = fresh.predict(obs, deterministic=True)
    return {"samples": n, "bit_identical": bool(np.array_equal(a_ref, a_new)),
            "max_abs_diff": float(np.abs(a_ref - a_new).max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--out", default="experiments/E1_weights/original")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    before = sha256(args.model)
    model = load_ppo(args.model)
    rep = architecture_report(model, args.model)
    npz = export(model, out)
    rep["export"] = {"weights_npz": str(npz), "roundtrip": verify_roundtrip(args.model, npz)}
    assert sha256(args.model) == before, "checkpoint changed on disk during extraction"
    write_json(rep, out / "architecture_report.json")
    pc = rep["parameter_counts"]
    print(f"{rep['algorithm']} {rep['observation_space']['shape']}->{rep['action_space']['shape']}  "
          f"params total={pc['total']} actor={pc['actor']} critic={pc['critic']}")
    print(f"roundtrip: {rep['export']['roundtrip']}")
    print(f"wrote {out / 'architecture_report.json'} and {npz}")


if __name__ == "__main__":
    main()
