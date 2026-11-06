"""Compare two SB3 PPO checkpoints tensor by tensor (read-only).

    python -m wsp.inspection.checkpoint_comparator A.zip B.zip [--out diff.json] [--atol 0]
"""
from __future__ import annotations

import argparse

import numpy as np

from wsp.common import load_ppo, sha256, tensor_role, write_json


def state(path: str) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in load_ppo(path).policy.state_dict().items()}


def compare(path_a: str, path_b: str, atol: float = 0.0) -> dict:
    a, b = state(path_a), state(path_b)
    if a.keys() != b.keys():
        raise ValueError(f"tensor names differ: only A={sorted(a.keys() - b.keys())} only B={sorted(b.keys() - a.keys())}")
    rows, changed, total = [], {"actor": 0, "critic": 0, "shared": 0}, {"actor": 0, "critic": 0, "shared": 0}
    for k in a:
        if a[k].shape != b[k].shape:
            raise ValueError(f"shape mismatch for {k}: {a[k].shape} vs {b[k].shape}")
        d = (b[k].astype(np.float64) - a[k].astype(np.float64))
        n_changed = int((np.abs(d) > atol).sum())
        role = tensor_role(k)
        changed[role] += n_changed
        total[role] += d.size
        na = float(np.linalg.norm(a[k]))
        rows.append({"name": k, "role": role, "shape": list(a[k].shape), "numel": int(d.size),
                     "n_changed": n_changed, "pct_changed": 100.0 * n_changed / d.size,
                     "l2_diff": float(np.linalg.norm(d)), "rel_l2_diff": float(np.linalg.norm(d) / na) if na else None,
                     "max_abs_diff": float(np.abs(d).max())})
    summary = {r: {"changed": changed[r], "total": total[r], "pct": 100.0 * changed[r] / total[r] if total[r] else 0.0}
               for r in total}
    return {"a": {"path": path_a, "sha256": sha256(path_a)}, "b": {"path": path_b, "sha256": sha256(path_b)},
            "atol": atol, "summary": summary, "tensors": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = compare(args.a, args.b, args.atol)
    print(f"A {args.a}\nB {args.b}")
    print(f"{'tensor':<38}{'changed':>10}{'%':>8}{'rel_l2':>10}{'max_abs':>10}")
    for r in res["tensors"]:
        rel = f"{r['rel_l2_diff']:.4f}" if r["rel_l2_diff"] is not None else "-"
        print(f"{r['name']:<38}{r['n_changed']:>10}{r['pct_changed']:>8.2f}{rel:>10}{r['max_abs_diff']:>10.4f}")
    print("summary:", {k: f"{v['changed']}/{v['total']} ({v['pct']:.2f}%)" for k, v in res["summary"].items()})
    if args.out:
        write_json(res, args.out)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
