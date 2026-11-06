"""Apply a validated patch to a COPY of the parent checkpoint and save it as a candidate.

    python -m wsp.editing.weight_editor --patch experiments/E3_wsp/patches/PT-001.json \
        [--parent runs/ppo_avoid_dr/final.zip]

Guarantees (asserted): parent file unchanged; output never inside checkpoints/original; exactly the patched
parameters differ from the parent (verified by re-loading the saved candidate); dtype preserved;
no gradients involved (pure assignment under torch.no_grad).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from wsp.common import REPO_ROOT, load_ppo, sha256, tensor_role, write_json
from wsp.editing.checkpoint_manager import register
from wsp.editing.patch_validator import validate_patch

CANDIDATES = REPO_ROOT / "checkpoints" / "candidates"
PROTECTED = REPO_ROOT / "checkpoints" / "original"


def state_np(model) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in model.policy.state_dict().items()}


def apply_patch(patch: dict, parent: str | Path, out_dir: Path = CANDIDATES) -> dict:
    parent = Path(parent)
    parent_sha = sha256(parent)
    model = load_ppo(parent)
    before = state_np(model)
    actor_params = sum(v.size for k, v in before.items() if tensor_role(k) == "actor")
    errs = validate_patch(patch, before, parent_sha, actor_params)
    if errs:
        raise ValueError("patch rejected:\n  " + "\n  ".join(errs))

    sd = model.policy.state_dict()
    with torch.no_grad():
        for e in patch["edits"]:
            t = sd[e["tensor"]]
            t[tuple(e["index"])] = torch.tensor(e["new_value"], dtype=t.dtype)

    out_dir = Path(out_dir).resolve()
    if PROTECTED.resolve() in [out_dir, *out_dir.parents]:
        raise PermissionError("refusing to write into checkpoints/original")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{patch['id']}.zip"
    if out.exists():
        raise FileExistsError(f"{out} exists; candidates are immutable -- use a new patch id")
    model.save(str(out))
    assert sha256(parent) == parent_sha, "parent checkpoint changed on disk"

    # verify: reload and diff against the parent
    after = state_np(load_ppo(out))
    changed = {(k, tuple(int(i) for i in idx)) for k in before
               for idx in zip(*np.nonzero(before[k] != after[k]))}
    expected = {(e["tensor"], tuple(e["index"])) for e in patch["edits"]
                if float(e["new_value"]) != float(e["old_value"])}
    assert changed == expected, f"unexpected parameter changes: {changed ^ expected}"
    assert all(before[k].dtype == after[k].dtype for k in before)

    log = {"patch_id": patch["id"], "parent": str(parent), "parent_sha256": parent_sha,
           "candidate": str(out), "candidate_sha256": sha256(out), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_changed": len(changed), "actor_params": actor_params,
           "pct_actor_changed": 100.0 * len(changed) / actor_params,
           "diagnostic_id": patch["diagnostic_id"], "hypothesis": patch["hypothesis"],
           "gradient_free": True, "edits": patch["edits"]}
    write_json(log, out.with_suffix(".patchlog.json"))
    register(log)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True)
    ap.add_argument("--parent", default="runs/ppo_avoid_dr/final.zip")
    args = ap.parse_args()
    log = apply_patch(json.load(open(args.patch)), args.parent)
    print(f"{log['patch_id']}: {log['n_changed']} params changed ({log['pct_actor_changed']:.4f}% of actor) "
          f"-> {log['candidate']}")


if __name__ == "__main__":
    main()
