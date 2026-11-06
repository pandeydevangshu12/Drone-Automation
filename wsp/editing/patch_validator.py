"""Validate a WSP patch proposal against its parent checkpoint BEFORE anything is written.

Rejects: malformed schema, parent sha256 mismatch, non-actor tensors, wrong index rank/out-of-bounds indices,
old_value not matching the parent (atol 1e-6), non-finite new values, duplicate targets, edit budget exceeded.
"""
from __future__ import annotations

import math

import numpy as np

from wsp.llm.diagnostic_schema import validate as schema_validate

MAX_EDITS = 512             # hard cap per patch
MAX_FRACTION_ACTOR = 0.05   # <= 5% of actor parameters (the MIT RL-repair example changed ~3.5%)
OLD_VALUE_ATOL = 1e-6


def validate_patch(patch: dict, parent_state: dict[str, np.ndarray], parent_sha256: str,
                   actor_param_count: int) -> list[str]:
    errs = schema_validate(patch)
    if errs:
        return errs
    if patch.get("kind") != "patch":
        return ["not a patch document"]
    if patch["parent_checkpoint_sha256"] != parent_sha256:
        errs.append("parent_checkpoint_sha256 does not match the checkpoint being edited")
    edits = patch["edits"]
    if len(edits) > MAX_EDITS:
        errs.append(f"too many edits ({len(edits)} > {MAX_EDITS})")
    if len(edits) > MAX_FRACTION_ACTOR * actor_param_count:
        errs.append(f"edit budget exceeded ({len(edits)} > {MAX_FRACTION_ACTOR:.0%} of {actor_param_count})")
    seen = set()
    for i, e in enumerate(edits):
        name, idx = e["tensor"], tuple(e["index"])
        where = f"edits[{i}] {name}{list(idx)}"
        if name not in parent_state:
            errs.append(f"{where}: tensor not in checkpoint")
            continue
        t = parent_state[name]
        if len(idx) != t.ndim:
            errs.append(f"{where}: index rank {len(idx)} != tensor rank {t.ndim}")
            continue
        if any(not (0 <= j < s) for j, s in zip(idx, t.shape)):
            errs.append(f"{where}: index out of bounds for shape {list(t.shape)}")
            continue
        if (name, idx) in seen:
            errs.append(f"{where}: duplicate target")
        seen.add((name, idx))
        if abs(float(t[idx]) - float(e["old_value"])) > OLD_VALUE_ATOL:
            errs.append(f"{where}: old_value {e['old_value']} != parent value {float(t[idx])}")
        if not math.isfinite(float(e["new_value"])):
            errs.append(f"{where}: new_value is not finite")
    return errs
