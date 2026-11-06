"""Build schema-valid patch documents from compact edit specs, filling old_value from the parent.

Used for hypothesis-driven candidates (from a diagnostic) and for random-edit controls.
"""
from __future__ import annotations

import numpy as np

from wsp.common import load_ppo, sha256


def parent_state(parent: str) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in load_ppo(parent).policy.state_dict().items()}


def column_edit(state: dict, unit: int, rows=(0, 1), scale: float = 0.0) -> list[dict]:
    """Scale action_net.weight[row, unit] (scale 0 == silence layer-2 unit `unit` for those action rows)."""
    w = state["action_net.weight"]
    return [{"tensor": "action_net.weight", "index": [int(r), int(unit)], "old_value": float(w[r, unit]),
             "new_value": float(w[r, unit] * scale)} for r in rows]


def make_patch(pid: str, parent: str, diagnostic_id: str, hypothesis: str, rationale: str, edits: list[dict],
               expected_effect: str = "", regression_risks: list[str] | None = None) -> dict:
    return {"kind": "patch", "id": pid, "parent_checkpoint_sha256": sha256(parent), "diagnostic_id": diagnostic_id,
            "hypothesis": hypothesis, "rationale": rationale, "gradient_free": True, "edits": edits,
            "expected_effect": expected_effect, "regression_risks": regression_risks or []}
