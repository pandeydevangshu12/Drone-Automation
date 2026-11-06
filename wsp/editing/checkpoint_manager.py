"""Candidate registry. Status changes only through `set_status`, which is called by the evaluation gate code,
never by the LLM. Accepted candidates are COPIED to checkpoints/accepted/ (candidates stay immutable)."""
from __future__ import annotations

import json
import shutil
import time

from wsp.common import REPO_ROOT, sha256

REGISTRY = REPO_ROOT / "experiments" / "E3_wsp" / "registry.json"
ACCEPTED = REPO_ROOT / "checkpoints" / "accepted"


def _load() -> dict:
    return json.load(open(REGISTRY)) if REGISTRY.exists() else {"candidates": {}}


def _save(reg: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    json.dump(reg, open(REGISTRY, "w"), indent=2)


def register(log: dict) -> None:
    reg = _load()
    reg["candidates"][log["patch_id"]] = {
        "candidate": log["candidate"], "candidate_sha256": log["candidate_sha256"], "parent_sha256": log["parent_sha256"],
        "n_changed": log["n_changed"], "diagnostic_id": log["diagnostic_id"], "status": "candidate",
        "history": [{"t": log["created"], "status": "candidate"}]}
    _save(reg)


def set_status(patch_id: str, status: str, reason: str) -> None:
    assert status in {"candidate", "rejected", "passed_synthetic_gate", "accepted"}
    reg = _load()
    c = reg["candidates"][patch_id]
    if status == "accepted":
        assert sha256(c["candidate"]) == c["candidate_sha256"], "candidate file changed since creation"
        ACCEPTED.mkdir(parents=True, exist_ok=True)
        shutil.copy2(c["candidate"], ACCEPTED / f"{patch_id}.zip")
    c["status"] = status
    c["history"].append({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "status": status, "reason": reason})
    _save(reg)
