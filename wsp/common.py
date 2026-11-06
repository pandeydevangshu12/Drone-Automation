"""Shared helpers for the WSP tooling: repo paths, observation/action semantics, checkpoint loading.

Semantics below are transcribed from avoid_env.AvoidEnv._obs / step and airsim_env.AirSimEnv.step
(verified during the Phase 0 audit). Do not edit them to suit an experiment.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # existing modules (avoid_env, stress_test, ...) live at the repo root
    sys.path.insert(0, str(REPO_ROOT))

ORIGINAL_CHECKPOINT = REPO_ROOT / "runs" / "ppo_avoid_dr" / "final.zip"
ORIGINAL_SHA256 = "844eb30af0ac8b0585860eb9c86a5228ec5078fc20f973f8d6547e94a06df9b9"

N_RAYS = 32
OBS_FEATURES: list[dict[str, Any]] = (
    [{"index": i, "name": f"ray_{i:02d}", "group": "rays_right" if i < 11 else "rays_center" if i < 21 else "rays_left",
      "meaning": f"depth ray {i} (0 = right-most, 31 = left-most) / 8 m, range [0, 1]"} for i in range(N_RAYS)]
    + [
        {"index": 32, "name": "goal_fwd", "group": "goal", "meaning": "goal direction, body-forward unit component"},
        {"index": 33, "name": "goal_left", "group": "goal", "meaning": "goal direction, body-left unit component"},
        {"index": 34, "name": "goal_dist", "group": "goal", "meaning": "goal distance / 20 m, capped at 1.5"},
        {"index": 35, "name": "speed_fwd", "group": "ego_motion", "meaning": "forward (ground) speed / 3 m/s"},
        {"index": 36, "name": "yaw_rate", "group": "ego_motion", "meaning": "yaw rate (left +) / 1.5 rad/s"},
        {"index": 37, "name": "prev_a0", "group": "prev_action", "meaning": "previous action[0]"},
        {"index": 38, "name": "prev_a1", "group": "prev_action", "meaning": "previous action[1]"},
    ]
)
OBS_GROUPS: dict[str, list[int]] = {}
for _f in OBS_FEATURES:
    OBS_GROUPS.setdefault(_f["group"], []).append(_f["index"])

ACTIONS = [
    {"index": 0, "name": "forward_speed",
     "mapping": "clip to [-1,1]; v_cmd = (a0 + 1) / 2 * 3.0 m/s  (no reverse; a0=-1 -> hover in place)"},
    {"index": 1, "name": "yaw_rate",
     "mapping": "clip to [-1,1]; w_cmd = a1 * 1.5 rad/s, left/CCW positive. AirSim sends -a1*WMAX deg/s "
                "(clockwise positive) via moveByVelocityZBodyFrameAsync at fixed z = -2 m"},
]


def sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ppo(path: str | os.PathLike):
    """Load an SB3 PPO checkpoint on CPU (read-only; never saves)."""
    from stable_baselines3 import PPO
    return PPO.load(str(path), device="cpu")


def tensor_role(name: str) -> str:
    if name.startswith("mlp_extractor.policy_net") or name.startswith("action_net") or name == "log_std":
        return "actor"
    if name.startswith("mlp_extractor.value_net") or name.startswith("value_net"):
        return "critic"
    return "shared"


def write_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
