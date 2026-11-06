"""Representative observation sets for E6 (dev seeds only; test3 is never touched here).

Sources: parent rollouts recorded on dev seeds 0..199 (E0 train dynamics, E2 airsim_dyn), all 13 cells each.
Episodes are split by parity: EVEN episodes -> neuron selection (screen), ODD episodes -> circuit validation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wsp.common import REPO_ROOT

SOURCES = {"train": REPO_ROOT / "experiments/E0_baseline/synthetic/trajectories",
           "airsim_dyn": REPO_ROOT / "experiments/E2_diagnostics/synthetic_airsim_dyn/trajectories"}
SPEED_IDX = 35          # obs[35] = forward ground speed / VMAX (3 m/s); verified in avoid_env._obs, stress_test, airsim_like_env
VMAX = 3.0


def load(parity: int, per_file: int = 2500, seed: int = 0) -> dict[str, np.ndarray]:
    """Return {"<cond>:<file stem>": obs} with episodes of the given parity (0 = even, 1 = odd), subsampled."""
    rng = np.random.default_rng(seed)
    out = {}
    for cond, d in SOURCES.items():
        for f in sorted(Path(d).glob(f"*_{cond}_dev.npz")):
            z = np.load(f)
            obs = z["obs"][z["episode"] % 2 == parity]
            if len(obs) > per_file:
                obs = obs[rng.choice(len(obs), per_file, replace=False)]
            out[f"{cond}:{f.stem.replace(f'_{cond}_dev', '')}"] = obs.astype(np.float32)
    return out
