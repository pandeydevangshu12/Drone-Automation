"""Experimental obstacle-safety supervisor.

The supervisor proposes a safer action but never sends commands itself. In the
initial shadow-mode integration, AirSim continues to receive the original PPO
action unchanged.
"""
from dataclasses import dataclass

import numpy as np

from avoid_env import VMAX


@dataclass(frozen=True)
class SafetyDecision:
    original_action: np.ndarray
    supervised_action: np.ndarray
    intervention: bool
    trigger: str
    minimum_forward_depth: float
    supervised_forward_speed: float


class ObstacleSafetySupervisor:
    def __init__(self, safety_distance=2.0, emergency_distance=0.8,
                 corridor_start=0, corridor_end=26, max_forward_speed=VMAX):
        if not (0.0 < emergency_distance < safety_distance):
            raise ValueError("require 0 < emergency_distance < safety_distance")
        if not (0 <= corridor_start < corridor_end <= 32):
            raise ValueError("depth corridor must be within 32 rays")
        if max_forward_speed <= 0:
            raise ValueError("max_forward_speed must be positive")
        self.safety_distance = float(safety_distance)
        self.emergency_distance = float(emergency_distance)
        self.corridor_start = int(corridor_start)
        self.corridor_end = int(corridor_end)
        self.max_forward_speed = float(max_forward_speed)

    def propose(self, action, depth_rays):
        original = np.asarray(action, dtype=np.float32).reshape(-1)
        if original.shape != (2,) or not np.isfinite(original).all():
            raise ValueError("action must be a finite vector with shape (2,)")
        original = np.clip(original, -1.0, 1.0)
        rays = np.asarray(depth_rays, dtype=np.float32).reshape(-1)
        if rays.shape != (32,) or not np.isfinite(rays).all():
            raise ValueError("depth_rays must be a finite vector with shape (32,)")
        corridor = rays[self.corridor_start:self.corridor_end]
        minimum = float(corridor.min())
        supervised = original.copy()
        trigger = "none"
        if minimum < self.safety_distance:
            if minimum <= self.emergency_distance:
                safe_speed = 0.0
                trigger = "emergency_forward_stop"
            else:
                ratio = ((minimum - self.emergency_distance) /
                         (self.safety_distance - self.emergency_distance))
                safe_speed = self.max_forward_speed * float(np.clip(ratio, 0.0, 1.0))
                trigger = "forward_speed_limit"
            safe_a0 = 2.0 * safe_speed / self.max_forward_speed - 1.0
            supervised[0] = min(float(original[0]), safe_a0)
        return SafetyDecision(
            original_action=original,
            supervised_action=supervised,
            intervention=bool(not np.allclose(original, supervised)),
            trigger=trigger,
            minimum_forward_depth=minimum,
            supervised_forward_speed=(float(supervised[0]) + 1.0) * 0.5 * self.max_forward_speed,
        )
