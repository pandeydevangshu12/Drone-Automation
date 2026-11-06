"""AirSim-like vehicle dynamics for the fast synthetic tier (Phase 2).

Parameters were fitted on 2026-11-04 to 9,812 closed-loop steps from the E0 AirSim flight logs
(airsim_results/ppo_flight_logs/flight_20261104*, clean episodes only) -- see docs/phase2_report.md:

    control period     0.2-0.4 s (median 0.31 s), simulated as 2/3/4 substeps of avoid_env.DT = 0.1 s
    yaw rate           first-order lag tau_w = 0.30 s with a ONE-control-step command delay
    velocity           world-frame vector lag toward v_cmd * heading, tau_v = 1.1 s (momentum / sideslip)
    collision envelope 0.75 m from the obstacle surface (AirSim collisions registered at ~0.76-0.81 m)

Observation, action mapping, reward shaping and success radius are unchanged from avoid_env.
Because these parameters were fitted on E0 telemetry, agreement with the E0 AirSim outcomes is partly
in-sample; check generalisation with layouts that were not used for the fit.
"""
from __future__ import annotations

import math

import numpy as np

import avoid_env
from avoid_env import DT, GOAL_R, VMAX, WMAX, wrap

AIRSIM_DYN = dict(tau_w=0.30, yaw_delay_steps=1, tau_v=1.1, drone_r=0.75,
                  substeps=(2, 3, 4), substep_probs=(0.25, 0.5, 0.25), max_control_steps=200)

# v2 (E7): adds a yaw-rate ceiling. AirSim achieves ~1.0-1.2 rad/s for max (1.5 rad/s) commands
# (E0 flight logs, wsp/diagnostics/goal_orbit.py). yaw_cap is chosen by wsp/evaluation/calibrate_dyn2.py
# against E0 AirSim outcomes only; see docs/airsim_dyn_v2.md.
YAW_CAP_V2 = 0.9    # rad/s; argmin of the preset rule (experiments/E7_goal/dyn2_calibration.json), at grid edge
AIRSIM_DYN_V2 = dict(AIRSIM_DYN, yaw_cap=YAW_CAP_V2)


class AirSimDynamicsMixin:
    """Mix in BEFORE a StressEnv/LayoutEnv subclass. Replaces step(); reset() keeps the parent's map."""

    dyn = AIRSIM_DYN

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.vel = np.zeros(2)                       # world-frame velocity (momentum)
        self._yaw_q = [0.0] * self.dyn["yaw_delay_steps"]
        self.ctrl_steps = 0
        return obs, info

    def _collided(self) -> bool:
        r = self.dyn["drone_r"]
        hit = self._min_obstacle_gap() < r
        # arena walls stand in for the Blocks map edge; keep the training wall margin
        hit |= bool((self.pos < avoid_env.DRONE_R).any() or (self.pos > avoid_env.ARENA - avoid_env.DRONE_R).any())
        return bool(hit)

    def step(self, action):
        d = self.dyn
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        v_cmd = (a[0] + 1.0) * 0.5 * VMAX
        self._yaw_q.append(float(a[1]) * WMAX)
        w_cmd = self._yaw_q.pop(0)
        if d.get("yaw_cap") is not None:             # v2 only; absent in AIRSIM_DYN, so v1 is unchanged
            w_cmd = float(np.clip(w_cmd, -d["yaw_cap"], d["yaw_cap"]))
        n_sub = int(self.np_random.choice(d["substeps"], p=d["substep_probs"]))
        kw, kv = DT / (d["tau_w"] + DT), 1.0 - math.exp(-DT / d["tau_v"])
        collided = False
        start = self.pos.copy()
        for _ in range(n_sub):
            self.w += kw * (w_cmd - self.w)
            self.yaw = wrap(self.yaw + self.w * DT)
            heading = np.array([math.cos(self.yaw), math.sin(self.yaw)])
            self.vel = self.vel + kv * (v_cmd * heading - self.vel)
            disp = self.vel * DT
            self.pos = self.pos + disp
            self.path_len += float(np.linalg.norm(disp))
            if self._collided():
                collided = True
                break
        heading = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.v = float(self.vel @ heading)            # forward ground speed -> obs[35]
        self.steps += 1
        self.ctrl_steps += 1

        dist = float(np.linalg.norm(self.goal - self.pos))
        self.rays = self._cast()
        success = dist < GOAL_R and not collided
        reward = (self.prev_dist - dist) - 0.01 - 0.05 * float(np.abs(a - self.prev_a).sum())
        if collided:
            reward -= 10.0
        if success:
            reward += 10.0
        self.prev_dist, self.prev_a = dist, a
        terminated = bool(collided or success)
        truncated = bool(self.ctrl_steps >= d["max_control_steps"] and not terminated)
        self.last_step_disp = float(np.linalg.norm(self.pos - start))
        return self._obs(), float(reward), terminated, truncated, self._info(success, collided)

    def _obs(self):
        o = super()._obs()
        return np.clip(o, -2.0, 2.0).astype(np.float32)
