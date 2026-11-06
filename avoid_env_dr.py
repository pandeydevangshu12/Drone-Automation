"""
Domain-randomized AvoidEnv for retraining.

Same observation (39 values) and action (2 values) interface as avoid_env.AvoidEnv, so test_model.py,
plot_paths.py, stress_test.py and any deployment code keep working. Put this file next to avoid_env.py.

What changes compared with AvoidEnv (each episode samples its own disturbances):
  - flight-controller lag tau              0.15 - 0.8 s      (original: fixed 0.3)
  - action delay                           0 - 3 control steps
  - wind drift (constant) + gusts          0 - 1.0 m/s, gusts up to 0.3 m/s
  - depth noise                            2 - 15 %
  - ray dropouts                           2 - 15 %, half the episodes read 0 m, half read max range
  - sensor range                           4 - 8 m; a ray with no return is reported as MAX_RANGE (8 m)
  - camera frame rate                      10 -> 2.5 FPS (a new depth frame arrives on average every 1-4 control
                                           steps, randomly); between frames the policy sees the OLD rays
  - camera latency                         0 - 3 control steps (0 - 0.3 s) between the world and the frame the
                                           policy receives
  - collision radius                       0.5 m (original 0.3) -> wider clearance
  - proximity penalty starts 2.0 m from the collision radius (original 1.5 m)
Each disturbance is switched on independently (p = 0.6) in 80 % of episodes; 20 % of episodes are clean.
Disturbance strength is ramped with the curriculum level (40 % of full range at level 0 -> 100 % at level 4),
so early learning is not swamped.

Velocity observation (index 35): forward component of GROUND speed / VMAX. That is what a state estimator
(GPS/optical flow/VIO) would give you on the real drone, and it lets wind show up in the observation.

Only the depth rays are stale: goal bearing, speed and previous action come from the (fast) onboard estimator.
The action delay uses the policy's own commanded actions in the 'previous action' observation (indices 37-38),
exactly what a real deployment would feed back.
"""
import math
from collections import deque

import numpy as np

import avoid_env
from avoid_env import (AvoidEnv, DT, VMAX, WMAX, GOAL_R, MAX_RANGE, MAX_STEPS, TAU, wrap)

DRONE_R_DR = 0.5      # collision radius used for training and success/collision accounting
PROX_ZONE = 2.0       # m of clearance (beyond the collision radius) where the proximity penalty applies

DR_RANGES = dict(
    depth_noise=(0.02, 0.15),
    dropout=(0.02, 0.15),
    tau=(0.15, 0.8),
    delay=(1, 3),           # integer steps, sampled uniformly from this inclusive range
    wind=(0.0, 1.0),
    gust=(0.0, 0.3),
    sensor_range=(MAX_RANGE, 4.0),   # (clean value, hardest value)
    ray_hold=(1, 4),        # mean control steps between new camera frames (1 = every step = 10 FPS)
    ray_delay=(0, 3),       # control steps of camera latency
)


def clean_params():
    return dict(depth_noise=0.02, dropout=0.02, tau=TAU, delay=0, wind=0.0, gust=0.0,
                sensor_range=MAX_RANGE, drop_zero=False, ray_hold=1, ray_delay=0)


class AvoidEnvDR(AvoidEnv):
    def __init__(self, level=0, auto_curriculum=True, promote_at=0.8, window=50,
                 dr=True, ramp=True, clean_prob=0.2, on_prob=0.6, drone_r=DRONE_R_DR):
        super().__init__(level=level, auto_curriculum=auto_curriculum, noise=False,
                         promote_at=promote_at, window=window)
        self.dr, self.ramp, self.clean_prob, self.on_prob = dr, ramp, clean_prob, on_prob
        self.drone_r = drone_r
        self.p = clean_params()
        self._wind = np.zeros(2)
        self._abuf = []
        self._clean_min = MAX_RANGE
        self.gv_fwd = 0.0
        self._hist = None       # recent fresh depth frames (for camera latency)
        self._fresh = None      # most recent fresh frame (for tests)

    # ------------------------------------------------------------ disturbances
    def _sample_disturbances(self):
        rng = self.np_random
        p = clean_params()
        if self.dr and rng.random() >= self.clean_prob:
            s = (0.4 + 0.15 * self.level) if self.ramp else 1.0
            s = min(s, 1.0)

            def on():
                return rng.random() < self.on_prob

            def draw(lo, hi):
                return lo + (hi - lo) * s * rng.random()

            if on():
                p["depth_noise"] = draw(*DR_RANGES["depth_noise"])
            if on():
                p["dropout"] = draw(*DR_RANGES["dropout"])
            p["drop_zero"] = bool(rng.random() < 0.5)
            if on():
                p["tau"] = draw(*DR_RANGES["tau"])
            if on():
                lo, hi = DR_RANGES["delay"]
                p["delay"] = int(rng.integers(lo, max(lo, int(round(lo + (hi - lo) * s))) + 1))
            if on():
                p["wind"] = draw(*DR_RANGES["wind"])
            if on():
                p["gust"] = draw(*DR_RANGES["gust"])
            if on():
                p["sensor_range"] = draw(*DR_RANGES["sensor_range"])
            if on():
                hold_max = 1 + int(round((DR_RANGES["ray_hold"][1] - 1) * s))
                p["ray_hold"] = int(rng.integers(1, hold_max + 1))
            if on():
                delay_max = int(round(DR_RANGES["ray_delay"][1] * s))
                p["ray_delay"] = int(rng.integers(0, delay_max + 1))
        self.p = p
        ang = rng.uniform(0, 2 * math.pi)
        self._wind = p["wind"] * np.array([math.cos(ang), math.sin(ang)])
        self._abuf = [np.zeros(2, dtype=np.float32) for _ in range(p["delay"])]

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        self._hist = None
        super().reset(seed=seed, options=options)       # layout first -> same maps per seed
        self._sample_disturbances()
        self.gv_fwd = 0.0
        self._hist = None                               # start the camera fresh for this episode
        self.rays = self._cast()
        return self._obs(), self._info(False, False)

    # ------------------------------------------------------------------- step
    def step(self, action):
        p = self.p
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        a_applied = a
        if p["delay"]:
            self._abuf.append(a)
            a_applied = self._abuf.pop(0)

        v_cmd = (a_applied[0] + 1.0) * 0.5 * VMAX
        w_cmd = a_applied[1] * WMAX
        k = DT / (p["tau"] + DT)
        self.v += k * (v_cmd - self.v)
        self.w += k * (w_cmd - self.w)
        self.yaw = wrap(self.yaw + self.w * DT)

        heading = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        drift = self._wind + p["gust"] * self.np_random.standard_normal(2)
        disp = self.v * DT * heading + drift * DT
        self.pos = self.pos + disp
        self.gv_fwd = float(disp @ heading) / DT
        self.path_len += float(np.linalg.norm(disp))
        self.steps += 1

        dist = float(np.linalg.norm(self.goal - self.pos))
        self.rays = self._cast()

        collided = self._min_obstacle_gap() < self.drone_r
        collided |= (self.pos < self.drone_r).any() or (self.pos > avoid_env.ARENA - self.drone_r).any()
        success = dist < GOAL_R and not collided

        reward = (self.prev_dist - dist)
        reward -= 0.01
        reward -= 0.05 * float(np.abs(a - self.prev_a).sum())
        clear = self._clean_min - self.drone_r           # true clearance (not the noisy reading)
        if clear < PROX_ZONE:
            reward -= 0.2 * (1.0 - max(clear, 0.0) / PROX_ZONE)
        if collided:
            reward -= 10.0
        if success:
            reward += 10.0

        self.prev_dist = dist
        self.prev_a = a
        terminated = bool(collided or success)
        truncated = bool(self.steps >= MAX_STEPS and not terminated)
        info = self._info(success, collided)
        if terminated or truncated:
            self._update_curriculum(success)
        return self._obs(), float(reward), terminated, truncated, info

    # ---------------------------------------------------------------- sensing
    def _cast(self):
        clean = super()._cast().astype(np.float64)       # noise=False in parent -> clean, clipped to 8 m
        self._clean_min = float(clean.min())
        p, rng = self.p, self.np_random
        depth = clean
        if p["depth_noise"]:
            depth = depth * (1.0 + p["depth_noise"] * rng.standard_normal(len(depth)))
        depth = np.where(depth >= p["sensor_range"], MAX_RANGE, depth)   # no return -> 'far'
        if p["dropout"]:
            drop = rng.random(len(depth)) < p["dropout"]
            depth = np.where(drop, 0.0 if p["drop_zero"] else MAX_RANGE, depth)
        fresh = np.clip(depth, 0.0, MAX_RANGE).astype(np.float32)
        self._fresh = fresh

        # camera timing: a new frame arrives with prob 1/hold per step and shows the world as it was
        # 'ray_delay' steps ago; otherwise the policy keeps seeing the previous frame.
        delay, hold = int(p["ray_delay"]), max(int(p["ray_hold"]), 1)
        if self._hist is None:
            self._hist = deque([fresh] * (delay + 1), maxlen=delay + 1)
            self._held = fresh
        else:
            self._hist.append(fresh)
            if hold == 1 or rng.random() < 1.0 / hold:
                self._held = self._hist[0]
        return self._held

    def _obs(self):
        o = super()._obs()
        o[35] = np.float32(np.clip(self.gv_fwd / VMAX, -2.0, 2.0))
        return o