"""
Phase A environment: goal-seeking obstacle avoidance for a drone.

- 2D world at constant altitude (a "2.5D" simplification), 20 x 20 m arena
- Random circular obstacles (pillars/trees) whose count grows with a curriculum level
- Observation: a row of raycast depth readings (stand-in for a depth image row),
  goal direction/distance in the body frame, own velocity, previous action
- Action: [forward speed command, yaw rate command] in [-1, 1]
  (this is the same interface a real flight controller would accept as a velocity setpoint)
- First-order lag on velocity/yaw rate imitates the flight controller's response
"""
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---- constants shared with evaluate.py / deployment ----
ARENA = 20.0          # metres, square arena [0, ARENA]^2
DT = 0.1              # control step -> 10 Hz
VMAX = 3.0            # m/s forward speed limit
WMAX = 1.5            # rad/s yaw rate limit
TAU = 0.3             # s, lag of the "flight controller"
DRONE_R = 0.3         # m, collision radius
GOAL_R = 0.8          # m, success radius
N_RAYS = 32           # depth samples across the field of view
FOV = math.radians(66)  # ESP32-CAM OV2640 is roughly 65 deg; change if you use another sensor
MAX_RANGE = 8.0       # m, depth clipped to this
MAX_STEPS = 400       # 40 s episode limit

# (min, max) number of obstacles per curriculum level
LEVELS = [(0, 0), (1, 2), (3, 5), (6, 9), (10, 14)]
OBS_DIM = N_RAYS + 7


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class AvoidEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, level=0, auto_curriculum=True, noise=True, promote_at=0.8, window=50):
        super().__init__()
        self.level = level
        self.auto_curriculum = auto_curriculum
        self.noise = noise
        self.promote_at = promote_at
        self.window = window
        self._recent = []  # recent episode outcomes at the current level

        self.observation_space = spaces.Box(-2.0, 2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.ray_angles = np.linspace(-FOV / 2, FOV / 2, N_RAYS)

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "level" in options:
            self.level = options["level"]
        lo, hi = LEVELS[self.level]
        rng = self.np_random

        for _ in range(200):
            n = int(rng.integers(lo, hi + 1))
            centers = rng.uniform(1.0, ARENA - 1.0, size=(n, 2))
            radii = rng.uniform(0.5, 1.2, size=n)
            start = rng.uniform(2.0, ARENA - 2.0, size=2)
            goal = rng.uniform(2.0, ARENA - 2.0, size=2)
            if np.linalg.norm(goal - start) < 6.0:
                continue
            if n > 0:
                ds = np.linalg.norm(centers - start, axis=1) - radii
                dg = np.linalg.norm(centers - goal, axis=1) - radii
                if (ds < 1.5).any() or (dg < 1.5).any():
                    continue
            break
        else:  # extremely unlikely fallback
            centers, radii = np.zeros((0, 2)), np.zeros(0)

        self.centers, self.radii = centers, radii
        self.pos, self.goal = start.copy(), goal.copy()
        self.yaw = float(rng.uniform(-math.pi, math.pi))
        self.v = 0.0
        self.w = 0.0
        self.prev_a = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.prev_dist = float(np.linalg.norm(self.goal - self.pos))
        self.path_len = 0.0
        self.start_dist = self.prev_dist
        self.rays = self._cast()
        return self._obs(), self._info(False, False)

    # ------------------------------------------------------------------- step
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        v_cmd = (a[0] + 1.0) * 0.5 * VMAX
        w_cmd = a[1] * WMAX
        k = DT / (TAU + DT)
        self.v += k * (v_cmd - self.v)
        self.w += k * (w_cmd - self.w)
        self.yaw = wrap(self.yaw + self.w * DT)
        move = self.v * DT
        self.pos = self.pos + move * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.path_len += move
        self.steps += 1

        dist = float(np.linalg.norm(self.goal - self.pos))
        self.rays = self._cast()

        # collision: obstacle surface or arena wall
        collided = self._min_obstacle_gap() < DRONE_R
        collided |= (self.pos < DRONE_R).any() or (self.pos > ARENA - DRONE_R).any()
        success = dist < GOAL_R and not collided

        # reward
        reward = (self.prev_dist - dist)                       # progress toward goal
        reward -= 0.01                                         # time cost
        reward -= 0.05 * float(np.abs(a - self.prev_a).sum())  # smoothness
        clear = float(self.rays.min()) - DRONE_R
        if clear < 1.5:
            reward -= 0.2 * (1.0 - max(clear, 0.0) / 1.5)      # proximity penalty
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

    # ---------------------------------------------------------------- helpers
    def _obs(self):
        rel = self.goal - self.pos
        d = float(np.linalg.norm(rel)) + 1e-6
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        bx, by = c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1]
        extra = np.array(
            [bx / d, by / d, min(d / 20.0, 1.5), self.v / VMAX, self.w / WMAX,
             self.prev_a[0], self.prev_a[1]], dtype=np.float32)
        return np.concatenate([self.rays / MAX_RANGE, extra]).astype(np.float32)

    def _info(self, success, collided):
        return {"success": float(success), "collision": float(collided), "level": float(self.level),
                "path_ratio": self.path_len / max(self.start_dist, 1e-6)}

    def _min_obstacle_gap(self):
        if len(self.radii) == 0:
            return 1e9
        return float((np.linalg.norm(self.centers - self.pos, axis=1) - self.radii).min())

    def _cast(self):
        """Raycast depth: distance to nearest obstacle or wall along each ray, clipped to MAX_RANGE."""
        ang = self.ray_angles + self.yaw
        dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)  # (N, 2)
        o = self.pos
        t = np.full(N_RAYS, np.inf)

        # arena walls
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(dirs[:, 0] > 1e-9, (ARENA - o[0]) / dirs[:, 0],
                          np.where(dirs[:, 0] < -1e-9, -o[0] / dirs[:, 0], np.inf))
            ty = np.where(dirs[:, 1] > 1e-9, (ARENA - o[1]) / dirs[:, 1],
                          np.where(dirs[:, 1] < -1e-9, -o[1] / dirs[:, 1], np.inf))
        t = np.minimum(t, np.minimum(tx, ty))

        # circular obstacles
        if len(self.radii):
            oc = o - self.centers                      # (M, 2)
            b = dirs @ oc.T                            # (N, M)
            c = (oc ** 2).sum(1) - self.radii ** 2     # (M,)
            disc = b * b - c
            tc = -b - np.sqrt(np.maximum(disc, 0.0))
            tc = np.where((disc >= 0) & (tc > 0), tc, np.inf)
            t = np.minimum(t, tc.min(axis=1))

        depth = np.clip(t, 0.0, MAX_RANGE)
        if self.noise:  # mimic a real depth sensor: noise + no-return dropouts
            depth = depth * (1.0 + 0.02 * self.np_random.standard_normal(N_RAYS))
            drop = self.np_random.random(N_RAYS) < 0.02
            depth = np.where(drop, MAX_RANGE, depth)
            depth = np.clip(depth, 0.0, MAX_RANGE)
        return depth.astype(np.float32)

    def _update_curriculum(self, success):
        if not self.auto_curriculum:
            return
        self._recent.append(float(success))
        if len(self._recent) >= self.window:
            if np.mean(self._recent[-self.window:]) >= self.promote_at and self.level < len(LEVELS) - 1:
                self.level += 1
                self._recent = []
            else:
                self._recent = self._recent[-self.window:]
