"""
A simple hand-written reactive policy with the same interface as a Stable-Baselines3 model (.predict(obs)).
It is NOT your PPO policy and is much worse; it exists so the perception / AirSim pipeline can be tested
(and its left/right and sign conventions verified) without involving the trained model.

Observation layout (39): [0:32] rays/8 (index 0 = right-most, 31 = left-most), 32 goal-forward, 33 goal-LEFT,
34 goal distance/20, 35 forward ground speed/3, 36 yaw rate/1.5, 37-38 previous action.
Action: [forward-speed command, yaw-rate command (+ = turn LEFT)], both in [-1, 1].
"""
import numpy as np


class ReactivePolicy:
    def predict(self, obs, deterministic=True):
        obs = np.asarray(obs, dtype=np.float64)
        rays = obs[:32] * 8.0
        goal_left = obs[33]
        front = rays[11:21].min()
        left, right = rays[22:32].mean(), rays[0:10].mean()
        steer = 1.6 * goal_left + 0.45 * (left - right) / 8.0 * 4.0
        if front < 3.5:                                  # something ahead: turn to the freer side, slow down
            steer += np.sign(left - right + 1e-6) * (1.0 - front / 3.5) * 1.6
        speed = np.clip((front - 0.8) / 4.0, 0.0, 1.0)
        speed *= np.clip(0.4 + obs[32], 0.25, 1.0)       # slower when the goal is behind
        act = np.array([2.0 * speed - 1.0, np.clip(steer, -1.0, 1.0)], dtype=np.float32)
        return act, None
