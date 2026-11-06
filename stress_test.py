"""
Stress-test the trained policy against conditions harsher than training.

    python stress_test.py                       # all scenarios, 200 episodes each, level 4
    python stress_test.py --episodes 500
    python stress_test.py --only wind lag       # run just scenarios whose name contains these words
    python stress_test.py --level 3

Every scenario uses the SAME 200 maps (seeds 0..N-1), so differences between rows come from the
disturbance, not from lucky or unlucky layouts. Results are also saved to stress_results.csv.

Velocity reading (obs[35]) is forward ground speed, so wind shows up in it (what a real estimator reports).
Training conditions (the 'baseline' row): depth noise 2%, dropouts 2% (-> max range), lag TAU 0.3 s,
collision radius 0.3 m, no wind, no delay, exact goal/velocity readings, 8 m sensor range.
"""
import argparse
import csv
import math
from collections import deque

import numpy as np

import avoid_env
from avoid_env import AvoidEnv, DT, MAX_RANGE

ARENA_DEFAULT = dict(
    depth_noise=0.02,    # std of multiplicative depth noise (training: 0.02)
    dropout=0.02,        # fraction of rays that drop out (training: 0.02)
    dropout_zero=False,  # True: dropped rays read 0 m (looks like a wall) instead of max range
    sensor_range=MAX_RANGE,  # m, readings clipped here (training: 8.0)
    no_return_far=False,     # True: a ray with no return (beyond sensor_range) is reported as 8 m ('far'),
                             # which is what you should do on a real sensor; False: left as sensor_range
    delay=0,             # control steps of action delay (1 step = 0.1 s)
    wind=0.0,            # m/s constant drift in a random direction each episode
    gust=0.0,            # m/s std of random per-step drift
    goal_noise=0.0,      # std added to goal bearing components (obs 32, 33)
    vel_noise=0.0,       # std added to velocity/yaw-rate readings (obs 35, 36)
    ray_hold=1,          # mean control steps between new camera frames (1 = 10 FPS, 2 = 5 FPS, 4 = 2.5 FPS)
    ray_delay=0,         # control steps of camera latency (1 step = 0.1 s)
    tau=0.3,             # flight-controller lag in seconds (training: 0.3)
    drone_r=0.3,         # collision radius in metres (training: 0.3)
)

# name -> overrides on the defaults above
SCENARIOS = {
    "baseline (training conditions)": {},
    "depth noise 5%": dict(depth_noise=0.05),
    "depth noise 10%": dict(depth_noise=0.10),
    "depth noise 20%": dict(depth_noise=0.20),
    "dropout 10% (->far)": dict(dropout=0.10),
    "dropout 10% (->0 m, looks like wall)": dict(dropout=0.10, dropout_zero=True),
    "dropout 25% (->far)": dict(dropout=0.25),
    "sensor range 5 m (clipped, naive)": dict(sensor_range=5.0),
    "sensor range 3 m (clipped, naive)": dict(sensor_range=3.0),
    "sensor range 5 m (no-return -> 8 m)": dict(sensor_range=5.0, no_return_far=True),
    "sensor range 3 m (no-return -> 8 m)": dict(sensor_range=3.0, no_return_far=True),
    "lag tau 0.5 s": dict(tau=0.5),
    "lag tau 0.8 s": dict(tau=0.8),
    "action delay 1 step (0.1 s)": dict(delay=1),
    "action delay 2 steps (0.2 s)": dict(delay=2),
    "action delay 3 steps (0.3 s)": dict(delay=3),
    "camera 10 FPS + 0.1 s latency": dict(ray_delay=1),
    "camera 5 FPS (frames every ~0.2 s)": dict(ray_hold=2),
    "camera 5 FPS + 0.2 s latency": dict(ray_hold=2, ray_delay=2),
    "camera 2.5 FPS + 0.3 s latency (ESP32-like)": dict(ray_hold=4, ray_delay=3),
    "wind 0.5 m/s": dict(wind=0.5),
    "wind 1.0 m/s": dict(wind=1.0),
    "gusts 0.3 m/s": dict(gust=0.3),
    "goal bearing noise 0.1": dict(goal_noise=0.1),
    "velocity reading noise 0.1": dict(vel_noise=0.1),
    "collision radius 0.5 m (safety margin)": dict(drone_r=0.5),
    "collision radius 0.7 m (safety margin)": dict(drone_r=0.7),
    "COMBINED + camera 5 FPS 0.2 s": dict(depth_noise=0.08, dropout=0.08, delay=2, tau=0.5, wind=0.5,
                                          gust=0.2, goal_noise=0.05, vel_noise=0.05, drone_r=0.5,
                                          ray_hold=2, ray_delay=2),
    "COMBINED realistic-bad": dict(depth_noise=0.08, dropout=0.08, delay=2, tau=0.5, wind=0.5,
                                   gust=0.2, goal_noise=0.05, vel_noise=0.05, drone_r=0.5),
}


class StressEnv(AvoidEnv):
    def __init__(self, level, **cfg):
        super().__init__(level=level, auto_curriculum=False, noise=False)  # we apply our own noise
        self.cfg = {**ARENA_DEFAULT, **cfg}
        self._abuf = []
        self._wind = np.zeros(2)
        self._hist = None
        self._held = None

    # sensor model --------------------------------------------------------
    def _cast(self):
        depth = super()._cast().astype(np.float64)         # clean, clipped to 8 m
        c = self.cfg
        if c["depth_noise"]:
            depth = depth * (1.0 + c["depth_noise"] * self.np_random.standard_normal(len(depth)))
        far = MAX_RANGE if c["no_return_far"] else c["sensor_range"]
        if c["no_return_far"]:
            depth = np.where(depth >= c["sensor_range"], MAX_RANGE, depth)
        else:
            depth = np.minimum(depth, c["sensor_range"])
        if c["dropout"]:
            drop = self.np_random.random(len(depth)) < c["dropout"]
            depth = np.where(drop, 0.0 if c["dropout_zero"] else far, depth)
        fresh = np.clip(depth, 0.0, MAX_RANGE).astype(np.float32)

        # camera timing: new frame with prob 1/hold per step, showing the world 'ray_delay' steps ago
        delay, hold = int(c["ray_delay"]), max(int(c["ray_hold"]), 1)
        if self._hist is None:
            self._hist = deque([fresh] * (delay + 1), maxlen=delay + 1)
            self._held = fresh
        else:
            self._hist.append(fresh)
            if hold == 1 or self.np_random.random() < 1.0 / hold:
                self._held = self._hist[0]
        return self._held

    def _obs(self):
        o = super()._obs()
        c = self.cfg
        if c["goal_noise"]:
            o[32:34] += c["goal_noise"] * self.np_random.standard_normal(2)
        if c["vel_noise"]:
            o[35:37] += c["vel_noise"] * self.np_random.standard_normal(2)
        return np.clip(o, -2.0, 2.0).astype(np.float32)

    # episode / dynamics ----------------------------------------------------
    def reset(self, seed=None, options=None):
        self._hist = None
        obs, info = super().reset(seed=seed, options=options)  # layout drawn first -> same maps per seed
        c = self.cfg
        self._abuf = [np.zeros(2, dtype=np.float32) for _ in range(c["delay"])]
        ang = self.np_random.uniform(0, 2 * math.pi)
        self._wind = c["wind"] * np.array([math.cos(ang), math.sin(ang)])
        return obs, info

    def step(self, action):
        c = self.cfg
        a = np.asarray(action, dtype=np.float32)
        if c["delay"]:
            self._abuf.append(a)
            a = self._abuf.pop(0)
        drift = self._wind + c["gust"] * self.np_random.standard_normal(2)
        self.pos = self.pos + drift * DT
        pos0 = self.pos.copy() - drift * DT
        obs, r, term, trunc, info = super().step(a)
        # velocity reading (obs[35]) = forward GROUND speed, as a real state estimator would report it
        heading = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        gv = float((self.pos - pos0) @ heading) / DT
        obs[35] = np.float32(np.clip(obs[35] + (gv - self.v) / avoid_env.VMAX, -2.0, 2.0))
        return obs, r, term, trunc, info


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(centre - half, 0.0), min(centre + half, 1.0)


def run_scenario(model, level, cfg, episodes, deterministic):
    # collision radius / lag live as module globals in avoid_env: patch, run, restore
    old_r, old_tau = avoid_env.DRONE_R, avoid_env.TAU
    avoid_env.DRONE_R, avoid_env.TAU = cfg["drone_r"], cfg["tau"]
    try:
        env = StressEnv(level, **cfg)
        succ = coll = tout = 0
        steps = []
        for ep in range(episodes):
            obs, info = env.reset(seed=ep)
            done = False
            n = 0
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, r, term, trunc, info = env.step(action)
                n += 1
                done = term or trunc
            steps.append(n)
            if info["success"]:
                succ += 1
            elif info["collision"]:
                coll += 1
            else:
                tout += 1
    finally:
        avoid_env.DRONE_R, avoid_env.TAU = old_r, old_tau
    return succ, coll, tout, float(np.mean(steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="final_model.zip")
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--only", nargs="*", default=None, help="keywords; run scenarios whose name contains any")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--csv", default="stress_results.csv")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    model = PPO.load(args.model, device="cpu")

    names = list(SCENARIOS)
    if args.only:
        names = [n for n in names if any(k.lower() in n.lower() for k in args.only)]
        if "baseline (training conditions)" not in names:
            names.insert(0, "baseline (training conditions)")

    print(f"level {args.level}, {args.episodes} episodes per scenario, same maps for every row\n")
    print(f"{'scenario':<42}{'success':>9}{'95% CI':>15}{'collide':>9}{'timeout':>9}{'steps':>8}")
    rows = []
    for name in names:
        cfg = {**ARENA_DEFAULT, **SCENARIOS[name]}
        s, c, t, st = run_scenario(model, args.level, cfg, args.episodes, not args.stochastic)
        n = args.episodes
        lo, hi = wilson(s, n)
        print(f"{name:<42}{s / n:>8.1%}{f'[{lo:.0%}-{hi:.0%}]':>15}{c / n:>9.1%}{t / n:>9.1%}{st:>8.1f}")
        rows.append([name, s / n, lo, hi, c / n, t / n, st])

    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "success", "ci_low", "ci_high", "collision", "timeout", "mean_steps"])
        w.writerows(rows)
    print(f"\nsaved {args.csv}")
    print("Reading it: compare each row to the baseline row. A drop smaller than the CI width is noise.")


if __name__ == "__main__":
    main()