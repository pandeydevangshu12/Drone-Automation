"""
Test the depth->rays adapter BEFORE touching AirSim or hardware.

The 2D simulator renders a synthetic depth image (pinhole camera, pillars, walls, optional floor, drone pitch),
the adapter turns it into 32 rays, and the policy flies on those rays instead of the simulator's own.
Any loss of performance is caused by the perception step alone.

    python adapter_in_loop_test.py --fidelity                         # no model needed: ray accuracy table
    python adapter_in_loop_test.py --model runs\\ppo_avoid_dr\\final.zip   # closed loop with your policy
    python adapter_in_loop_test.py --policy reactive --episodes 100    # closed loop with the scripted policy
    python adapter_in_loop_test.py --model ... --pitch-gain 12         # drone pitches nose-down 12 deg at full speed
    python adapter_in_loop_test.py --model ... --depth-noise 0.1       # 10 % depth noise on the image

Conditions compared in closed loop (same maps, 0.5 m collision radius like the DR training):
  oracle                    the simulator's own exact rays (reference)
  adapter, level flight     adapter fed a synthetic depth image
  adapter, pitched, NO comp the drone pitches with speed and the adapter does not know
  adapter, pitched, comp    same, but the adapter is told the pitch (what an IMU gives you)
"""
import argparse
import math

import numpy as np

import avoid_env
from avoid_env import AvoidEnv, VMAX, ARENA
from avoid_env_dr import AvoidEnvDR
from depth_adapter import depth_to_rays, FOV_DEG
from synth_depth import render_depth


class AdapterEnv(AvoidEnvDR):
    """AvoidEnvDR (dr off) whose rays come from synthetic depth image -> adapter."""

    def __init__(self, level=4, use_adapter=True, kind="planar", pitch_gain=0.0, compensate=True, cam_h=1.5,
                 band_deg=1.5, width=128, height=72, fov_deg=FOV_DEG, depth_noise=0.0, **kw):
        super().__init__(level=level, auto_curriculum=False, dr=False, **kw)
        self.use_adapter, self.kind, self.pitch_gain, self.compensate = use_adapter, kind, pitch_gain, compensate
        self.cam_h, self.band_deg, self.width, self.height, self.fov_deg = cam_h, band_deg, width, height, fov_deg
        self.depth_noise = depth_noise

    def _cast(self):
        clean = AvoidEnv._cast(self)                      # exact rays (noise is off in the parent)
        self._clean_min = float(clean.min())
        if not self.use_adapter:
            self._fresh = clean
            return clean
        pitch = -self.pitch_gain * float(self.v) / VMAX   # nose-down in proportion to forward speed
        img = render_depth(self.pos, self.yaw, self.centers, self.radii, self.width, self.height, self.fov_deg,
                           self.kind, self.cam_h, pitch, True, ARENA, self.depth_noise, self.np_random)
        rays, _ = depth_to_rays(img, self.fov_deg, self.kind, pitch if self.compensate else 0.0, self.band_deg)
        self._fresh = rays
        return rays


def fidelity(args):
    rng = np.random.default_rng(0)
    env = AvoidEnv(level=4, auto_curriculum=False, noise=False)
    print("Ray accuracy vs the simulator's exact rays (level-4 layouts, random poses)")
    print("phantom = free ray (8 m) that the adapter reports < 7 m;  missed = obstacle < 6 m that the adapter reports >30 % too far")
    print(f"{'depth type':<12}{'pitch':>6}{'compensated':>13}{'MAE m':>8}{'phantom %':>11}{'missed %':>10}")
    for kind in ("planar", "perspective"):
        for pitch in (0, -5, -10, -15, 8):
            for comp in (True, False):
                if pitch == 0 and not comp:
                    continue
                errs, ph, nf, ms, no = [], 0, 0, 0, 0
                for i in range(args.states):
                    env.reset(seed=i)
                    env.pos = rng.uniform(1.5, ARENA - 1.5, 2)
                    env.yaw = rng.uniform(-math.pi, math.pi)
                    oracle = AvoidEnv._cast(env).astype(np.float64)
                    img = render_depth(env.pos, env.yaw, env.centers, env.radii, args.width, args.height,
                                       kind=kind, pitch_deg=pitch, noise=args.depth_noise, rng=rng)
                    rays, _ = depth_to_rays(img, kind=kind, pitch_deg=pitch if comp else 0.0)
                    errs.append(rays - oracle)
                    free, near = oracle >= 7.99, oracle < 6.0
                    ph += int(((rays < 7.0) & free).sum()); nf += int(free.sum())
                    ms += int(((rays > oracle * 1.3) & near).sum()); no += int(near.sum())
                E = np.concatenate(errs)
                print(f"{kind:<12}{pitch:>6}{str(comp):>13}{np.abs(E).mean():>8.3f}{100 * ph / max(nf, 1):>11.1f}"
                      f"{100 * ms / max(no, 1):>10.1f}")
    print("\nPitch is nose-UP positive. Expect: compensated rows stay clean; uncompensated rows at about -15 deg"
          " fill with phantom obstacles (the floor enters the depth band).")


def load_policy(args):
    if args.policy == "reactive":
        from scripted_policy import ReactivePolicy
        return ReactivePolicy()
    from stable_baselines3 import PPO
    return PPO.load(args.model, device="cpu")


def run(policy, env, episodes, deterministic=True):
    out = [0, 0, 0]
    for s in range(episodes):
        obs, info = env.reset(seed=s)
        done = False
        while not done:
            a, _ = policy.predict(obs, deterministic=deterministic)
            obs, r, te, tr, info = env.step(a)
            done = te or tr
        out[0 if info["success"] else 1 if info["collision"] else 2] += 1
    return out


def closed_loop(args):
    policy = load_policy(args)
    n = args.episodes
    conds = [
        ("oracle (exact rays)", dict(use_adapter=False)),
        ("adapter, level flight", dict(pitch_gain=0.0)),
        (f"adapter, pitch {args.pitch_gain:g} deg, NOT compensated", dict(pitch_gain=args.pitch_gain, compensate=False)),
        (f"adapter, pitch {args.pitch_gain:g} deg, compensated", dict(pitch_gain=args.pitch_gain, compensate=True)),
    ]
    print(f"level {args.level}, {n} episodes per condition, same maps, depth type {args.kind}, "
          f"depth noise {args.depth_noise:.0%}\n")
    print(f"{'condition':<46}{'success':>9}{'collide':>9}{'timeout':>9}")
    for name, kw in conds:
        env = AdapterEnv(level=args.level, kind=args.kind, depth_noise=args.depth_noise,
                         width=args.width, height=args.height, **kw)
        s, c, t = run(policy, env, n, not args.stochastic)
        print(f"{name:<46}{s / n:>9.1%}{c / n:>9.1%}{t / n:>9.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fidelity", action="store_true")
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--policy", default="model", choices=["model", "reactive"])
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--states", type=int, default=300)
    ap.add_argument("--kind", default="planar", choices=["planar", "perspective"])
    ap.add_argument("--pitch-gain", type=float, default=10.0, help="nose-down degrees at full forward speed")
    ap.add_argument("--depth-noise", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=128, help="synthetic depth image width (128x72 is plenty and fast)")
    ap.add_argument("--height", type=int, default=72)
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args()
    if args.fidelity:
        fidelity(args)
    else:
        closed_loop(args)


if __name__ == "__main__":
    main()
