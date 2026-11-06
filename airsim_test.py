"""
AirSim closed-loop test for the PPO obstacle-avoidance policy.

STEP 1  bring-up checks (do this first, with AirSim running; the drone takes off):
    python airsim_test.py --check
    -> verifies connection, takeoff, YAW SIGN, FORWARD direction, ground-speed reading, depth-image convention
       (planar vs perspective), saves check_depth.png

STEP 2  closed-loop flights:
    python airsim_test.py --run --model runs\\ppo_avoid_dr\\final.zip --goals "15,0;12,8" --episodes 5
    python airsim_test.py --run --policy reactive ...      # scripted policy, to test the pipeline without PPO

DRY RUN without AirSim (checks the Python pipeline and the frame conventions against the 2D simulator):
    python airsim_test.py --run --fake --policy reactive --goals "14,0;10,6" --episodes 20
    python airsim_test.py --check --fake

Goals are (north, east) offsets in metres from where the drone takes off. The policy was trained with the goal
6-25 m away in an open 20x20 m area; stay inside that range.  Outputs go to the folder given by --out.
"""
import argparse
import csv
import math
import os
import statistics
import time

import numpy as np

from avoid_env import DT, WMAX, VMAX
from airsim_env import AirSimAvoidEnv
from depth_adapter import depth_to_rays, ray_geometry, N_RAYS, MAX_RANGE


def make_env(args, goals):
    kw = dict(goal=goals[0], altitude=args.altitude, depth_type=args.depth_type, band_deg=args.band,
              pitch_comp=not args.no_pitch_comp, random_yaw=args.random_yaw, max_steps=args.max_steps,
              stale_limit=args.stale_limit, vehicle_name=args.vehicle)
    if args.fake:
        from fake_airsim import FakeAPI, FakeClient
        client = FakeClient(goal_hint=goals[0], n_pillars=args.fake_pillars, pitch_gain=args.fake_pitch_gain)
        return AirSimAvoidEnv(client=client, api=FakeAPI, realtime=False, **kw)
    return AirSimAvoidEnv(realtime=True, **kw)


def load_policy(args):
    if args.policy == "reactive":
        from scripted_policy import ReactivePolicy
        return ReactivePolicy()
    from stable_baselines3 import PPO
    return PPO.load(args.model, device="cpu")


def parse_goals(s):
    return [tuple(float(x) for x in g.split(",")) for g in s.split(";")]


# --------------------------------------------------------------------------- bring-up checks
def hold(env, vx, yaw_rate_deg, seconds):
    """Send a constant body-frame command for `seconds` (one command per control step)."""
    for _ in range(max(int(seconds / DT), 1)):
        env.client.moveByVelocityZBodyFrameAsync(vx, 0.0, env.z, DT * 3, env.api.DrivetrainType.MaxDegreeOfFreedom,
                                                 env.api.YawMode(True, yaw_rate_deg), vehicle_name=env.vehicle)
        if env.realtime:
            time.sleep(DT)


def check(env, args):
    ok_all = True
    print("== 1. connection + takeoff ==")
    obs, info = env.reset()
    pos, yaw, pitch, vel, w = env.read_state()
    print(f"   position (N,E) = {pos.round(2)}  yaw = {math.degrees(yaw):.1f} deg  pitch = {math.degrees(pitch):.1f} deg  PASS")

    print("== 2. yaw sign: command +30 deg/s (clockwise) for 1.5 s ==")
    _, y0, _, _, _ = env.read_state()
    hold(env, 0.0, +30.0, 1.5)
    _, y1, _, _, w1 = env.read_state()
    dy = math.degrees(((y1 - y0 + math.pi) % (2 * math.pi)) - math.pi)
    good = dy > 10
    ok_all &= good
    print(f"   yaw changed by {dy:+.1f} deg (expect about +30..45); angular velocity (left+) = {w1:+.2f} rad/s (expect negative)  "
          f"{'PASS' if good else 'FAIL -> yaw sign convention is not what the wrapper assumes'}")
    hold(env, 0.0, 0.0, 1.0)

    print("== 3. forward direction + ground-speed reading: command 2 m/s forward for 2.0 s ==")
    p0, yaw, _, _, _ = env.read_state()
    hold(env, 2.0, 0.0, 2.0)
    p1, yaw, _, vel, _ = env.read_state()
    heading = np.array([math.cos(yaw), math.sin(yaw)])
    moved = float((p1 - p0) @ heading)
    v_fwd = float(vel @ heading)
    good = moved > 0.8 and v_fwd > 0.5
    ok_all &= good
    print(f"   moved {moved:+.2f} m along the heading, forward ground speed {v_fwd:+.2f} m/s (expect > 0)  "
          f"{'PASS' if good else 'FAIL'}")
    hold(env, 0.0, 0.0, 1.5)

    print("== 4. depth image ==")
    img, stamp = env._read_depth()
    if img is None:
        print("   FAIL: no image returned (check the camera name and settings.json)")
        return
    H, W = img.shape
    finite = np.isfinite(img)
    print(f"   {W}x{H}, depth type requested: {args.depth_type}; finite pixels {finite.mean():.0%}; "
          f"min {np.nanmin(img):.2f}  median {np.nanmedian(img):.2f}  max {np.nanmax(img):.2f} m")
    if abs(W / H - 16 / 9) > 0.05 and abs(W / H - 4 / 3) > 0.05:
        print("   note: unusual aspect ratio; make sure settings.json sets Width/Height/FOV_Degrees 66 for ImageType 1 and 2")
    mid = H // 2
    band = img[mid - 2: mid + 3, :]
    cm = np.nanmin(band, axis=0)
    c_center, c_edge = float(np.median(cm[W // 2 - 3: W // 2 + 4])), float(np.median(np.r_[cm[:6], cm[-6:]]))
    ratio = c_edge / max(c_center, 1e-6)
    print(f"   edge/centre depth ratio = {ratio:.2f}.  If the drone is facing a FLAT wall: ~1.00 means planar (z) depth, "
          f"~1.19 means distance along the ray (perspective). You requested '{args.depth_type}'.")
    rays, conf = depth_to_rays(img, args.fov, args.depth_type, math.degrees(pitch) if not args.no_pitch_comp else 0.0, args.band)
    print("   32 rays (right -> left, metres):")
    print("   " + " ".join(f"{r:.1f}" for r in rays))
    print(f"   frame health: mean confidence {conf.mean():.2f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(8, 6), gridspec_kw={"height_ratios": [2, 1]})
        shown = np.clip(np.nan_to_num(img, nan=MAX_RANGE, posinf=MAX_RANGE), 0, 15)
        ax[0].imshow(shown, cmap="viridis_r")
        _, cols, _ = ray_geometry(W, args.fov)
        ax[0].axhline(mid, color="r", lw=0.8)
        ax[0].vlines(cols, mid - 3, mid + 3, color="w", lw=0.8)
        ax[0].set_title("depth (clipped at 15 m), red = image centre row, white ticks = the 32 ray columns")
        ax[1].bar(range(N_RAYS), rays)
        ax[1].set_ylim(0, MAX_RANGE)
        ax[1].set_xlabel("ray index (0 = right-most, 31 = left-most)")
        ax[1].set_ylabel("range (m)")
        fig.tight_layout()
        os.makedirs(args.out, exist_ok=True)
        fig.savefig(os.path.join(args.out, "check_depth.png"), dpi=110)
        print(f"   saved {os.path.join(args.out, 'check_depth.png')}")
    except Exception as e:
        print("   (plot skipped:", e, ")")
    print("\nOVERALL:", "ready for closed-loop runs" if ok_all else "fix the FAIL items above before flying the policy")


# --------------------------------------------------------------------------- closed-loop runs
def run_episodes(env, policy, goals, episodes, args):
    results, trails, inf_ms = [], [], []
    for gi, goal in enumerate(goals):
        for ep in range(episodes):
            obs, info = env.reset(seed=ep, options={"goal": goal})
            if args.fake:
                env.client.goal_hint = goal
            done, steps = False, 0
            loops, percs = [], []
            while not done:
                t0 = time.perf_counter()
                action, _ = policy.predict(obs, deterministic=True)
                inf_ms.append((time.perf_counter() - t0) * 1e3)
                obs, r, te, tr, info = env.step(action)
                steps += 1
                if info["loop_ms"] > 0:
                    loops.append(info["loop_ms"])
                percs.append(info["perc_ms"])
                done = te or tr
            outcome = ("success" if info["success"] else "collision" if info["collision"]
                       else "failsafe" if info["failsafe"] else "timeout")
            results.append(dict(goal=f"{goal[0]:g},{goal[1]:g}", episode=ep, outcome=outcome, steps=steps,
                                final_dist=round(info["dist"], 2), path_ratio=round(info["path_ratio"], 2),
                                loop_ms=round(statistics.mean(loops), 1) if loops else 0.0,
                                perc_ms=round(statistics.mean(percs), 1)))
            trails.append((goal, np.array(env.trail), outcome))
            print(f"  goal {goal} ep {ep}: {outcome:<9} {steps:>3} steps, final distance {info['dist']:.1f} m, "
                  f"path ratio {info['path_ratio']:.2f}")
    return results, trails, inf_ms


def summarize(results, inf_ms):
    n = len(results)
    cnt = {k: sum(r["outcome"] == k for r in results) for k in ("success", "collision", "timeout", "failsafe")}
    print("\n========== SUMMARY ==========")
    print(f"episodes {n}: " + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in cnt.items()))
    ok = [r for r in results if r["outcome"] == "success"]
    if ok:
        print(f"successful episodes: mean {statistics.mean(r['steps'] for r in ok):.0f} steps, "
              f"mean path ratio {statistics.mean(r['path_ratio'] for r in ok):.2f} (1.0 = straight line)")
    loops = [r["loop_ms"] for r in results if r["loop_ms"] > 0]
    if loops:
        print(f"control loop period: mean {statistics.mean(loops):.0f} ms (target {DT * 1000:.0f}); "
              f"perception (image fetch + adapter): mean {statistics.mean(r['perc_ms'] for r in results):.0f} ms; "
              f"policy inference: mean {statistics.mean(inf_ms):.1f} ms")
        if statistics.mean(loops) > 1.3 * DT * 1000:
            print("  -> the loop cannot hold 10 Hz: lower the image size in settings.json or set ClockSpeed to 0.5")


def save_outputs(results, trails, args):
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "airsim_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"success": "#2ca02c", "collision": "#d62728", "timeout": "#ff7f0e", "failsafe": "#7f7f7f"}
        fig, ax = plt.subplots(figsize=(7, 7))
        for goal, tr, outcome in trails:
            start = tr[0]
            ax.plot(tr[:, 1], tr[:, 0], color=colors[outcome], lw=1.2, alpha=0.8)
            ax.plot(*start[::-1], "o", color="royalblue", ms=4)
            ax.plot(start[1] + goal[1], start[0] + goal[0], "*", color="gold", mec="k", ms=13, zorder=5)
            ax.plot(tr[-1, 1], tr[-1, 0], "x" if outcome != "success" else "o", color=colors[outcome], ms=7, mew=2)
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_title("AirSim paths (green success, red collision, orange timeout, grey failsafe)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "airsim_paths.png"), dpi=110)
        print(f"saved {os.path.join(args.out, 'airsim_results.csv')} and airsim_paths.png")
    except Exception as e:
        print("(plot skipped:", e, ")")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--policy", default="model", choices=["model", "reactive"])
    ap.add_argument("--goals", default="15,0", help='"north,east;north,east;..." metres from takeoff')
    ap.add_argument("--episodes", type=int, default=5, help="episodes per goal")
    ap.add_argument("--depth-type", default="planar", choices=["planar", "perspective"])
    ap.add_argument("--band", type=float, default=1.5, help="half-height of the depth row band in degrees")
    ap.add_argument("--fov", type=float, default=66.0)
    ap.add_argument("--altitude", type=float, default=-2.0, help="NED z, negative = up")
    ap.add_argument("--no-pitch-comp", action="store_true")
    ap.add_argument("--random-yaw", action="store_true")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--stale-limit", type=int, default=5)
    ap.add_argument("--vehicle", default="Drone1")
    ap.add_argument("--out", default="airsim_results")
    ap.add_argument("--fake", action="store_true", help="dry run against the built-in fake AirSim")
    ap.add_argument("--fake-pillars", type=int, default=10)
    ap.add_argument("--fake-pitch-gain", type=float, default=0.0, help="fake drone nose-down degrees at full speed")
    args = ap.parse_args()
    if not (args.check or args.run):
        ap.error("choose --check or --run")

    goals = parse_goals(args.goals)
    env = make_env(args, goals)
    try:
        if args.check:
            check(env, args)
        if args.run:
            policy = load_policy(args)
            results, trails, inf_ms = run_episodes(env, policy, goals, args.episodes, args)
            summarize(results, inf_ms)
            save_outputs(results, trails, args)
    except KeyboardInterrupt:
        print("\ninterrupted: hovering and landing")
    finally:
        env.close()


if __name__ == "__main__":
    main()
