"""
Diagnose WHY the policy hits the pillar. Flies ONE episode and records, every step, what each possible
perception variant would have seen, what the policy did, and how far the pillar really was.

    python airsim_diagnose.py --scenario-file scenarios\\scenario_single.json --rays adapter --lockstep
    python airsim_diagnose.py --scenario-file scenarios\\scenario_single.json --rays oracle  --lockstep
    python airsim_diagnose.py --scenario-file scenarios\\scenario_single.json --rays adapter            # real time
    python airsim_diagnose.py ... --delay-steps 2       # feed rays that are 2 control steps old (emulated latency)
    python airsim_diagnose.py ... --policy reactive     # scripted policy instead of PPO (pipeline check)

--rays adapter   the policy flies on rays from the depth image (the real pipeline)
--rays oracle    the policy flies on EXACT rays computed from the known pillar geometry (no perception at all)
--lockstep       the simulator is paused between steps (simPause / simContinueForTime): exactly 0.1 s of simulated time
                 per step, whatever the wall-clock cost of the depth call -- removes the 4-5 Hz / 0.25 s latency problem

At every step the depth image is also run through these adapter variants, so you can see which one 'sees' the pillar:
  A current settings      B no pitch compensation      C pitch sign FLIPPED      D wide band (5 deg) + compensation
Outputs (folder --out): diag_steps.csv, diag_overview.png, diag_depth.png, and a printed summary.
"""
import argparse
import csv
import json
import math
import os
import time
from collections import deque

import numpy as np

from avoid_env import DT, VMAX, WMAX, GOAL_R
from depth_adapter import depth_to_rays, ray_geometry, MAX_RANGE, N_RAYS

VARIANTS = ["A current", "B no pitch comp", "C pitch flipped", "D wide band"]


def oracle_rays(pos, yaw, pillars, ang):
    """Exact horizontal ranges to the pillars (NED world, yaw clockwise from north); ang + = left."""
    out = np.full(len(ang), MAX_RANGE)
    for (cn, ce, r) in pillars:
        oc = np.array([pos[0] - cn, pos[1] - ce])
        for i, th in enumerate(ang):
            a = yaw - th                                   # left of the heading = anticlockwise = smaller angle
            d = np.array([math.cos(a), math.sin(a)])
            b = float(d @ oc)
            disc = b * b - (float(oc @ oc) - r * r)
            if disc >= 0:
                t = -b - math.sqrt(disc)
                if 0 < t < out[i]:
                    out[i] = t
    return np.clip(out, 0, MAX_RANGE).astype(np.float32)


def surface_distance(pos, pillars):
    return min(math.hypot(pos[0] - n, pos[1] - e) - r for n, e, r in pillars)


def build_obs(rays, pos, yaw, vel, w_left, goal, prev_a):
    rel = goal - pos
    d = float(np.linalg.norm(rel)) + 1e-6
    c, s = math.cos(yaw), math.sin(yaw)
    fwd, left = c * rel[0] + s * rel[1], s * rel[0] - c * rel[1]
    v_fwd = c * vel[0] + s * vel[1]
    extra = np.array([fwd / d, left / d, min(d / 20.0, 1.5), v_fwd / VMAX, w_left / WMAX, prev_a[0], prev_a[1]],
                     dtype=np.float32)
    return np.clip(np.concatenate([rays / MAX_RANGE, extra]), -2, 2).astype(np.float32), d


def read_state(client, api, vehicle):
    k = client.getMultirotorState(vehicle_name=vehicle).kinematics_estimated
    pitch, _, yaw = api.to_eularian_angles(k.orientation)
    pos = np.array([k.position.x_val, k.position.y_val])
    vel = np.array([k.linear_velocity.x_val, k.linear_velocity.y_val])
    return pos, float(yaw), float(pitch), vel, -float(k.angular_velocity.z_val)


def read_depth(client, api, vehicle, camera, kind):
    it = api.ImageType.DepthPlanar if kind == "planar" else api.ImageType.DepthPerspective
    r = client.simGetImages([api.ImageRequest(camera, it, True, False)], vehicle_name=vehicle)[0]
    return np.asarray(r.image_data_float, dtype=np.float32).reshape(r.height, r.width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-file", required=True)
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--policy", default="model", choices=["model", "reactive"])
    ap.add_argument("--rays", default="adapter", choices=["adapter", "oracle"])
    ap.add_argument("--lockstep", action="store_true")
    ap.add_argument("--delay-steps", type=int, default=0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--vehicle", default="Drone1")
    ap.add_argument("--camera", default="front_center")
    ap.add_argument("--depth-type", default="planar", choices=["planar", "perspective"])
    ap.add_argument("--altitude", type=float, default=-2.0)
    ap.add_argument("--out", default="airsim_results/diagnose")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-pitch-gain", type=float, default=0.0)
    args = ap.parse_args()

    sc = json.load(open(args.scenario_file))
    pillars = [(p["north"], p["east"], p["radius"]) for p in sc["pillars"]]
    goal_rel = np.array(sc["goal_rel"], dtype=float)

    if args.fake:
        from fake_airsim import FakeAPI as api, FakeClient
        # reproduce the scenario inside a big fake arena (no walls nearby), start 50 m from the arena corner
        off = np.array([50.0, -50.0]) - np.array([sc["anchor"]["north"], sc["anchor"]["east"]])
        client = FakeClient(goal_hint=tuple(goal_rel), arena=100.0, pitch_gain=args.fake_pitch_gain,
                            fixed_layout=((sc["anchor"]["north"] + off[0], sc["anchor"]["east"] + off[1]),
                                          [(n + off[0], e + off[1], r) for n, e, r in pillars]))
        pillars = [(n + off[0], e + off[1], r) for n, e, r in pillars]
    else:
        import airsim as api
        client = api.MultirotorClient()
    client.confirmConnection()
    if args.policy == "reactive":
        from scripted_policy import ReactivePolicy
        policy = ReactivePolicy()
    else:
        from stable_baselines3 import PPO
        policy = PPO.load(args.model, device="cpu")

    v = args.vehicle
    client.reset()
    time.sleep(0.5 if not args.fake else 0)
    client.enableApiControl(True, vehicle_name=v)
    client.armDisarm(True, vehicle_name=v)
    client.takeoffAsync(vehicle_name=v).join()
    client.moveToZAsync(args.altitude, 1.5, vehicle_name=v).join()
    client.hoverAsync(vehicle_name=v).join()
    pos0, _, _, _, _ = read_state(client, api, v)
    goal = pos0 + goal_rel
    col_stamp = client.simGetCollisionInfo(vehicle_name=v).time_stamp
    hist = deque(maxlen=args.delay_steps + 1)
    prev_a = np.zeros(2, dtype=np.float32)
    rows, shots = [], []
    if args.lockstep:
        client.simPause(True)
    t_next = time.perf_counter()
    outcome = "timeout"
    for step in range(args.steps):
        t_loop = time.perf_counter()
        pos, yaw, pitch, vel, w_left = read_state(client, api, v)
        img = read_depth(client, api, v, args.camera, args.depth_type)
        pdeg = math.degrees(pitch)
        var = {
            VARIANTS[0]: depth_to_rays(img, 66.0, args.depth_type, pdeg, 1.5)[0],
            VARIANTS[1]: depth_to_rays(img, 66.0, args.depth_type, 0.0, 1.5)[0],
            VARIANTS[2]: depth_to_rays(img, 66.0, args.depth_type, -pdeg, 1.5)[0],
            VARIANTS[3]: depth_to_rays(img, 66.0, args.depth_type, pdeg, 5.0)[0],
        }
        orc = oracle_rays(pos, yaw, pillars, ray_geometry(img.shape[1])[0])
        chosen = var[VARIANTS[0]] if args.rays == "adapter" else orc
        hist.append(chosen)
        used = hist[0]                                     # delayed by --delay-steps
        obs, dist = build_obs(used, pos, yaw, vel, w_left, goal, prev_a)
        act, _ = policy.predict(obs, deterministic=True)
        act = np.clip(np.asarray(act, dtype=np.float32), -1, 1)
        true_gap = surface_distance(pos, pillars)
        front = lambda r: float(r[11:21].min())
        rows.append(dict(step=step, north=pos[0], east=pos[1], yaw_deg=math.degrees(yaw), pitch_deg=pdeg,
                         v_fwd=float((math.cos(yaw) * vel[0] + math.sin(yaw) * vel[1])), true_gap=true_gap,
                         front_oracle=front(orc), front_used=front(used),
                         **{f"front_{k.split()[0]}": front(r) for k, r in var.items()},
                         a_speed=float(act[0]), a_yaw=float(act[1]), goal_dist=dist,
                         wall_ms=(time.perf_counter() - t_loop) * 1e3))
        if step in (0, 3, 6, 9, 12) and len(shots) < 5:
            shots.append((step, img.copy(), pdeg, true_gap))
        v_cmd = (float(act[0]) + 1) * 0.5 * VMAX
        yaw_rate_deg = -float(act[1]) * WMAX * 180 / math.pi
        client.moveByVelocityZBodyFrameAsync(v_cmd, 0.0, args.altitude, DT * 3, api.DrivetrainType.MaxDegreeOfFreedom,
                                             api.YawMode(True, yaw_rate_deg), vehicle_name=v)
        if args.lockstep:
            client.simContinueForTime(DT)
        else:
            t_next += DT
            time.sleep(max(0.0, t_next - time.perf_counter()))
            if t_next < time.perf_counter() - DT:
                t_next = time.perf_counter()
        prev_a = act
        ci = client.simGetCollisionInfo(vehicle_name=v)
        if ci.has_collided and ci.time_stamp != col_stamp:
            outcome = "collision"
            break
        pnew, *_ = read_state(client, api, v)
        if float(np.linalg.norm(goal - pnew)) < GOAL_R:
            outcome = "success"
            break
    if args.lockstep:
        client.simPause(False)
    client.hoverAsync(vehicle_name=v)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "diag_steps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------- summary
    print(f"\noutcome: {outcome} after {len(rows)} steps  (rays={args.rays}, lockstep={args.lockstep}, "
          f"delay={args.delay_steps}, policy={args.policy})")
    print(f"mean wall time per step: {np.mean([r['wall_ms'] for r in rows]):.0f} ms")
    print(f"\n{'step':>4} {'gap m':>6} {'pitch':>6} {'v':>5} | front-ray min (m): oracle  A    B    C    D  | used | speed yaw")
    for r in rows:
        print(f"{r['step']:>4} {r['true_gap']:>6.2f} {r['pitch_deg']:>6.1f} {r['v_fwd']:>5.2f} |"
              f"{'':>19}{r['front_oracle']:>6.1f} {r['front_A']:>4.1f} {r['front_B']:>4.1f} {r['front_C']:>4.1f} "
              f"{r['front_D']:>4.1f} | {r['front_used']:>4.1f} | {r['a_speed']:+.2f} {r['a_yaw']:+.2f}")
    print("\nfirst step where each source reports the pillar closer than 7.5 m (front rays 11-20):")
    for name, key in [("oracle (truth)", "front_oracle"), ("A current", "front_A"), ("B no pitch comp", "front_B"),
                      ("C pitch flipped", "front_C"), ("D wide band", "front_D")]:
        hit = next((r["step"] for r in rows if r[key] < 7.5), None)
        gap = next((r["true_gap"] for r in rows if r[key] < 7.5), None)
        print(f"  {name:<18}: " + (f"step {hit} (true distance to pillar surface then {gap:.1f} m)" if hit is not None else "NEVER"))
    turned = next((r["step"] for r in rows if abs(r["a_yaw"]) > 0.3), None)
    print(f"first step with a strong yaw command (|a_yaw| > 0.3): {turned}")
    print(f"max |pitch| during the flight: {max(abs(r['pitch_deg']) for r in rows):.1f} deg")

    # ---------------------------------------------------------------- plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(8, 11), gridspec_kw={"height_ratios": [2, 1.3, 1]})
        N = np.array([r["north"] for r in rows])
        E = np.array([r["east"] for r in rows])
        for (cn, ce, r) in pillars:
            ax[0].add_patch(plt.Circle((ce, cn), r, color="0.6"))
        ax[0].plot(E, N, "-o", ms=3, color="tab:red" if outcome == "collision" else "tab:green")
        ax[0].plot(goal[1], goal[0], "*", color="gold", mec="k", ms=14)
        ax[0].set_aspect("equal")
        ax[0].set_xlabel("East (m)")
        ax[0].set_ylabel("North (m)")
        ax[0].set_title(f"path ({outcome}), rays={args.rays}, lockstep={args.lockstep}")
        st = [r["step"] for r in rows]
        ax[1].plot(st, [r["true_gap"] for r in rows], "k--", label="true distance to pillar surface")
        for key, lab in [("front_oracle", "oracle"), ("front_A", "A current"), ("front_B", "B no pitch comp"),
                         ("front_C", "C pitch flipped"), ("front_D", "D wide band")]:
            ax[1].plot(st, [r[key] for r in rows], label=lab)
        ax[1].set_ylim(0, 8.5)
        ax[1].set_ylabel("front rays min (m)")
        ax[1].legend(fontsize=7)
        ax[2].plot(st, [r["a_speed"] for r in rows], label="speed action")
        ax[2].plot(st, [r["a_yaw"] for r in rows], label="yaw action (+ = left)")
        ax[2].plot(st, [r["pitch_deg"] / 20 for r in rows], label="pitch deg / 20")
        ax[2].set_xlabel("step")
        ax[2].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "diag_overview.png"), dpi=110)
        plt.close(fig)

        if shots:
            fig, ax = plt.subplots(len(shots), 1, figsize=(8, 2.6 * len(shots)))
            ax = np.atleast_1d(ax)
            for a, (step, img, pdeg, gap) in zip(ax, shots):
                H, W = img.shape
                a.imshow(np.clip(np.nan_to_num(img, nan=15, posinf=15), 0, 15), cmap="viridis_r", aspect="auto")
                _, _, ff = ray_geometry(W)
                horizon = H / 2 + ff * math.tan(math.radians(pdeg))
                half = max(1, int(round(ff * math.tan(math.radians(1.5)))))
                a.axhline(H / 2, color="w", lw=0.6, ls=":")
                a.axhspan(horizon - half, horizon + half, color="r", alpha=0.35)
                a.set_title(f"step {step}: pitch {pdeg:.1f} deg, pillar {gap:.1f} m away. red band = rows used (variant A); "
                            f"dotted = image centre", fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, "diag_depth.png"), dpi=110)
            plt.close(fig)
        print(f"\nsaved diag_steps.csv, diag_overview.png, diag_depth.png in {args.out}")
    except Exception as e:
        print("(plots skipped:", e, ")")
    client.close() if hasattr(client, "close") else None


if __name__ == "__main__":
    main()