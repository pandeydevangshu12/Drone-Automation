"""
Measure how the AirSim drone actually responds to the policy's two commands (forward speed, yaw rate) and compare it
with the 2D training model. The policy was trained on a 'unicycle': speed follows the command with a 0.3 s lag, yaw
rate with a 0.3 s lag, and the velocity ALWAYS points along the heading. A real multirotor accelerates more slowly and
slides sideways when it yaws; this script puts numbers on that.

    python airsim_scenarios.py --clear                 # remove the pillars first; you need ~20 m of free space north
    python airsim_sysid.py --vehicle Drone1            # runs in lockstep (simPause / simContinueForTime)
    python airsim_sysid.py --fake                      # dry run on the 2D fake (should report ~the 2D numbers)

Three open-loop tests, each starting from hover:
  A  speed step      command 3 m/s for 4 s, then 0 m/s for 4 s         -> acceleration, rise time, braking
  B  yaw step        command 1.5 rad/s left for 2 s while hovering      -> yaw-rate response
  C  turn at speed   2 m/s, then 1.5 rad/s left for 2.5 s               -> does the ground track follow the heading?
Outputs: sysid_results/ (sysid.csv, sysid.png, printed comparison table).
"""
import argparse
import csv
import math
import os
import time

import numpy as np

from avoid_env import DT, VMAX, WMAX


def first_time(y, level, t):
    idx = np.where(np.asarray(y) >= level)[0]
    return float(t[idx[0]]) if len(idx) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", default="Drone1")
    ap.add_argument("--altitude", type=float, default=-2.0)
    ap.add_argument("--out", default="sysid_results")
    ap.add_argument("--realtime", action="store_true", help="do not use simPause/simContinueForTime")
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()

    if args.fake:
        from fake_airsim import FakeAPI as api, FakeClient
        client = FakeClient(goal_hint=(0.0, 0.0), arena=100.0, fixed_layout=((30.0, -50.0), []))
    else:
        import airsim as api
        client = api.MultirotorClient()
    client.confirmConnection()
    v = args.vehicle
    lock = not args.realtime

    def takeoff():
        client.reset()
        time.sleep(0 if args.fake else 0.5)
        client.enableApiControl(True, vehicle_name=v)
        client.armDisarm(True, vehicle_name=v)
        client.takeoffAsync(vehicle_name=v).join()
        client.moveToZAsync(args.altitude, 1.5, vehicle_name=v).join()
        client.hoverAsync(vehicle_name=v).join()
        time.sleep(1.0 if not args.fake else 0)

    def state():
        k = client.getMultirotorState(vehicle_name=v).kinematics_estimated
        pitch, _, yaw = api.to_eularian_angles(k.orientation)
        vel = np.array([k.linear_velocity.x_val, k.linear_velocity.y_val])
        return dict(yaw=float(yaw), pitch=math.degrees(pitch), vn=vel[0], ve=vel[1],
                    w=-float(k.angular_velocity.z_val),
                    pos=np.array([k.position.x_val, k.position.y_val]))

    def run(profile):
        """profile: list of (seconds, v_cmd m/s, w_cmd rad/s left+). Returns a dict of arrays sampled every DT."""
        takeoff()
        if lock:
            client.simPause(True)
        rec = []
        t = 0.0
        for secs, vc, wc in profile:
            for _ in range(int(round(secs / DT))):
                s = state()
                c, sn = math.cos(s["yaw"]), math.sin(s["yaw"])
                rec.append(dict(t=t, v_cmd=vc, w_cmd=wc, v_fwd=c * s["vn"] + sn * s["ve"],
                                v_right=-sn * s["vn"] + c * s["ve"], speed=math.hypot(s["vn"], s["ve"]),
                                yaw=s["yaw"], track=math.atan2(s["ve"], s["vn"]), w=s["w"], pitch=s["pitch"]))
                client.moveByVelocityZBodyFrameAsync(vc, 0.0, args.altitude, DT * 3, api.DrivetrainType.MaxDegreeOfFreedom,
                                                     api.YawMode(True, -math.degrees(wc)), vehicle_name=v)
                if lock:
                    client.simContinueForTime(DT)
                else:
                    time.sleep(DT)
                t += DT
        if lock:
            client.simPause(False)
        client.hoverAsync(vehicle_name=v)
        return {k: np.array([r[k] for r in rec]) for k in rec[0]}

    A = run([(0.5, 0.0, 0.0), (4.0, 3.0, 0.0), (4.0, 0.0, 0.0)])
    B = run([(0.5, 0.0, 0.0), (2.0, 0.0, WMAX), (1.5, 0.0, 0.0)])
    C = run([(4.0, 2.0, 0.0), (2.5, 2.0, WMAX), (1.5, 2.0, 0.0)])

    # ------------------------------------------------------------------ analysis
    t = A["t"]
    t0 = 0.5
    sel = (t >= t0) & (t < 4.5)
    ta, va = t[sel] - t0, A["v_fwd"][sel]
    vss = float(np.mean(va[-10:]))
    acc = (va[3:] - va[:-3]) / (3 * DT)
    a_max = float(np.max(acc[: int(2.0 / DT)]))
    t63, t90 = first_time(va, 0.632 * vss, ta), first_time(va, 0.9 * vss, ta)
    selb = t >= 4.5
    tb, vb = t[selb] - 4.5, A["v_fwd"][selb]
    stop = np.where(vb <= 0.3)[0]
    t_stop = float(tb[stop[0]]) if len(stop) else float("nan")
    dec = (vb[:-3] - vb[3:]) / (3 * DT)
    d_max = float(np.max(dec[: int(2.0 / DT)]))

    tb2, wb = B["t"][B["t"] >= 0.5] - 0.5, B["w"][B["t"] >= 0.5]
    wss = float(np.mean(wb[int(1.0 / DT):int(2.0 / DT)]))
    w63 = first_time(wb, 0.632 * wss, tb2) if wss > 0.1 else float("nan")

    tc = C["t"]
    turn = (tc >= 4.0) & (tc < 6.5)
    yaw_u = np.unwrap(C["yaw"])
    trk_u = np.unwrap(C["track"])
    d_head = -(yaw_u[turn][-1] - yaw_u[turn][0])                 # left turn = heading decreases (clockwise yaw)
    d_trk = -(trk_u[turn][-1] - trk_u[turn][0])
    eff = d_trk / d_head if abs(d_head) > 1e-3 else float("nan")
    slip = float(np.max(np.abs(C["v_right"][turn])))
    spd = float(np.mean(C["speed"][turn]))
    radius = spd / max(abs(d_head) / 2.5, 1e-6)

    k = DT / (0.3 + DT)
    m_t63 = next(n for n in range(1, 100) if 1 - (1 - k) ** n >= 0.632) * DT
    m_t90 = next(n for n in range(1, 100) if 1 - (1 - k) ** n >= 0.9) * DT
    print("\n==================== response comparison ====================")
    print(f"{'quantity':<46}{'2D training model':>20}{'this drone':>14}")
    rows = [
        ("speed command 3 m/s: time to 63 % (s)", f"{m_t63:.1f}", f"{t63:.1f}"),
        ("speed command 3 m/s: time to 90 % (s)", f"{m_t90:.1f}", f"{t90:.1f}"),
        ("steady speed reached (m/s)", "3.0", f"{vss:.2f}"),
        ("peak acceleration from rest (m/s^2)", f"{3.0 / 0.3:.0f}", f"{a_max:.1f}"),
        ("braking 3 -> 0: time to < 0.3 m/s (s)", "~1.6", f"{t_stop:.1f}"),
        ("peak deceleration (m/s^2)", "~10", f"{d_max:.1f}"),
        ("yaw-rate command 1.5 rad/s: steady (rad/s)", "1.5", f"{wss:.2f}"),
        ("yaw rate: time to 63 % (s)", f"{m_t63:.1f}", f"{w63:.1f}"),
        ("turn at 2 m/s: track turned / heading turned", "1.00", f"{eff:.2f}"),
        ("turn at 2 m/s: peak sideways speed (m/s)", "0.0", f"{slip:.2f}"),
        ("turn at 2 m/s: turn radius (m)", f"{2.0 / 1.5:.1f}", f"{radius:.1f}"),
    ]
    for q, a, b in rows:
        print(f"{q:<46}{a:>20}{b:>14}")
    print("\nHow to read it: acceleration/braking far below the model and a track-turned/heading-turned ratio well below 1.00"
          "\nmean the drone cannot turn as sharply as the policy expects -- it slides while the camera yaws away.")
    if np.isfinite(a_max) and a_max > 0:
        print(f"Largest speed at which this drone can still follow the model's full yaw rate (v = a_lateral / w, a_lateral ~ peak accel):"
              f" about {a_max / WMAX:.1f} m/s")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sysid.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "t", "v_cmd", "w_cmd", "v_fwd", "v_right", "speed", "yaw_rad", "track_rad", "w_left", "pitch_deg"])
        for name, D in (("A", A), ("B", B), ("C", C)):
            for i in range(len(D["t"])):
                w.writerow([name] + [round(float(D[k][i]), 4) for k in
                                     ("t", "v_cmd", "w_cmd", "v_fwd", "v_right", "speed", "yaw", "track", "w", "pitch")])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(11, 7))
        ax[0, 0].plot(A["t"], A["v_cmd"], "k--", label="command")
        ax[0, 0].plot(A["t"], A["v_fwd"], label="forward speed")
        ax[0, 0].set_title("A: speed step then brake")
        ax[0, 0].legend()
        ax[0, 1].plot(B["t"], B["w_cmd"], "k--", label="command (rad/s, left +)")
        ax[0, 1].plot(B["t"], B["w"], label="measured yaw rate")
        ax[0, 1].set_title("B: yaw step at hover")
        ax[0, 1].legend()
        ax[1, 0].plot(C["t"], np.degrees(np.unwrap(C["yaw"])), label="heading (deg, clockwise +)")
        ax[1, 0].plot(C["t"], np.degrees(np.unwrap(C["track"])), label="ground track (deg)")
        ax[1, 0].axvspan(4.0, 6.5, color="0.9")
        ax[1, 0].set_title("C: turn at 2 m/s (shaded = yaw command on)")
        ax[1, 0].legend()
        ax[1, 1].plot(C["t"], C["v_fwd"], label="forward speed")
        ax[1, 1].plot(C["t"], C["v_right"], label="sideways speed (right +)")
        ax[1, 1].set_title("C: speed components")
        ax[1, 1].legend()
        for a in ax.ravel():
            a.set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "sysid.png"), dpi=110)
        print(f"saved {os.path.join(args.out, 'sysid.csv')} and sysid.png")
    except Exception as e:
        print("(plot skipped:", e, ")")


if __name__ == "__main__":
    main()