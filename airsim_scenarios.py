"""
Spawn pillars with KNOWN positions and radii in AirSim, so obstacle tests are repeatable and clearance can be
measured against ground truth.

    python airsim_scenarios.py --list
    python airsim_scenarios.py --survive-test              # does client.reset() delete spawned objects? (run once)
    python airsim_scenarios.py --scenario single           # pillar on the straight path to a goal 12 m north
    python airsim_scenarios.py --clear
    python airsim_scenarios.py --clearance traj.csv --scenario-file scenarios/scenario_single.json

How it works
  * Positions are metres (north, east) relative to the pose the drone has right after client.reset() -- the same
    place every episode starts from. Use the goal printed for each scenario with your evaluator (e.g. --goals "12,0").
  * The Cylinder asset's size is not documented, so the script MEASURES it: it spawns one pillar at a known distance,
    reads the depth camera and derives the real radius (radius = distance - depth at the image centre), then scales
    every pillar to the radius you ask for. Pillars are very tall (spanning the flight altitude).
  * It writes scenarios/scenario_<name>.json (absolute positions + radii) for the clearance report.

Written against the AirSim API from its documentation, not yet run against your build: if a step fails, the message
says which call, and the --survive-test / calibration printouts show what the simulator actually does.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np

# (north, east, radius) relative to the start pose; goal = (north, east) relative to the start pose
SCENARIOS = {
    "single":     dict(goal=(12.0, 0.0), pillars=[(6.0, 0.0, 0.8)]),
    "offset1":    dict(goal=(12.0, 0.0), pillars=[(6.0, 1.0, 0.8)]),
    "offset2":    dict(goal=(12.0, 0.0), pillars=[(6.0, 2.0, 0.8)]),
    "gap_wide":   dict(goal=(12.0, 0.0), pillars=[(6.0, -2.5, 0.8), (6.0, 2.5, 0.8)]),      # 3.4 m opening
    "gap_narrow": dict(goal=(12.0, 0.0), pillars=[(6.0, -1.5, 0.8), (6.0, 1.5, 0.8)]),      # 1.4 m opening
    "slalom":     dict(goal=(15.0, 0.0), pillars=[(4.0, 1.0, 0.7), (8.0, -1.0, 0.7), (12.0, 1.0, 0.7)]),
    "cluster":    dict(goal=(15.0, 0.0), pillars=None),      # random 9 pillars in the corridor (seeded below)
}
HEIGHT_SCALE = 8.0


def cluster_pillars(seed=0, n=9):
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n:
        nn, ee, r = rng.uniform(3.0, 12.5), rng.uniform(-4.0, 4.0), rng.uniform(0.5, 1.1)
        if all(math.hypot(nn - a, ee - b) > r + rr + 1.2 for a, b, rr in out):
            out.append((round(nn, 2), round(ee, 2), round(r, 2)))
    return out


def get_scenario(name):
    s = dict(SCENARIOS[name])
    if s["pillars"] is None:
        s["pillars"] = cluster_pillars()
    return s


def anchor_pose(client, api, vehicle):
    client.reset()
    time.sleep(0.5)
    p = client.simGetVehiclePose(vehicle_name=vehicle).position
    return float(p.x_val), float(p.y_val), float(p.z_val)


def depth_center(client, api, vehicle, camera="front_center"):
    r = client.simGetImages([api.ImageRequest(camera, api.ImageType.DepthPlanar, True, False)], vehicle_name=vehicle)[0]
    img = np.asarray(r.image_data_float, dtype=np.float32).reshape(r.height, r.width)
    H, W = img.shape
    band = img[H // 2 - 2:H // 2 + 3, W // 2 - 3:W // 2 + 4]
    return float(np.nanmedian(band))


def camera_x(client, api, vehicle, camera, fallback):
    try:
        return float(client.simGetCameraInfo(camera, vehicle_name=vehicle).pose.position.x_val)
    except Exception:
        return fallback


def spawn(client, api, name, asset, x, y, z, sxy, sz):
    pose = api.Pose(api.Vector3r(x, y, z), api.to_quaternion(0.0, 0.0, 0.0))
    return client.simSpawnObject(name, asset, pose, api.Vector3r(sxy, sxy, sz), False)


def calibrate_radius(client, api, vehicle, anchor, asset, camera="front_center", dist=6.0):
    """Radius of the asset at scale 1 (xy), measured with the depth camera."""
    x0, y0, z0 = anchor
    fly = api.Pose(api.Vector3r(x0, y0, z0 - 2.0), api.to_quaternion(0.0, 0.0, 0.0))
    client.simSetVehiclePose(fly, True, vehicle_name=vehicle)
    time.sleep(0.6)
    cx = camera_x(client, api, vehicle, camera, fallback=x0 + 0.25)
    name = spawn(client, api, "calib_pillar", asset, x0 + dist, y0, z0, 1.0, HEIGHT_SCALE)
    time.sleep(0.6)
    try:
        z = depth_center(client, api, vehicle, camera)
    finally:
        try:
            client.simDestroyObject(name)
        except Exception:
            pass
    r1 = (x0 + dist - cx) - z
    return r1, z


def clear(client):
    names = client.simListSceneObjects("pillar_.*|calib_.*")
    for n in names:
        client.simDestroyObject(n)
    return len(names)


def build(client, api, vehicle, scen_name, asset, outdir):
    s = get_scenario(scen_name)
    clear(client)
    anchor = anchor_pose(client, api, vehicle)
    r1, zc = calibrate_radius(client, api, vehicle, anchor, asset)
    print(f"calibration: asset '{asset}' at scale 1 has radius {r1:.2f} m (centre depth read {zc:.2f} m)")
    if not (0.05 < r1 < 5.0):
        raise RuntimeError("calibration gave an implausible radius -- is the depth camera name right "
                           "('front_center') and is the drone facing north?")
    x0, y0, z0 = anchor
    pillars = []
    for i, (n, e, r) in enumerate(s["pillars"]):
        spawn(client, api, f"pillar_{i}", asset, x0 + n, y0 + e, z0, r / r1, HEIGHT_SCALE)
        pillars.append(dict(id=i, north=x0 + n, east=y0 + e, radius=r))
    anchor = anchor_pose(client, api, vehicle)       # drone back at the start pose
    info = dict(scenario=scen_name, anchor=dict(north=x0, east=y0, down=z0), goal_rel=list(s["goal"]),
                goal_abs=[x0 + s["goal"][0], y0 + s["goal"][1]], pillars=pillars, calibrated_radius_scale1=r1)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"scenario_{scen_name}.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"spawned {len(pillars)} pillar(s). Use goal {s['goal'][0]:g},{s['goal'][1]:g}  e.g. --goals \"{s['goal'][0]:g},{s['goal'][1]:g}\"")
    print(f"saved {path}")
    return info


def survive_test(client, api, vehicle, asset):
    clear(client)
    x0, y0, z0 = anchor_pose(client, api, vehicle)
    spawn(client, api, "pillar_test", asset, x0 + 5, y0, z0, 1.0, HEIGHT_SCALE)
    before = client.simListSceneObjects("pillar_.*")
    client.reset()
    time.sleep(1.0)
    after = client.simListSceneObjects("pillar_.*")
    print(f"objects before reset: {before}   after reset: {after}")
    print("RESULT:", "spawned objects SURVIVE client.reset()" if after else
          "client.reset() DELETES spawned objects -> the evaluator must respawn the scenario before every episode")
    clear(client)


def clearance(scenario_file, traj_csv, ncol=None, ecol=None):
    sc = json.load(open(scenario_file))
    rows = list(csv.DictReader(open(traj_csv)))
    if not rows:
        print("empty trajectory file")
        return
    keys = list(rows[0].keys())

    def find(cands, given):
        if given:
            return given
        low = {k.lower(): k for k in keys}
        for c in cands:
            if c in low:
                return low[c]
        for k in keys:
            if any(k.lower().startswith(c) for c in cands):
                return k
        raise KeyError(f"could not find a column among {cands} in {keys}; pass --ncol/--ecol")

    nc = find(["north", "n", "pos_n", "x"], ncol)
    ec = find(["east", "e", "pos_e", "y"], ecol)
    epc = next((k for k in keys if k.lower() in ("episode", "ep", "episode_id")), None)
    pil = [(p["north"], p["east"], p["radius"]) for p in sc["pillars"]]
    per = {}
    for r in rows:
        n, e = float(r[nc]), float(r[ec])
        gap = min(math.hypot(n - a, e - b) - rr for a, b, rr in pil)
        key = r[epc] if epc else "all"
        per[key] = min(per.get(key, 1e9), gap)
    print(f"closest approach to a pillar SURFACE (drone centre -> surface, metres), columns {nc}/{ec}:")
    for k, v in per.items():
        print(f"  episode {k}: {v:.2f} m {'  <-- inside the 0.5 m training collision radius' if v < 0.5 else ''}")
    vals = list(per.values())
    print(f"min {min(vals):.2f} m, mean {sum(vals) / len(vals):.2f} m over {len(vals)} episode(s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", default="Drone1")
    ap.add_argument("--asset", default="Cylinder")
    ap.add_argument("--scenario", choices=list(SCENARIOS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--survive-test", action="store_true")
    ap.add_argument("--out", default="scenarios")
    ap.add_argument("--clearance", metavar="TRAJ_CSV")
    ap.add_argument("--scenario-file")
    ap.add_argument("--ncol")
    ap.add_argument("--ecol")
    args = ap.parse_args()

    if args.list:
        for k in SCENARIOS:
            s = get_scenario(k)
            print(f"{k:<11} goal {s['goal']}  pillars (north, east, radius): {s['pillars']}")
        return
    if args.clearance:
        if not args.scenario_file:
            ap.error("--clearance needs --scenario-file")
        clearance(args.scenario_file, args.clearance, args.ncol, args.ecol)
        return

    import airsim as api
    client = api.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True, vehicle_name=args.vehicle)
    if args.clear:
        print("removed", clear(client), "object(s)")
    elif args.survive_test:
        survive_test(client, api, args.vehicle, args.asset)
    elif args.scenario:
        build(client, api, args.vehicle, args.scenario, args.asset, args.out)
    else:
        ap.error("choose --scenario, --list, --clear, --survive-test or --clearance")


if __name__ == "__main__":
    main()