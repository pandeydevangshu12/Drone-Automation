"""
List what exists in the running AirSim map so obstacle test scenarios can be built from real objects.

    python airsim_scene_probe.py --vehicle Drone1
    python airsim_scene_probe.py --vehicle Drone1 --top 40 --regex ".*Cube.*"

Prints: the drone's pose, the spawnable assets (names that look like basic shapes / obstacles), and the scene objects
nearest to the drone with their positions (AirSim world frame: x north, y east, z down, metres) and scale.
Paste the output back so scenarios can be written against the real names and sizes in your map.
"""
import argparse
import math
import re

import airsim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", default="Drone1")
    ap.add_argument("--regex", default=".*")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    c = airsim.MultirotorClient()
    c.confirmConnection()
    v = args.vehicle
    p = c.simGetVehiclePose(vehicle_name=v).position
    print(f"drone pose: N {p.x_val:.2f}  E {p.y_val:.2f}  D {p.z_val:.2f}")

    try:
        assets = c.simListAssets()
        shape = [a for a in assets if re.search(r"cube|cylinder|sphere|cone|pillar|column|tree|wall|block|box|rock", a, re.I)]
        print(f"\nspawnable assets: {len(assets)} total, {len(shape)} look like obstacles")
        for a in shape[:40]:
            print("   ", a)
        if not shape:
            print("   first 25 assets:", assets[:25])
    except Exception as e:
        print("simListAssets failed:", repr(e))

    try:
        names = c.simListSceneObjects(args.regex)
    except Exception as e:
        print("simListSceneObjects failed:", repr(e))
        return
    rows = []
    for n in names:
        try:
            pose = c.simGetObjectPose(n).position
            if any(math.isnan(x) for x in (pose.x_val, pose.y_val, pose.z_val)):
                continue
            try:
                s = c.simGetObjectScale(n)
                scale = f"{s.x_val:.1f}x{s.y_val:.1f}x{s.z_val:.1f}"
            except Exception:
                scale = "n/a"
            d = math.hypot(pose.x_val - p.x_val, pose.y_val - p.y_val)
            rows.append((d, n, pose, scale))
        except Exception:
            continue
    rows.sort(key=lambda r: r[0])
    print(f"\n{len(names)} scene objects match, {len(rows)} have a valid pose. Nearest {args.top}:")
    print(f"{'dist m':>7}  {'north':>8} {'east':>8} {'down':>7}  {'scale':<16} name")
    for d, n, pose, scale in rows[:args.top]:
        print(f"{d:>7.1f}  {pose.x_val:>8.1f} {pose.y_val:>8.1f} {pose.z_val:>7.1f}  {scale:<16} {n}")


if __name__ == "__main__":
    main()
