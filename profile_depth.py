"""
Where do the ~250 ms per depth frame go?  Run with AirSim open:

    python profile_depth.py --vehicle Drone1
    python profile_depth.py --fake            # logic check only, timings are meaningless

It times each stage separately (RPC round trip, image capture + transfer, list->numpy conversion, adapter),
so you can see whether the cost is the game's image capture, the data transfer/decoding, or your own code.
"""
import argparse
import statistics
import time

import numpy as np

from depth_adapter import depth_to_rays


def timeit(fn, n):
    ts, out = [], None
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return statistics.mean(ts), ts[int(0.95 * (len(ts) - 1))], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", default="Drone1")
    ap.add_argument("--camera", default="front_center")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()

    if args.fake:
        from fake_airsim import FakeAPI as api, FakeClient
        client = FakeClient()
    else:
        import airsim as api
        client = api.MultirotorClient()
    client.confirmConnection()
    v, cam, n = args.vehicle, args.camera, args.n

    def depth_req(float_pixels=True, compress=False, kind=None):
        return api.ImageRequest(cam, kind if kind is not None else api.ImageType.DepthPlanar, float_pixels, compress)

    rows = []
    m, p, _ = timeit(lambda: client.getMultirotorState(vehicle_name=v), n)
    rows.append(("getMultirotorState (pure RPC round trip)", m, p))
    m, p, _ = timeit(lambda: client.simGetCollisionInfo(vehicle_name=v), n)
    rows.append(("simGetCollisionInfo (pure RPC round trip)", m, p))

    m, p, resp = timeit(lambda: client.simGetImages([depth_req()], vehicle_name=v)[0], n)
    rows.append(("simGetImages DepthPlanar float  (what the env uses)", m, p))
    W, H = resp.width, resp.height
    npx = len(resp.image_data_float)

    m, p, arr = timeit(lambda: np.asarray(resp.image_data_float, dtype=np.float32).reshape(H, W), n)
    rows.append(("  list -> numpy conversion of that frame", m, p))
    m, p, _ = timeit(lambda: depth_to_rays(arr), n)
    rows.append(("  depth_to_rays adapter", m, p))

    try:
        m, p, _ = timeit(lambda: client.simGetImages([depth_req(kind=api.ImageType.Scene, float_pixels=False,
                                                                compress=True)], vehicle_name=v)[0], n)
        rows.append(("simGetImages Scene RGB, PNG compressed", m, p))
        m, p, _ = timeit(lambda: client.simGetImages([depth_req(kind=api.ImageType.Scene, float_pixels=False,
                                                                compress=False)], vehicle_name=v)[0], n)
        rows.append(("simGetImages Scene RGB, uncompressed", m, p))
    except Exception as e:
        rows.append((f"Scene image test skipped ({e!r})", float("nan"), float("nan")))

    print(f"\ndepth frame: {W}x{H} = {npx} floats = about {npx * 4 / 1024:.0f} KB of raw data per frame\n")
    print(f"{'stage':<54}{'mean ms':>9}{'p95 ms':>9}")
    for name, m, p in rows:
        print(f"{name:<54}{m:>9.1f}{p:>9.1f}")
    rpc = rows[0][1]
    img = rows[2][1]
    conv = rows[3][1]
    print("\nHow to read this:")
    print(f" - Pure RPC is {rpc:.0f} ms. If that alone is large (> 40 ms), the simulator's game thread is busy"
          " (rendering at a high resolution, or the window is minimised / throttled).")
    print(f" - The depth call costs {img - rpc:+.0f} ms more than a plain RPC. If the Scene PNG row is much cheaper, the cost is"
          " moving and decoding the raw float depth (the old msgpack in the airsim client is slow): use a smaller image"
          " (128x72 is enough for 32 rays) in settings.json.")
    print(f" - list->numpy conversion {conv:.1f} ms and adapter are small; if they are not, tell me.")


if __name__ == "__main__":
    main()
