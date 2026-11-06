"""Offline tests for depth representation, ray ordering, and invalid data handling."""
import numpy as np

from depth_adapter import MAX_RANGE, N_RAYS, depth_to_rays, frame_health, ray_geometry


def main():
    flat = np.full((144, 256), 4.0, dtype=np.float32)
    planar, conf = depth_to_rays(flat, kind="planar")
    perspective, _ = depth_to_rays(flat, kind="perspective")
    assert planar.shape == (N_RAYS,) and perspective.shape == (N_RAYS,)
    assert np.allclose(perspective, 4.0)
    assert planar[0] > planar[N_RAYS // 2] and planar[-1] > planar[N_RAYS // 2]
    assert frame_health(planar, conf)

    _, cols, _ = ray_geometry(256)
    def mark(image, col, value):
        lo, hi = max(0, col - 2), min(image.shape[1], col + 3)
        image[70:74, lo:hi] = value

    right = flat.copy(); mark(right, int(cols[0]), 1.0)
    left = flat.copy(); mark(left, int(cols[-1]), 1.0)
    centre = flat.copy(); mark(centre, int(cols[N_RAYS // 2]), 0.5)
    rr, _ = depth_to_rays(right)
    lr, _ = depth_to_rays(left)
    cr, _ = depth_to_rays(centre)
    assert rr[0] < rr[-1], "ray 0 must be right-most"
    assert lr[-1] < lr[0], "ray 31 must be left-most"
    assert cr[N_RAYS // 2] < cr[0]

    invalid = np.full((144, 256), np.nan, dtype=np.float32)
    invalid[70:74, 10] = 0.0
    invalid[70:74, 20] = np.inf
    rays, conf = depth_to_rays(invalid)
    assert np.all(rays == MAX_RANGE) and not frame_health(rays, conf)
    try:
        depth_to_rays(flat, kind="unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown depth kind was accepted")
    try:
        depth_to_rays(np.empty((0, 0)))
    except ValueError:
        pass
    else:
        raise AssertionError("empty depth image was accepted")
    print("Depth tests: PASS")


if __name__ == "__main__":
    main()
