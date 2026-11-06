"""
Depth image -> the 32 'rays' the PPO policy was trained on.

The policy expects, for 32 horizontal directions spread evenly over a 66 degree field of view:
the distance (metres) to the nearest obstacle in the horizontal plane, clipped at 8 m, where
index 0 is the RIGHT-most ray and index 31 the LEFT-most ray (training angles run -33 -> +33 deg, + = left).

This module turns any depth image (AirSim, a real depth camera, a monocular depth network scaled to metres)
into that vector. It is pure numpy so it can be tested without any simulator or hardware.

Steps
  1. pick a thin band of image rows around the HORIZON (shifted by the drone's pitch, so a nose-down drone does
     not start 'seeing' the floor as an obstacle)
  2. for each of the 32 ray angles take the matching image column(s) and the NEAREST valid depth in the band
  3. convert to horizontal-plane range:
        planar depth (z along the optical axis, e.g. AirSim DepthPlanar):  range = z / cos(ray angle)
        perspective depth (distance along the pixel ray):                   range = depth
  4. invalid pixels (NaN, <= min_valid) are ignored; a column with no valid pixel, or a distance beyond the
     sensor range, becomes max_range (8 m) -- the same 'no return -> far' rule the retrained model was trained on
"""
import math

import numpy as np

N_RAYS = 32
MAX_RANGE = 8.0
FOV_DEG = 66.0


def ray_geometry(width, fov_deg=FOV_DEG, n_rays=N_RAYS):
    """Ray angles (rad, + = left, index 0 = right-most), their image columns, and the focal length in pixels."""
    fov = math.radians(fov_deg)
    f = (width / 2.0) / math.tan(fov / 2.0)
    ang = np.linspace(-fov / 2.0, fov / 2.0, n_rays)
    cols = np.clip(np.round(width / 2.0 - f * np.tan(ang)).astype(int), 0, width - 1)
    return ang, cols, f


def depth_to_rays(depth, fov_deg=FOV_DEG, kind="planar", pitch_deg=0.0, band_deg=1.5,
                  n_rays=N_RAYS, max_range=MAX_RANGE, min_valid=0.05, col_halfwidth=1):
    """
    depth      : (H, W) array in metres
    kind       : "planar" (z-depth) or "perspective" (distance along the pixel ray)
    pitch_deg  : drone/camera pitch, + = nose UP (AirSim convention). Used to keep the band on the true horizon.
    band_deg   : half-height of the row band in degrees (1.5 deg ~ the vertical slice the 2D policy assumes)
    returns    : rays (n_rays,) float32 in [0, max_range], conf (n_rays,) float32 = fraction of valid pixels
    """
    if kind not in ("planar", "perspective"):
        raise ValueError(f"kind must be 'planar' or 'perspective', got {kind!r}")
    if not np.isfinite(fov_deg) or not (0.0 < fov_deg < 180.0):
        raise ValueError(f"fov_deg must be finite and in (0, 180), got {fov_deg!r}")
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("depth must be a non-empty 2-D image")
    H, W = depth.shape
    ang, cols, f = ray_geometry(W, fov_deg, n_rays)

    horizon = H / 2.0 + f * math.tan(math.radians(pitch_deg))     # nose up -> horizon moves down the image
    half = max(1, int(round(f * math.tan(math.radians(band_deg)))))
    r0 = int(np.clip(round(horizon) - half, 0, H - 1))
    r1 = int(np.clip(round(horizon) + half + 1, r0 + 1, H))
    band = depth[r0:r1, :]

    valid = np.isfinite(band) & (band > min_valid)
    col_min = np.where(valid, band, np.inf).min(axis=0)            # nearest valid return per column
    if col_halfwidth > 0:                                          # be conservative: nearest of neighbouring columns
        pad = np.pad(col_min, col_halfwidth, mode="edge")
        col_min = np.min(np.stack([pad[i:i + W] for i in range(2 * col_halfwidth + 1)]), axis=0)
    z = col_min[cols]
    has = np.isfinite(z)

    rng = z / np.cos(ang) if kind == "planar" else z
    rng = np.where(has, rng, max_range)                            # nothing valid -> far
    rays = np.clip(rng, 0.0, max_range).astype(np.float32)
    conf = valid.mean(axis=0)[cols].astype(np.float32)
    return rays, conf


def frame_health(rays, conf, min_conf=0.3):
    """Cheap sanity check on a frame: True if it looks usable."""
    rays = np.asarray(rays)
    conf = np.asarray(conf)
    return bool(rays.size == N_RAYS and conf.size == N_RAYS and
                np.isfinite(rays).all() and np.isfinite(conf).all() and
                ((rays >= 0.0) & (rays <= MAX_RANGE)).all() and
                conf.mean() >= min_conf)
