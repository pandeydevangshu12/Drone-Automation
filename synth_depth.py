"""
Render a depth image of the 2D AvoidEnv scene as a pinhole camera would see it.

Obstacles are vertical pillars of infinite height and the arena has infinite walls, plus an optional flat floor
(cam_h metres below the camera). A camera pitch can be applied, so you can see what a nose-down drone does to
the depth band (the floor starts to look like an obstacle unless the adapter compensates for the pitch).

Used by adapter_in_loop_test.py and by fake_airsim.py. Not needed on the real drone.
"""
import math

import numpy as np

from depth_adapter import FOV_DEG


def ray_ranges(pos, ang_world, centers, radii, arena=20.0):
    """Horizontal-plane distance to the nearest pillar / wall along each world angle (any array shape)."""
    shp = ang_world.shape
    d = np.stack([np.cos(ang_world).ravel(), np.sin(ang_world).ravel()], axis=1)
    o = np.asarray(pos, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(d[:, 0] > 1e-9, (arena - o[0]) / d[:, 0], np.where(d[:, 0] < -1e-9, -o[0] / d[:, 0], np.inf))
        ty = np.where(d[:, 1] > 1e-9, (arena - o[1]) / d[:, 1], np.where(d[:, 1] < -1e-9, -o[1] / d[:, 1], np.inf))
    t = np.minimum(tx, ty)
    if len(radii):
        oc = o - centers
        b = d @ oc.T
        c = (oc ** 2).sum(1) - radii ** 2
        disc = b * b - c
        tc = -b - np.sqrt(np.maximum(disc, 0.0))
        tc = np.where((disc >= 0) & (tc > 0), tc, np.inf)
        t = np.minimum(t, tc.min(axis=1))
    return t.reshape(shp)


def render_depth(pos, yaw, centers, radii, width=256, height=144, fov_deg=FOV_DEG, kind="planar",
                 cam_h=1.5, pitch_deg=0.0, ground=True, arena=20.0, noise=0.0, rng=None):
    """
    pos, yaw : camera position (x, y) and heading (rad, CCW, training convention)
    pitch_deg: + = nose up
    returns  : (height, width) float32 depth in metres (planar z-depth, or perspective ray length)
    """
    f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    u = np.arange(width)[None, :] * np.ones((height, 1))
    v = np.arange(height)[:, None] * np.ones((1, width))
    x = (u - width / 2.0) / f                    # right  (per unit forward distance)
    y = (v - height / 2.0) / f                   # down
    p = math.radians(pitch_deg)
    hf = math.cos(p) + y * math.sin(p)           # horizontal-forward component of the pixel ray
    up = math.sin(p) - y * math.cos(p)           # upward component
    az = np.arctan2(-x, hf)                      # azimuth relative to heading, + = left
    R = ray_ranges(pos, yaw + az, centers, radii, arena)
    t = R / np.maximum(np.sqrt(hf ** 2 + x ** 2), 1e-9)      # z-depth of the pillar / wall hit
    if ground:
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = np.where(up < -1e-9, cam_h / np.maximum(-up, 1e-9), np.inf)
        t = np.minimum(t, tg)
    if kind != "planar":
        t = t * np.sqrt(1.0 + x ** 2 + y ** 2)
    if noise and rng is not None:
        t = t * (1.0 + noise * rng.standard_normal(t.shape))
    return t.astype(np.float32)
