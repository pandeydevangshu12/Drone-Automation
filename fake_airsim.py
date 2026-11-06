"""
A stand-in for the AirSim Python API, built on the 2D simulator, so the whole AirSim pipeline
(airsim_env.py, airsim_test.py, depth_adapter.py) can be dry-run WITHOUT AirSim installed or running.

It speaks AirSim's conventions (NED coordinates, clockwise-positive yaw, body-frame velocity commands, depth images,
collision timestamps) while the physics underneath is the 2D training simulator (first-order lag, pillar scene).
It is only a consistency test: it verifies that the wrapper's frame conversions, ray ordering and signs agree with
the training convention. It cannot reveal how the REAL AirSim behaves -- use `airsim_test.py --check` for that.

Mapping: NED north = training x, NED east = -training y, NED yaw = -training yaw.
"""
import math

import numpy as np

from avoid_env import DT, VMAX, TAU, ARENA
from synth_depth import render_depth

DRONE_R_FAKE = 0.3


class _Future:
    def join(self, *a, **k):
        return self


class _Vec:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x_val, self.y_val, self.z_val = x, y, z


class _Quat:
    def __init__(self, w, x, y, z):
        self.w_val, self.x_val, self.y_val, self.z_val = w, x, y, z


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _ImageType:
    Scene, DepthPlanar, DepthPerspective = 0, 1, 2


class _Drivetrain:
    MaxDegreeOfFreedom, ForwardOnly = 0, 1


class _YawMode:
    def __init__(self, is_rate=True, yaw_or_rate=0.0):
        self.is_rate, self.yaw_or_rate = is_rate, yaw_or_rate


def _image_request(camera_name, image_type, pixels_as_float=False, compress=True):
    return _Obj(camera_name=camera_name, image_type=image_type, pixels_as_float=pixels_as_float, compress=compress)


def _to_eularian_angles(q):                       # identical maths to airsim.to_eularian_angles
    z, y, x, w = q.z_val, q.y_val, q.x_val, q.w_val
    ysqr = y * y
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + ysqr))
    t2 = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(t2)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (ysqr + z * z))
    return pitch, roll, yaw


class FakeAPI:
    """Drop-in for `import airsim` as far as airsim_env.py needs it."""
    ImageType = _ImageType
    DrivetrainType = _Drivetrain
    YawMode = _YawMode
    ImageRequest = staticmethod(_image_request)
    to_eularian_angles = staticmethod(_to_eularian_angles)


class FakeClient:
    def __init__(self, goal_hint=(15.0, 0.0), n_pillars=10, pitch_gain=0.0, width=128, height=72,
                 fov_deg=66.0, cam_h=1.5, seed=0):
        self.goal_hint, self.n_pillars, self.pitch_gain = goal_hint, n_pillars, pitch_gain
        self.width, self.height, self.fov_deg, self.cam_h = width, height, fov_deg, cam_h
        self._resets = 0
        self.seed = seed
        self.t = 0.0
        self.z_ned = -2.0
        self._layout_and_state()

    # ---- scene -----------------------------------------------------------------
    def _layout_and_state(self):
        rng = np.random.RandomState(self.seed * 1000 + self._resets)
        n_e, e_e = self.goal_hint
        for _ in range(500):
            centers = rng.uniform(1.0, ARENA - 1.0, size=(self.n_pillars, 2))
            radii = rng.uniform(0.5, 1.2, size=self.n_pillars)
            # NED goal offset (n, e) -> training offset (n, -e)
            lo_x, hi_x = 2.0 - min(n_e, 0), ARENA - 2.0 - max(n_e, 0)
            lo_y, hi_y = 2.0 - min(-e_e, 0), ARENA - 2.0 - max(-e_e, 0)
            if lo_x > hi_x or lo_y > hi_y:
                raise ValueError("goal offset does not fit in the 20x20 m fake arena")
            start = np.array([rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)])
            goal = start + np.array([n_e, -e_e])
            gs = np.linalg.norm(centers - start, axis=1) - radii
            gg = np.linalg.norm(centers - goal, axis=1) - radii
            if (gs > 1.5).all() and (gg > 1.5).all():
                break
        self.centers, self.radii = centers, radii
        self.pos = start.copy()          # training coordinates
        self.yaw = 0.0                   # training yaw (CCW); 0 = facing +x = north
        self.v = self.w = 0.0
        self.collided, self.col_stamp = False, 0

    # ---- connection / lifecycle ----------------------------------------------------
    def confirmConnection(self):
        return True

    def reset(self):
        self._resets += 1
        self._layout_and_state()

    def enableApiControl(self, *a, **k):
        return None

    def armDisarm(self, *a, **k):
        return True

    def takeoffAsync(self, *a, **k):
        return _Future()

    def moveToZAsync(self, *a, **k):
        return _Future()

    def hoverAsync(self, *a, **k):
        return _Future()

    def landAsync(self, *a, **k):
        return _Future()

    def rotateToYawAsync(self, yaw, *a, **k):
        self.yaw = -math.radians(yaw)    # AirSim yaw is clockwise-positive
        return _Future()

    # ---- control -------------------------------------------------------------------
    def moveByVelocityZBodyFrameAsync(self, vx, vy, z, duration, drivetrain, yaw_mode, vehicle_name=""):
        """Advance one control step (DT) of the 2D unicycle with first-order lag."""
        if not self.collided:
            v_cmd = float(vx)
            w_cmd = -math.radians(yaw_mode.yaw_or_rate)    # clockwise deg/s -> training CCW rad/s
            k = DT / (TAU + DT)
            self.v += k * (v_cmd - self.v)
            self.w += k * (w_cmd - self.w)
            self.yaw += self.w * DT
            self.pos = self.pos + self.v * DT * np.array([math.cos(self.yaw), math.sin(self.yaw)])
            gap = float((np.linalg.norm(self.centers - self.pos, axis=1) - self.radii).min())
            wall = (self.pos < DRONE_R_FAKE).any() or (self.pos > ARENA - DRONE_R_FAKE).any()
            if gap < DRONE_R_FAKE or wall:
                self.collided, self.col_stamp = True, self.col_stamp + 1
                self.v = self.w = 0.0
        self.t += DT
        return _Future()

    # ---- sensing -------------------------------------------------------------------
    def getMultirotorState(self, vehicle_name=""):
        psi = -self.yaw                                    # NED yaw (clockwise +)
        th = math.radians(-self.pitch_gain * self.v / VMAX)  # nose-down with speed (pitch + = nose up)
        cp, sp, ct, st = math.cos(psi / 2), math.sin(psi / 2), math.cos(th / 2), math.sin(th / 2)
        q = _Quat(cp * ct, -sp * st, cp * st, sp * ct)     # yaw then pitch
        k = _Obj(position=_Vec(self.pos[0], -self.pos[1], self.z_ned), orientation=q,
                 linear_velocity=_Vec(self.v * math.cos(self.yaw), -self.v * math.sin(self.yaw), 0.0),
                 angular_velocity=_Vec(0.0, 0.0, -self.w))
        return _Obj(kinematics_estimated=k)

    def simGetImages(self, requests, vehicle_name="", external=False):
        out = []
        for rq in requests:
            kind = "planar" if rq.image_type == _ImageType.DepthPlanar else "perspective"
            pitch = -self.pitch_gain * self.v / VMAX
            img = render_depth(self.pos, self.yaw, self.centers, self.radii, self.width, self.height,
                               self.fov_deg, kind, self.cam_h, pitch, True, ARENA)
            out.append(_Obj(image_data_float=img.ravel().tolist(), width=self.width, height=self.height,
                            time_stamp=int(self.t * 1e9) + 1))
        return out

    def simGetCollisionInfo(self, vehicle_name=""):
        return _Obj(has_collided=self.collided, time_stamp=self.col_stamp)
