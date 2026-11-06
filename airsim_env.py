"""
Gymnasium wrapper that lets the trained policy fly a multirotor in AirSim (Colosseum / Cosys-AirSim).

Observation and action are EXACTLY what the policy was trained on (39 values, 2 actions):
  obs[0:32]   32 depth rays / 8 m (index 0 = right-most, 31 = left-most)        <- depth_adapter.py
  obs[32:34]  goal direction in the body frame (forward, LEFT)                  <- NED -> training frame
  obs[34]     min(goal distance / 20, 1.5)
  obs[35]     forward GROUND speed / 3 m/s                                      (what a state estimator gives)
  obs[36]     yaw rate / 1.5 rad/s, + = turning LEFT (AirSim reports clockwise-positive, so it is negated)
  obs[37:39]  previous action
  action      [forward speed command, yaw rate command (+ = turn left)] in [-1, 1], 10 Hz

Conventions (AirSim is NED: x north, y east, z down; yaw is clockwise-positive):
  heading vector (north, east) = (cos yaw, sin yaw);  goal 'left' component = sin(yaw)*dN - cos(yaw)*dE
  yaw-rate command sent to AirSim (deg/s, clockwise +) = -action[1] * 1.5 rad/s

Safety behaviour: if no fresh, healthy depth frame arrives for `stale_limit` consecutive steps the env hovers and
ends the episode with info['failsafe'] = 'stale_frames' (the policy must never fly blind: 8 m means 'free').
"""
import math
import json
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from avoid_env import DT, VMAX, WMAX, GOAL_R, MAX_STEPS, OBS_DIM
from depth_adapter import depth_to_rays, frame_health, FOV_DEG, MAX_RANGE, N_RAYS


class AirSimAvoidEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, goal=(15.0, 0.0), altitude=-2.0, camera="front_center", depth_type="planar",
                 fov_deg=FOV_DEG, band_deg=1.5, pitch_comp=True, realtime=True, client=None, api=None,
                 vehicle_name="Drone1", max_steps=MAX_STEPS, stale_limit=5, random_yaw=False,
                 command_duration=DT * 3.0):
        super().__init__()
        if api is None:
            import airsim as api
        self.api = api
        self.client = client if client is not None else api.MultirotorClient()
        self.client.confirmConnection()
        self.vehicle = vehicle_name
        self.goal_rel = np.array(goal, dtype=np.float64)         # (north, east) metres relative to the start
        self.z = float(altitude)                                  # NED: negative = up
        self.camera, self.depth_type = camera, depth_type
        self.fov_deg, self.band_deg, self.pitch_comp = fov_deg, band_deg, pitch_comp
        self.realtime, self.max_steps, self.stale_limit, self.random_yaw = realtime, max_steps, stale_limit, random_yaw
        self.command_duration = float(command_duration)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.trail = []
        self._reset_state()

    # ------------------------------------------------------------ state reads
    def _reset_state(self):
        self.prev_a = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self._last_stamp = None
        self._stale = 0
        self._rays = np.full(N_RAYS, MAX_RANGE, dtype=np.float32)
        self._col_stamp = None
        self._t_next = None
        self._t_prev_cmd = None
        self.start_dist = 1.0
        self.path_len = 0.0
        self._last_pos = None
        self._prev_dist = None
        self.last_hover_command = False
        self.landing_command_issued = False
        self.last_observation_latency_ms = 0.0
        self.last_perception_latency_ms = 0.0
        self.last_command_latency_ms = 0.0
        self.last_observation_timestamp = 0.0
        self.last_command_timestamp = 0.0
        self.last_state = None
        self.perc_ms = 0.0
        self.loop_ms = 0.0

    def read_state(self):
        k = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated
        pitch, _, yaw = self.api.to_eularian_angles(k.orientation)
        # Store the full state used by the current observation without changing
        # the existing read_state return contract.
        self.last_state = {
            "position_x": float(k.position.x_val), "position_y": float(k.position.y_val),
            "position_z": float(k.position.z_val), "world_vx": float(k.linear_velocity.x_val),
            "world_vy": float(k.linear_velocity.y_val), "world_vz": float(k.linear_velocity.z_val),
            "yaw": float(yaw), "pitch": float(pitch),
            "roll": float(self.api.to_eularian_angles(k.orientation)[1]),
        }
        pos = np.array([k.position.x_val, k.position.y_val], dtype=np.float64)
        vel = np.array([k.linear_velocity.x_val, k.linear_velocity.y_val], dtype=np.float64)
        w_left = -float(k.angular_velocity.z_val)                 # clockwise+ -> training convention (left+)
        return pos, float(yaw), float(pitch), vel, w_left

    def _read_depth(self):
        it = self.api.ImageType.DepthPlanar if self.depth_type == "planar" else self.api.ImageType.DepthPerspective
        req = self.api.ImageRequest(self.camera, it, True, False)
        r = self.client.simGetImages([req], vehicle_name=self.vehicle)[0]
        if r.width == 0 or r.height == 0:
            return None, None
        img = np.asarray(r.image_data_float, dtype=np.float32).reshape(r.height, r.width)
        return img, r.time_stamp

    def _update_rays(self, pitch):
        t0 = time.perf_counter()
        fresh = False
        try:
            img, stamp = self._read_depth()
            if img is not None and stamp != self._last_stamp:
                rays, conf = depth_to_rays(img, self.fov_deg, self.depth_type,
                                           math.degrees(pitch) if self.pitch_comp else 0.0, self.band_deg)
                if frame_health(rays, conf):
                    self._rays, fresh = rays, True
                self._last_stamp = stamp
        except Exception as e:                                    # network / API hiccup
            self.last_error = repr(e)
        self._stale = 0 if fresh else self._stale + 1
        self.perc_ms = (time.perf_counter() - t0) * 1e3
        self.last_perception_latency_ms = self.perc_ms

    def _observe(self):
        observation_t0 = time.perf_counter()
        pos, yaw, pitch, vel, w_left = self.read_state()
        self._update_rays(pitch)
        rel = self.goal - pos                                     # (north, east)
        d = float(np.linalg.norm(rel)) + 1e-6
        c, s = math.cos(yaw), math.sin(yaw)
        fwd = c * rel[0] + s * rel[1]
        left = s * rel[0] - c * rel[1]
        v_fwd = c * vel[0] + s * vel[1]
        extra = np.array([fwd / d, left / d, min(d / 20.0, 1.5), v_fwd / VMAX, w_left / WMAX,
                          self.prev_a[0], self.prev_a[1]], dtype=np.float32)
        obs = np.clip(np.concatenate([self._rays / MAX_RANGE, extra]), -2.0, 2.0).astype(np.float32)
        self.last_observation_latency_ms = (time.perf_counter() - observation_t0) * 1e3
        self.last_observation_timestamp = time.time()
        return obs, d, pos

    # -------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        c, a, v = self.client, self.api, self.vehicle
        if options and "goal" in options:
            self.goal_rel = np.array(options["goal"], dtype=np.float64)
        self._reset_state()
        self.landing_command_issued = False
        self.last_hover_command = False
        c.reset()
        time.sleep(0.5 if self.realtime else 0.0)
        c.enableApiControl(True, vehicle_name=v)
        c.armDisarm(True, vehicle_name=v)
        c.takeoffAsync(vehicle_name=v).join()
        c.moveToZAsync(self.z, 1.5, vehicle_name=v).join()
        if self.random_yaw:
            c.rotateToYawAsync(float(self.np_random.uniform(-180, 180)), vehicle_name=v).join()
        c.hoverAsync(vehicle_name=v).join()
        pos, _, _, _, _ = self.read_state()
        self.goal = pos + self.goal_rel
        self.start_dist = max(float(np.linalg.norm(self.goal_rel)), 1e-6)
        self._last_pos = pos.copy()
        self.trail = [pos.copy()]
        self._col_stamp = c.simGetCollisionInfo(vehicle_name=v).time_stamp   # ignore collisions from before
        obs, d, _ = self._observe()
        self._prev_dist = d
        self._stale = 0
        return obs, self._info(False, False, False, d)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        previous_action = self.prev_a.copy()
        v_cmd = (float(a[0]) + 1.0) * 0.5 * VMAX
        yaw_rate_deg = -float(a[1]) * WMAX * 180.0 / math.pi      # training left+ -> AirSim clockwise+
        now = time.perf_counter()
        if self._t_prev_cmd is not None:
            self.loop_ms = (now - self._t_prev_cmd) * 1e3
        self._t_prev_cmd = now
        # fire-and-forget: the next command overrides this one; duration is only a dead-man timeout
        command_t0 = time.perf_counter()
        self.last_command_timestamp = time.time()
        self.client.moveByVelocityZBodyFrameAsync(
            v_cmd, 0.0, self.z, self.command_duration, self.api.DrivetrainType.MaxDegreeOfFreedom,
            self.api.YawMode(True, yaw_rate_deg), vehicle_name=self.vehicle)
        self.last_command_latency_ms = (time.perf_counter() - command_t0) * 1e3
        if self.realtime:
            self._t_next = (self._t_next or now) + DT
            wait = self._t_next - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -DT:
                self._t_next = time.perf_counter()               # fell behind: resync instead of bursting
        self.prev_a = a
        self.steps += 1

        obs, dist, pos = self._observe()
        self.path_len += float(np.linalg.norm(pos - self._last_pos))
        self._last_pos = pos.copy()
        self.trail.append(pos.copy())

        ci = self.client.simGetCollisionInfo(vehicle_name=self.vehicle)
        collided = bool(ci.has_collided and ci.time_stamp != self._col_stamp)
        success = bool(dist < GOAL_R and not collided)
        failsafe = self._stale > self.stale_limit

        progress = float(self._prev_dist - dist)
        time_penalty = -0.01
        smoothness_penalty = -0.05 * float(np.abs(a - previous_action).sum())
        clear = float(self._rays.min()) - 0.3
        proximity_penalty = -0.2 * (1.0 - max(clear, 0.0) / 1.5) if clear < 1.5 else 0.0
        collision_penalty = -10.0 if collided else 0.0
        success_bonus = 10.0 if success else 0.0
        failsafe_penalty = -5.0 if failsafe else 0.0
        reward = (progress + time_penalty + smoothness_penalty + proximity_penalty +
                  collision_penalty + success_bonus + failsafe_penalty)
        self._prev_dist = dist
        if failsafe or collided or success:
            self.client.hoverAsync(vehicle_name=self.vehicle)
            self.last_hover_command = True
        terminated = bool(collided or success or failsafe)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        info = self._info(success, collided, failsafe, dist)
        collision_info = {
            "has_collided": bool(getattr(ci, "has_collided", False)),
            "time_stamp": int(getattr(ci, "time_stamp", 0)),
            "object_name": str(getattr(ci, "object_name", "")),
            "object_id": int(getattr(ci, "object_id", -1)),
            "penetration_depth": float(getattr(ci, "penetration_depth", 0.0)),
        }
        info.update({"reward_progress": progress, "reward_time": time_penalty,
                     "reward_smoothness": smoothness_penalty,
                     "reward_proximity": proximity_penalty,
                     "reward_collision": collision_penalty,
                     "reward_success": success_bonus,
                     "reward_failsafe": failsafe_penalty,
                     "reward_total": reward,
                     "termination_reason": ("collision" if collided else "failsafe" if failsafe else
                                             "success" if success else "timeout" if truncated else ""),
                     "collision_info": collision_info,
                     "collision_info_json": json.dumps(collision_info, sort_keys=True)})
        return obs, float(reward), terminated, truncated, info

    def _info(self, success, collided, failsafe, dist):
        return {"success": float(success), "collision": float(collided), "failsafe": float(failsafe),
                "dist": dist, "path_ratio": self.path_len / self.start_dist,
                "perc_ms": self.perc_ms, "loop_ms": self.loop_ms, "min_front": float(self._rays[11:21].min())}

    def close(self):
        try:
            self.client.hoverAsync(vehicle_name=self.vehicle).join()
            self.last_hover_command = True
            self.client.landAsync(vehicle_name=self.vehicle).join()
            self.landing_command_issued = True
            self.client.armDisarm(False, vehicle_name=self.vehicle)
            self.client.enableApiControl(False, vehicle_name=self.vehicle)
        except Exception:
            pass
