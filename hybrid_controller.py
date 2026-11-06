"""Directional, simulation-only hybrid controller for PPO navigation.

AirSim's existing action mapping is preserved: action[1] > 0 means turn
left in the PPO/training frame. This module proposes actions only; it owns no
AirSim client and cannot issue commands.
"""
from dataclasses import dataclass
import math
import time

import numpy as np

from avoid_env import VMAX
from depth_adapter import MAX_RANGE, N_RAYS

NORMAL = "NORMAL"
CAUTION = "CAUTION"
AVOIDANCE = "AVOIDANCE"
EMERGENCY = "EMERGENCY"
RECOVERY = "RECOVERY"
PROBE_LEFT = "PROBE_LEFT"
PROBE_RIGHT = "PROBE_RIGHT"
RIGHT = "RIGHT"
LEFT = "LEFT"
NONE = "NONE"

SECTORS = {
    "right": slice(0, 6),
    "front_right": slice(6, 13),
    "front": slice(13, 19),
    "front_left": slice(19, 26),
    "left": slice(26, 32),
}


@dataclass(frozen=True)
class HybridDecision:
    ppo_action: np.ndarray
    final_action: np.ndarray
    mode: str
    intervention: bool
    reason: str
    minimum_depth: float
    mode_elapsed_s: float
    mode_time_s: dict
    avoidance_direction: str = NONE
    right_clearance: float = MAX_RANGE
    front_right_clearance: float = MAX_RANGE
    front_clearance: float = MAX_RANGE
    front_left_clearance: float = MAX_RANGE
    left_clearance: float = MAX_RANGE
    recovery_state: str = "NONE"
    recovery_event: str = ""
    stuck_event: str = ""
    probe_direction: str = NONE
    probe_yaw_command: float = 0.0
    clearance_before_probe: float = MAX_RANGE
    clearance_after_probe: float = MAX_RANGE
    clearance_improvement: float = 0.0
    probe_attempts: int = 0
    probe_event: str = ""
    collision_event: str = ""
    final_controller_mode: str = ""


class HybridController:
    """Hysteretic PPO supervisor with directional avoidance and bounded recovery."""

    def __init__(self, safety_distance=2.0, emergency_distance=0.8,
                 recovery_distance=2.5, emergency_recovery_distance=1.2,
                 caution_speed_limit=1.5, avoidance_forward_speed=0.8,
                 emergency_forward_speed=0.0, front_obstacle_threshold=2.0,
                 minimum_side_clearance=1.2, avoidance_yaw_magnitude=0.55,
                 direction_commitment_s=1.0, recovery_hold_s=0.5,
                 stuck_detection_window=8, minimum_progress_m=0.05,
                 recovery_timeout_s=4.0, max_recovery_attempts=3,
                 corridor_start=0, corridor_end=32,
                 max_forward_speed=VMAX):
        if not 0 < emergency_distance < safety_distance:
            raise ValueError("require 0 < emergency_distance < safety_distance")
        if recovery_distance <= safety_distance:
            raise ValueError("recovery_distance must exceed safety_distance")
        if not emergency_distance < emergency_recovery_distance <= safety_distance:
            raise ValueError("emergency recovery must be between emergency and safety distance")
        if not emergency_forward_speed <= avoidance_forward_speed <= caution_speed_limit <= max_forward_speed:
            raise ValueError("speed limits must satisfy emergency <= avoidance <= caution <= max")
        if not emergency_distance < front_obstacle_threshold <= recovery_distance:
            raise ValueError("front obstacle threshold must be between emergency and recovery distances")
        if minimum_side_clearance <= 0 or avoidance_yaw_magnitude < 0:
            raise ValueError("side clearance and yaw magnitude must be nonnegative")
        if not 0 <= corridor_start < corridor_end <= N_RAYS:
            raise ValueError("depth corridor must be within 32 rays")
        if direction_commitment_s < 0 or recovery_hold_s < 0 or recovery_timeout_s <= 0:
            raise ValueError("durations must be nonnegative and recovery timeout positive")
        if stuck_detection_window < 1:
            raise ValueError("stuck_detection_window must be positive")
        if max_recovery_attempts < 1:
            raise ValueError("max_recovery_attempts must be positive")
        self.safety_distance = float(safety_distance)
        self.emergency_distance = float(emergency_distance)
        self.recovery_distance = float(recovery_distance)
        self.emergency_recovery_distance = float(emergency_recovery_distance)
        self.caution_speed_limit = float(caution_speed_limit)
        self.avoidance_forward_speed = float(avoidance_forward_speed)
        self.emergency_forward_speed = float(emergency_forward_speed)
        self.front_obstacle_threshold = float(front_obstacle_threshold)
        self.minimum_side_clearance = float(minimum_side_clearance)
        self.avoidance_yaw_magnitude = float(min(1.0, avoidance_yaw_magnitude))
        self.direction_commitment_s = float(direction_commitment_s)
        self.recovery_hold_s = float(recovery_hold_s)
        self.stuck_detection_window = int(stuck_detection_window)
        self.minimum_progress_m = float(minimum_progress_m)
        self.recovery_timeout_s = float(recovery_timeout_s)
        self.max_recovery_attempts = int(max_recovery_attempts)
        self.corridor_start = int(corridor_start)
        self.corridor_end = int(corridor_end)
        self.max_forward_speed = float(max_forward_speed)
        self._reset_runtime()

    def _reset_runtime(self):
        self.mode = NORMAL
        self._last_time = None
        self._mode_started = None
        self.mode_time_s = {m: 0.0 for m in (NORMAL, CAUTION, AVOIDANCE, EMERGENCY,
                                              RECOVERY, PROBE_LEFT, PROBE_RIGHT)}
        self.avoidance_direction = NONE
        self._direction_until = 0.0
        self._last_goal_distance = None
        self._progress_window = []
        self._recovery_started = None
        self._recovery_state = "NONE"
        self.recovery_events = 0
        self.stuck_events = 0

    @staticmethod
    def _action(action):
        value = np.asarray(action, dtype=np.float32).reshape(-1)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("PPO action must be a finite vector with shape (2,)")
        return np.clip(value, -1.0, 1.0)

    @staticmethod
    def _state(vehicle_state):
        if vehicle_state is None:
            return {}
        if not isinstance(vehicle_state, dict):
            raise ValueError("vehicle_state must be a dict or None")
        for key, value in vehicle_state.items():
            if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
                raise ValueError(f"vehicle_state[{key!r}] must be finite")
        return vehicle_state

    @staticmethod
    def _sanitize_rays(depth_rays):
        rays = np.asarray(depth_rays, dtype=np.float32).reshape(-1)
        if rays.shape != (N_RAYS,):
            raise ValueError("depth_rays must have shape (32,)")
        valid = np.isfinite(rays) & (rays > 0.0) & (rays <= MAX_RANGE)
        return np.where(valid, rays, MAX_RANGE).astype(np.float32), valid

    def analyze_depth(self, depth_rays):
        """Return robust sector clearances and path safety flags."""
        rays, valid = self._sanitize_rays(depth_rays)
        clearance = {name: float(np.min(rays[index]))
                     for name, index in SECTORS.items()}
        front = min(clearance["front_right"], clearance["front"], clearance["front_left"])
        left = min(clearance["front_left"], clearance["left"])
        right = min(clearance["front_right"], clearance["right"])
        corridor = rays[self.corridor_start:self.corridor_end]
        return {
            **clearance, "left_clearance": left, "right_clearance": right,
            "front_clearance": front, "minimum_depth": float(np.min(corridor)),
            "valid_count": int(valid.sum()), "forward_blocked": bool(front <= self.front_obstacle_threshold),
            "left_safe": bool(left >= self.minimum_side_clearance),
            "right_safe": bool(right >= self.minimum_side_clearance),
        }

    def _choose_direction(self, analysis, goal_heading_error):
        left_safe, right_safe = analysis["left_safe"], analysis["right_safe"]
        if self.avoidance_direction == LEFT and left_safe:
            return LEFT
        if self.avoidance_direction == RIGHT and right_safe:
            return RIGHT
        if left_safe and not right_safe:
            return LEFT
        if right_safe and not left_safe:
            return RIGHT
        if not left_safe and not right_safe:
            return NONE
        goal_dir = LEFT if goal_heading_error > 0.15 else RIGHT if goal_heading_error < -0.15 else NONE
        if goal_dir == LEFT and analysis["left_clearance"] >= analysis["right_clearance"] * 0.85:
            return LEFT
        if goal_dir == RIGHT and analysis["right_clearance"] >= analysis["left_clearance"] * 0.85:
            return RIGHT
        return LEFT if analysis["left_clearance"] >= analysis["right_clearance"] else RIGHT

    def _transition(self, a):
        front, sides_safe = a["front_clearance"], a["left_safe"] or a["right_safe"]
        if self.mode == EMERGENCY:
            if front > self.recovery_distance:
                return RECOVERY
            if front > self.emergency_recovery_distance and sides_safe:
                return AVOIDANCE
            return EMERGENCY
        if self.mode == AVOIDANCE:
            if front <= self.emergency_distance or not sides_safe:
                return EMERGENCY
            if front > self.recovery_distance:
                return RECOVERY
            return AVOIDANCE
        if self.mode == CAUTION:
            if front <= self.emergency_distance:
                return EMERGENCY
            if front <= self.front_obstacle_threshold and not sides_safe:
                return EMERGENCY
            if front <= self.front_obstacle_threshold and sides_safe:
                return AVOIDANCE
            return NORMAL if a["minimum_depth"] > self.recovery_distance else CAUTION
        if self.mode == RECOVERY:
            if front <= self.emergency_distance:
                return EMERGENCY
            if front <= self.front_obstacle_threshold:
                return AVOIDANCE if sides_safe else EMERGENCY
            if self._recovery_started is not None and self._last_time is not None and self._last_time - self._recovery_started >= self.recovery_hold_s:
                return NORMAL
            return RECOVERY
        if front <= self.emergency_distance:
            return EMERGENCY
        if front <= self.front_obstacle_threshold and not sides_safe:
            return EMERGENCY
        if front <= self.front_obstacle_threshold and sides_safe:
            return AVOIDANCE
        if a["minimum_depth"] < self.safety_distance:
            return CAUTION
        return NORMAL

    def _update_time(self, now, new_mode):
        if self._last_time is None:
            self._last_time, self._mode_started = now, now
        else:
            self.mode_time_s[self.mode] += max(0.0, now - self._last_time)
            self._last_time = now
        if new_mode != self.mode:
            self.mode = new_mode
            self._mode_started = now
            if new_mode == RECOVERY:
                self._recovery_started = now
        return max(0.0, now - self._mode_started)

    def _stuck_check(self, state, now):
        distance = state.get("goal_distance")
        if distance is None:
            return ""
        distance = float(distance)
        progress = 0.0 if self._last_goal_distance is None else self._last_goal_distance - distance
        self._last_goal_distance = distance
        self._progress_window = (self._progress_window + [progress])[-self.stuck_detection_window:]
        if self.mode in (AVOIDANCE, EMERGENCY) and len(self._progress_window) >= self.stuck_detection_window and sum(self._progress_window) < self.minimum_progress_m:
            if self.stuck_events >= self.max_recovery_attempts:
                if self._recovery_state == "BOUNDED_TIMEOUT":
                    return ""
                self._recovery_state = "BOUNDED_TIMEOUT"
                return "recovery_timeout"
            self.stuck_events += 1
            self._recovery_state = "BOUNDED_REASSESS"
            self._progress_window = []
            if self._recovery_started is None:
                self._recovery_started = now
            return "stuck_reassessment"
        if self._recovery_started is not None and now - self._recovery_started > self.recovery_timeout_s:
            if self._recovery_state == "BOUNDED_TIMEOUT":
                return ""
            self._recovery_state = "BOUNDED_TIMEOUT"
            return "recovery_timeout"
        return ""

    def propose(self, ppo_action, depth_rays, vehicle_state=None, now=None):
        action = self._action(ppo_action)
        state = self._state(vehicle_state)
        analysis = self.analyze_depth(depth_rays)
        now = time.monotonic() if now is None else float(now)
        if not np.isfinite(now):
            raise ValueError("now must be finite")
        goal_error = float(state.get("heading_error", state.get("goal_heading_error", 0.0)))
        new_mode = self._transition(analysis)
        if new_mode == AVOIDANCE:
            chosen = self._choose_direction(analysis, goal_error)
            if chosen == NONE:
                new_mode = EMERGENCY
            elif self.avoidance_direction != chosen or now >= self._direction_until:
                self.avoidance_direction = chosen
                self._direction_until = now + self.direction_commitment_s
        mode_elapsed = self._update_time(now, new_mode)
        if self.mode == RECOVERY and mode_elapsed >= self.recovery_hold_s and analysis["front_clearance"] > self.front_obstacle_threshold:
            mode_elapsed = self._update_time(now, NORMAL)
        recovery_event = ""
        if new_mode == RECOVERY:
            recovery_event = "recovery_entered" if self.mode != RECOVERY else "recovery_active"
        stuck_event = self._stuck_check(state, now)
        final = action.copy()
        reason = "ppo_action"
        if self.mode == CAUTION:
            fraction = (analysis["minimum_depth"] - self.emergency_distance) / (self.safety_distance - self.emergency_distance)
            allowed = self.emergency_forward_speed + (self.caution_speed_limit - self.emergency_forward_speed) * float(np.clip(fraction, 0.0, 1.0))
            final[0] = min(float(final[0]), 2.0 * allowed / self.max_forward_speed - 1.0)
            reason = "caution_forward_speed_limit"
        elif self.mode == AVOIDANCE:
            final[0] = min(float(final[0]), 2.0 * self.avoidance_forward_speed / self.max_forward_speed - 1.0)
            if self.avoidance_direction == LEFT:
                final[1] = max(float(final[1]), self.avoidance_yaw_magnitude)
            elif self.avoidance_direction == RIGHT:
                final[1] = min(float(final[1]), -self.avoidance_yaw_magnitude)
            reason = f"avoidance_{self.avoidance_direction.lower()}"
        elif self.mode == EMERGENCY:
            final[0] = min(float(final[0]), 2.0 * self.emergency_forward_speed / self.max_forward_speed - 1.0)
            if self.avoidance_direction == LEFT and analysis["left_safe"]:
                final[1] = max(float(final[1]), self.avoidance_yaw_magnitude)
            elif self.avoidance_direction == RIGHT and analysis["right_safe"]:
                final[1] = min(float(final[1]), -self.avoidance_yaw_magnitude)
            reason = "emergency_forward_stop"
        elif self.mode == RECOVERY:
            reason = "recovery_goal_control"
            self._recovery_state = "ACTIVE"
        if stuck_event:
            reason, recovery_event = stuck_event, stuck_event
            reassessed = self._choose_direction(analysis, goal_error)
            if reassessed != NONE and reassessed != self.avoidance_direction:
                self.avoidance_direction = reassessed
                self._direction_until = now + self.direction_commitment_s
        intervention = bool(not np.allclose(action, final))
        return HybridDecision(action, np.clip(final, -1.0, 1.0), self.mode, intervention, reason,
                              analysis["minimum_depth"], mode_elapsed, dict(self.mode_time_s),
                              self.avoidance_direction, analysis["right_clearance"],
                              analysis["front_right"], analysis["front_clearance"],
                              analysis["front_left"], analysis["left_clearance"],
                              self._recovery_state, recovery_event, stuck_event)


class HybridV22Controller(HybridController):
    """Collision-driven, depth-evaluated adaptive steering for simulation.

    This controller is deliberately command-free: it only proposes an action.
    A probe is a short yaw-only experiment.  The next depth observation is
    compared with the pre-probe forward clearance before a direction is
    accepted.  It never commands forward motion during a probe or collision
    hold, and it enters bounded recovery when neither side improves clearance.
    """

    def __init__(self, *args, probe_yaw_magnitude=0.60, probe_duration_s=0.80,
                 max_probe_attempts=2, min_clearance_improvement=0.15,
                 probe_timeout_s=1.0, recovery_timeout_s=4.0,
                 probe_forward_speed=0.0, goal_slowdown_distance=5.0,
                 goal_stop_distance=0.85, goal_heading_deadband=0.08,
                 goal_yaw_limit=0.45, goal_yaw_gain=1.4,
                 goal_speed_floor=0.12, probe_trigger_distance=None, **kwargs):
        kwargs["recovery_timeout_s"] = recovery_timeout_s
        super().__init__(*args, **kwargs)
        if probe_yaw_magnitude <= 0 or probe_duration_s <= 0 or probe_timeout_s <= 0:
            raise ValueError("probe yaw, duration and timeout must be positive")
        if max_probe_attempts < 1 or min_clearance_improvement < 0 or probe_forward_speed < 0:
            raise ValueError("invalid probe configuration")
        if not (goal_stop_distance > 0 and goal_slowdown_distance > goal_stop_distance):
            raise ValueError("goal slowdown distance must exceed positive stop distance")
        if not (0 <= goal_heading_deadband < 1 and 0 < goal_yaw_limit <= 1 and goal_yaw_gain > 0):
            raise ValueError("invalid goal convergence configuration")
        if not (0 <= goal_speed_floor <= 1):
            raise ValueError("goal speed floor must be in [0, 1]")
        self.probe_yaw_magnitude = float(min(1.0, probe_yaw_magnitude))
        self.probe_duration_s = float(probe_duration_s)
        self.max_probe_attempts = int(max_probe_attempts)
        self.min_clearance_improvement = float(min_clearance_improvement)
        self.probe_timeout_s = float(probe_timeout_s)
        self.probe_forward_speed = float(min(probe_forward_speed, self.avoidance_forward_speed))
        self.goal_slowdown_distance = float(goal_slowdown_distance)
        self.goal_stop_distance = float(goal_stop_distance)
        self.goal_heading_deadband = float(goal_heading_deadband)
        self.goal_yaw_limit = float(goal_yaw_limit)
        self.goal_yaw_gain = float(goal_yaw_gain)
        self.goal_speed_floor = float(goal_speed_floor)
        self.probe_trigger_distance = float(
            max(self.front_obstacle_threshold, self.safety_distance + 1.0)
            if probe_trigger_distance is None else probe_trigger_distance)
        if self.probe_trigger_distance <= self.emergency_distance:
            raise ValueError("probe trigger distance must exceed emergency distance")
        self._reset_v22()

    def _reset_v22(self):
        self._probe_direction = NONE
        self._probe_started = None
        self._probe_before = None
        self._probe_attempts = 0
        self._probe_results = {}
        self._blocked_directions = set()
        self._awaiting_fresh_depth = False
        self._last_depth_stamp = None
        self._probe_event = ""
        self._collision_event = ""
        self._last_goal_command = np.zeros(2, dtype=np.float32)
        self.event_log = []

    def reset(self):
        """Reset runtime state between episodes without changing configuration."""
        self._reset_runtime()
        self._reset_v22()

    @staticmethod
    def _collision_context(state):
        return state.get("collision_event", state.get("collision", state.get("collided", False)))

    def _goal_direction(self, analysis, goal_heading_error):
        # Prefer the goal only when it does not sacrifice a materially safer side.
        goal = LEFT if goal_heading_error > 0.15 else RIGHT if goal_heading_error < -0.15 else NONE
        if goal == LEFT and analysis["left_clearance"] >= analysis["right_clearance"] - 0.25:
            return LEFT
        if goal == RIGHT and analysis["right_clearance"] >= analysis["left_clearance"] - 0.25:
            return RIGHT
        return LEFT if analysis["left_clearance"] >= analysis["right_clearance"] else RIGHT

    def _select_probe(self, analysis, goal_error):
        candidates = []
        for direction, safe, clearance in (
                (LEFT, analysis["left_safe"], analysis["left_clearance"]),
                (RIGHT, analysis["right_safe"], analysis["right_clearance"])):
            if safe and direction not in self._blocked_directions:
                candidates.append((clearance, direction))
        if not candidates:
            return NONE
        preferred = self._goal_direction(analysis, goal_error)
        if any(direction == preferred for _, direction in candidates):
            best = max(clearance for clearance, _ in candidates)
            if next(clearance for clearance, direction in candidates if direction == preferred) >= best - 0.25:
                return preferred
        return max(candidates)[1]

    def _start_probe(self, direction, before, now):
        self._probe_direction = direction
        self._probe_started = now
        self._probe_before = float(before)
        self._probe_attempts += 1
        self._probe_event = f"probe_started_{direction.lower()}"
        self.event_log.append({"event": "probe_started", "direction": direction,
                               "probe_yaw_command": (self.probe_yaw_magnitude if direction == LEFT else -self.probe_yaw_magnitude),
                               "clearance_before_probe": float(before),
                               "probe_attempts": self._probe_attempts})

    def _probe_mode(self):
        return PROBE_LEFT if self._probe_direction == LEFT else PROBE_RIGHT

    def _goal_command(self, action, state, max_speed=None, force_heading=False):
        """Apply a smooth, distance-aware terminal approach without changing PPO spaces."""
        distance = state.get("goal_distance")
        if distance is None:
            return action.copy(), ""
        distance = max(0.0, float(distance))
        if distance > self.goal_slowdown_distance and not force_heading:
            return action.copy(), ""
        final = action.copy()
        if distance <= self.goal_stop_distance:
            speed_fraction = 0.0
        elif distance > self.goal_slowdown_distance:
            speed_fraction = 1.0
        else:
            span = self.goal_slowdown_distance - self.goal_stop_distance
            speed_fraction = self.goal_speed_floor + (1.0 - self.goal_speed_floor) * ((distance - self.goal_stop_distance) / span)
        if max_speed is not None:
            speed_fraction = min(speed_fraction, float(max_speed) / self.max_forward_speed)
        final[0] = min(float(final[0]), 2.0 * float(np.clip(speed_fraction, 0.0, 1.0)) - 1.0)
        error = float(state.get("heading_error", state.get("goal_heading_error", 0.0)))
        if abs(error) <= self.goal_heading_deadband:
            target_yaw = 0.0
        else:
            target_yaw = float(np.clip(self.goal_yaw_gain * error, -self.goal_yaw_limit, self.goal_yaw_limit))
        # Do not fly past the goal while turning toward it. The cap is smooth
        # (cosine alignment) and leaves a small crawl speed for settling.
        alignment = max(self.goal_speed_floor, float(np.clip(math.cos(error), 0.0, 1.0)))
        speed_fraction *= alignment
        final[0] = min(float(action[0]), 2.0 * float(np.clip(speed_fraction, 0.0, 1.0)) - 1.0)
        # Blend toward the target to avoid instantaneous left/right sign flips.
        final[1] = float(np.clip(0.5 * float(final[1]) + 0.5 * target_yaw, -self.goal_yaw_limit, self.goal_yaw_limit))
        max_delta = 0.22
        final[1] = float(np.clip(final[1], self._last_goal_command[1] - max_delta,
                                 self._last_goal_command[1] + max_delta))
        self._last_goal_command = final.copy()
        return final, "goal_convergence_stop" if distance <= self.goal_stop_distance else "goal_convergence_slowdown"

    def _avoidance_command(self, action, state, direction):
        final = action.copy()
        final[0] = min(float(final[0]), 2.0 * self.avoidance_forward_speed / self.max_forward_speed - 1.0)
        if direction == LEFT:
            final[1] = max(float(final[1]), self.avoidance_yaw_magnitude)
        elif direction == RIGHT:
            final[1] = min(float(final[1]), -self.avoidance_yaw_magnitude)
        return self._goal_command(final, state, self.avoidance_forward_speed)

    def _base_decision(self, action, final, analysis, mode, reason, now, **kwargs):
        mode_elapsed = self._update_time(now, mode)
        intervention = bool(not np.allclose(action, final))
        return HybridDecision(action, np.clip(final, -1.0, 1.0), mode, intervention, reason,
                              analysis["minimum_depth"], mode_elapsed, dict(self.mode_time_s),
                              self.avoidance_direction, analysis["right_clearance"],
                              analysis["front_right"], analysis["front_clearance"],
                              analysis["front_left"], analysis["left_clearance"],
                              self._recovery_state, kwargs.get("recovery_event", ""), "",
                              self._probe_direction, kwargs.get("probe_yaw", 0.0),
                              kwargs.get("before", MAX_RANGE), kwargs.get("after", MAX_RANGE),
                              kwargs.get("improvement", 0.0), self._probe_attempts,
                              self._probe_event, self._collision_event, mode)

    def propose(self, ppo_action, depth_rays, vehicle_state=None, now=None):
        action = self._action(ppo_action)
        state = self._state(vehicle_state)
        analysis = self.analyze_depth(depth_rays)
        now = time.monotonic() if now is None else float(now)
        if not np.isfinite(now):
            raise ValueError("now must be finite")
        self._probe_event = ""
        self._collision_event = ""
        collision = bool(self._collision_context(state))
        depth_stamp = state.get("depth_timestamp", state.get("observation_timestamp"))
        fresh = bool(state.get("fresh_depth", True))
        if self._awaiting_fresh_depth and depth_stamp is not None and depth_stamp == self._last_depth_stamp:
            fresh = False
        if depth_stamp is not None:
            self._last_depth_stamp = depth_stamp

        if collision:
            self._collision_event = "collision_detected"
            self._awaiting_fresh_depth = True
            if self._probe_direction in (LEFT, RIGHT):
                self._blocked_directions.add(self._probe_direction)
            self._probe_direction = NONE
            self._probe_started = self._probe_before = None
            self._probe_results = {}
            self._probe_event = "probe_reset_after_collision"
            self._recovery_state = "COLLISION_HOLD"
            self.event_log.append({"event": "collision", "context": dict(state),
                                   "minimum_depth": analysis["minimum_depth"],
                                   "failed_direction": next(iter(self._blocked_directions), NONE)})
            final = np.array([-1.0, 0.0], dtype=np.float32)
            return self._base_decision(action, final, analysis, RECOVERY,
                                       "collision_forward_stop", now,
                                       recovery_event="collision_recovery", before=MAX_RANGE,
                                       after=MAX_RANGE)

        if self._awaiting_fresh_depth:
            if not fresh:
                final = np.array([-1.0, 0.0], dtype=np.float32)
                return self._base_decision(action, final, analysis, RECOVERY,
                                           "await_fresh_depth", now)
            self._awaiting_fresh_depth = False

        # Recovery is deliberately stopped, but it is bounded. After the
        # hold timeout, clear only the probe blacklist and require the current
        # depth frame to choose a new direction; never push forward blindly.
        if (self.mode == RECOVERY and self._recovery_started is not None
                and now - self._recovery_started >= self.recovery_timeout_s):
            self._blocked_directions.clear()
            self._probe_attempts = 0
            self._probe_results = {}
            self.avoidance_direction = NONE
            self._recovery_state = "REASSESS_READY"
            self._probe_event = "recovery_reassess"

        goal_error = float(state.get("heading_error", state.get("goal_heading_error", 0.0)))
        # Once a probe is accepted, honor the commitment while the obstacle is
        # still in front. Do not restart a fresh probe every control frame.
        if (self.mode == AVOIDANCE and self.avoidance_direction in (LEFT, RIGHT)
                and now < self._direction_until
                and analysis["front_clearance"] > self.emergency_distance):
            final, goal_reason = self._avoidance_command(action, state, self.avoidance_direction)
            return self._base_decision(action, final, analysis, AVOIDANCE,
                                       goal_reason or f"avoidance_{self.avoidance_direction.lower()}", now)

        # After the commitment expires, continue the accepted side while it
        # remains safe. Re-probing on every frame causes a recovery loop and
        # prevents the vehicle from ever reaching the goal.
        if (self.mode == AVOIDANCE and self.avoidance_direction in (LEFT, RIGHT)
                and analysis["front_clearance"] <= self.front_obstacle_threshold
                and analysis["front_clearance"] > self.emergency_distance
                and analysis["left_safe" if self.avoidance_direction == LEFT else "right_safe"]):
            self._direction_until = now + self.direction_commitment_s
            final, goal_reason = self._avoidance_command(action, state, self.avoidance_direction)
            return self._base_decision(action, final, analysis, AVOIDANCE,
                                       goal_reason or f"avoidance_committed_{self.avoidance_direction.lower()}", now)

        forward_speed = max(0.0, float(state.get("body_forward_velocity", 0.0)))
        predictive_trigger = self.safety_distance + forward_speed * self.probe_duration_s
        hazard = (analysis["front_clearance"] <= max(self.probe_trigger_distance, predictive_trigger)
                  or analysis["minimum_depth"] < self.safety_distance)
        if self._probe_direction in (LEFT, RIGHT):
            elapsed = now - self._probe_started
            if elapsed < self.probe_duration_s and elapsed <= self.probe_timeout_s:
                final = np.array([2.0 * self.probe_forward_speed / self.max_forward_speed - 1.0,
                                  self.probe_yaw_magnitude if self._probe_direction == LEFT else -self.probe_yaw_magnitude], dtype=np.float32)
                return self._base_decision(action, final, analysis, self._probe_mode(),
                                           "probing", now, probe_yaw=float(final[1]), before=self._probe_before)
            after = float(analysis["front_clearance"])
            before = float(self._probe_before)
            improvement = after - before
            direction = self._probe_direction
            self._probe_results[direction] = (before, after, improvement)
            accepted = (improvement >= self.min_clearance_improvement
                        and after >= self.emergency_recovery_distance
                        and analysis["minimum_depth"] >= self.emergency_recovery_distance)
            self.event_log.append({"event": "probe_evaluated", "direction": direction,
                                   "clearance_before_probe": before, "clearance_after_probe": after,
                                   "clearance_improvement": improvement, "accepted": accepted,
                                   "probe_attempts": self._probe_attempts})
            self._probe_event = f"probe_{'accepted' if accepted else 'rejected'}_{direction.lower()}"
            self._probe_direction = NONE
            self._probe_started = self._probe_before = None
            if accepted:
                self.avoidance_direction = direction
                self._direction_until = now + self.direction_commitment_s
                self._update_time(now, AVOIDANCE)
                final = action.copy()
                final, goal_reason = self._avoidance_command(final, state, direction)
                return self._base_decision(action, final, analysis, AVOIDANCE,
                                           goal_reason or f"probe_accepted_{direction.lower()}", now,
                                           probe_yaw=float(final[1]), before=before, after=after, improvement=improvement)
            self._blocked_directions.add(direction)
            opposite = RIGHT if direction == LEFT else LEFT
            if self._probe_attempts < self.max_probe_attempts and opposite not in self._blocked_directions:
                self._start_probe(opposite, after, now)
                self._probe_event = f"probe_rejected_{direction.lower()}_opposite"
                final = np.array([-1.0, self.probe_yaw_magnitude if opposite == LEFT else -self.probe_yaw_magnitude], dtype=np.float32)
                return self._base_decision(action, final, analysis, PROBE_LEFT if opposite == LEFT else PROBE_RIGHT,
                                           f"probe_rejected_{direction.lower()}_opposite", now,
                                           probe_yaw=float(final[1]), before=after, after=after, improvement=improvement)
            self._recovery_state = "BOUNDED_REASSESS"
            self.event_log.append({"event": "recovery", "reason": "both_probe_directions_failed",
                                   "probe_attempts": self._probe_attempts})
            final = np.array([-1.0, 0.0], dtype=np.float32)
            return self._base_decision(action, final, analysis, RECOVERY,
                                       "both_probe_directions_failed", now,
                                       recovery_event="recovery_entered", before=before, after=after, improvement=improvement)

        if hazard:
            direction = self._select_probe(analysis, goal_error)
            if direction != NONE:
                self._start_probe(direction, analysis["front_clearance"], now)
                final = np.array([-1.0, self.probe_yaw_magnitude if direction == LEFT else -self.probe_yaw_magnitude], dtype=np.float32)
                return self._base_decision(action, final, analysis, self._probe_mode(),
                                           f"collision_risk_probe_{direction.lower()}", now,
                                           probe_yaw=float(final[1]), before=analysis["front_clearance"])
            self._recovery_state = "BOUNDED_REASSESS"
            final = np.array([-1.0, 0.0], dtype=np.float32)
            return self._base_decision(action, final, analysis, RECOVERY,
                                       "no_safe_probe_direction", now,
                                       recovery_event="recovery_entered")

        # Clear space: let PPO resume, but do not carry stale probe direction.
        self._blocked_directions.clear()
        self._probe_attempts = 0
        self._recovery_state = "NONE"
        self._update_time(now, NORMAL)
        final, goal_reason = self._goal_command(action, state,
                                                force_heading=self.avoidance_direction in (LEFT, RIGHT))
        return self._base_decision(action, final, analysis, NORMAL, goal_reason or "ppo_action", now)


# Explicit alias used by integrations that refer to the controller by version.
HybridControllerV22 = HybridV22Controller
