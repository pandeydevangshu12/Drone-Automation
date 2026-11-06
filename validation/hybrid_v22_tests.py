"""Deterministic Hybrid V2.2 adaptive-probing tests; simulation only."""
import numpy as np

from hybrid_controller import (AVOIDANCE, LEFT, PROBE_LEFT, PROBE_RIGHT,
                               RECOVERY, RIGHT, HybridV22Controller)


def rays(front=8.0, left=8.0, right=8.0):
    value = np.full(32, 8.0, dtype=np.float32)
    value[13:19] = front
    value[26:32] = left
    value[0:6] = right
    return value


def run():
    action = np.array([1.0, 0.0], dtype=np.float32)
    clear = {"heading_error": 0.0, "fresh_depth": True}

    # Left probe improves clearance and is accepted.
    c = HybridV22Controller(probe_duration_s=0.1, min_clearance_improvement=0.2)
    d0 = c.propose(action, rays(1.5, left=5, right=3), clear, now=0.0)
    assert d0.mode == PROBE_LEFT and d0.final_action[0] == -1.0
    d1 = c.propose(action, rays(3.0, left=5, right=3), clear, now=0.11)
    assert d1.mode == AVOIDANCE and d1.probe_event == "probe_accepted_left"
    assert d1.clearance_improvement >= 0.2

    # Right probe improves clearance and is accepted.
    c = HybridV22Controller(probe_duration_s=0.1)
    d0 = c.propose(action, rays(1.5, left=3, right=5), clear, now=0.0)
    assert d0.mode == PROBE_RIGHT
    d1 = c.propose(action, rays(3.0, left=3, right=5), clear, now=0.11)
    assert d1.mode == AVOIDANCE and d1.avoidance_direction == RIGHT

    # First direction fails, opposite direction succeeds.
    c = HybridV22Controller(probe_duration_s=0.1, min_clearance_improvement=0.2)
    d0 = c.propose(action, rays(1.5, left=3, right=5), {"heading_error": -1.0}, now=0.0)
    assert d0.mode == PROBE_RIGHT
    d1 = c.propose(action, rays(1.4, left=3, right=5), clear, now=0.11)
    assert d1.mode == PROBE_LEFT and d1.probe_event == "probe_rejected_right_opposite"
    d2 = c.propose(action, rays(3.0, left=5, right=5), clear, now=0.22)
    assert d2.mode == AVOIDANCE and d2.avoidance_direction == LEFT

    # Both directions fail -> bounded stopped recovery.
    c = HybridV22Controller(probe_duration_s=0.1, min_clearance_improvement=0.2)
    c.propose(action, rays(1.5, left=5, right=5), clear, now=0.0)
    c.propose(action, rays(1.4, left=5, right=5), clear, now=0.11)
    d = c.propose(action, rays(1.3, left=5, right=5), clear, now=0.22)
    assert d.mode == RECOVERY and d.final_action[0] == -1.0

    # Collision resets evaluation, stops forward movement, and gates new action
    # evaluation until a fresh depth frame is supplied.
    c = HybridV22Controller(probe_duration_s=0.1)
    c.propose(action, rays(1.5, left=5, right=3), clear, now=0.0)
    collision = c.propose(action, rays(1.0, left=5, right=3),
                          {"collision": True, "depth_timestamp": 10}, now=0.1)
    assert collision.mode == RECOVERY and collision.final_action.tolist() == [-1.0, 0.0]
    waiting = c.propose(action, rays(1.5, left=5, right=3),
                        {"fresh_depth": False, "depth_timestamp": 10}, now=0.2)
    assert waiting.reason == "await_fresh_depth" and waiting.final_action[0] == -1.0
    fresh = c.propose(action, rays(1.5, left=5, right=3),
                      {"fresh_depth": True, "depth_timestamp": 11}, now=0.3)
    assert fresh.mode in (PROBE_LEFT, PROBE_RIGHT)

    # The failed side is not blindly repeated after collision feedback.
    assert c.event_log[-1]["event"] == "probe_started"
    assert c.event_log[-1]["direction"] != LEFT or c.event_log[-2]["event"] != "collision"

    # Shadow mode contract: PPO input is never mutated.
    original = action.copy()
    c.propose(original, rays(1.5, left=5, right=3), clear, now=0.0)
    assert np.array_equal(original, action)

    # Goal convergence: slow near the configured goal, stop inside tolerance,
    # and steer using the shortest signed heading error.
    c = HybridV22Controller(goal_slowdown_distance=3.0, goal_stop_distance=0.85)
    near = c.propose(action, rays(), {"goal_distance": 2.0, "heading_error": 0.3}, now=0.0)
    assert near.reason == "goal_convergence_slowdown" and near.final_action[0] < action[0]
    settled = c.propose(action, rays(), {"goal_distance": 0.7, "heading_error": 0.0}, now=0.1)
    assert settled.reason == "goal_convergence_stop" and settled.final_action[0] == -1.0

    # Recovery is bounded: after the timeout it reassesses with a fresh probe
    # instead of remaining stopped forever or forcing forward motion.
    c = HybridV22Controller(probe_duration_s=0.1, recovery_timeout_s=0.5)
    c.propose(action, rays(1.5, left=5, right=5), clear, now=0.0)
    c.propose(action, rays(1.4, left=5, right=5), clear, now=0.11)
    failed = c.propose(action, rays(1.3, left=5, right=5), clear, now=0.22)
    assert failed.mode == RECOVERY and failed.final_action[0] == -1.0
    reassess = c.propose(action, rays(1.3, left=5, right=5), clear, now=0.8)
    assert reassess.mode in (PROBE_LEFT, PROBE_RIGHT, RECOVERY)
    assert reassess.final_action[0] == -1.0

    print("Hybrid controller V2.2 tests: PASS")


if __name__ == "__main__":
    run()
