"""Deterministic V2 directional hybrid-controller tests."""
import numpy as np

from hybrid_controller import (AVOIDANCE, CAUTION, EMERGENCY, LEFT, NONE,
                               NORMAL, RECOVERY, RIGHT, HybridController)


def rays(value=8.0):
    return np.full(32, value, dtype=np.float32)


def main():
    action = np.array([1.0, 0.0], dtype=np.float32)
    state = {"position_x": 0.0, "position_y": 0.0, "position_z": -2.0,
             "yaw": 0.0, "goal_distance": 10.0, "heading_error": 0.0}

    # 1. Clear environment.
    c = HybridController()
    d = c.propose(action, rays(), state, now=0.0)
    assert d.mode == NORMAL and np.allclose(d.final_action, action)

    # 2. Directly ahead: safe side is selected and forward is reduced.
    ahead = rays(); ahead[13:19] = 1.5
    d = c.propose(action, ahead, state, now=1.0)
    assert d.mode == AVOIDANCE and d.intervention and d.avoidance_direction in (LEFT, RIGHT)
    assert d.final_action[0] < action[0] and d.final_action[1] != 0.0

    # 3/4. Side obstacles alone do not cause an unsafe turn.
    left_blocked = rays(); left_blocked[26:32] = 0.5
    d = HybridController().propose(action, left_blocked, state, now=0.0)
    assert d.mode in (NORMAL, CAUTION) and d.final_action[1] == action[1]
    right_blocked = rays(); right_blocked[0:6] = 0.5
    d = HybridController().propose(action, right_blocked, state, now=0.0)
    assert d.mode in (NORMAL, CAUTION) and d.final_action[1] == action[1]

    # 5. Both sides blocked: emergency, with no invented direction.
    both = ahead.copy(); both[0:6] = 0.5; both[26:32] = 0.5
    d = HybridController().propose(action, both, state, now=0.0)
    assert d.mode == EMERGENCY and d.avoidance_direction == NONE and d.final_action[0] == -1.0

    # 6/7. Side selection respects safe clearance and goal direction.
    left_safer = ahead.copy(); left_safer[0:6] = 3.0; left_safer[26:32] = 5.0
    d = HybridController().propose(action, left_safer, state, now=0.0)
    assert d.avoidance_direction == LEFT
    right_safer = ahead.copy(); right_safer[0:6] = 5.0; right_safer[26:32] = 3.0
    d = HybridController().propose(action, right_safer, state, now=0.0)
    assert d.avoidance_direction == RIGHT

    # 8. Invalid, infinite and out-of-range readings are treated as far.
    invalid = np.array([np.nan, np.inf, -1.0, 99.0] + [8.0] * 28, dtype=np.float32)
    d = HybridController().propose(action, invalid, state, now=0.0)
    assert d.mode == NORMAL and d.minimum_depth == 8.0

    # 9. Sudden obstacle appearance enters emergency.
    sudden = rays(); sudden[15] = 0.5
    d = HybridController().propose(action, sudden, state, now=0.0)
    assert d.mode == EMERGENCY and d.final_action[0] == -1.0

    # 10. Hysteresis and direction commitment.
    c = HybridController(direction_commitment_s=5.0)
    d = c.propose(action, left_safer, state, now=0.0)
    first = d.avoidance_direction
    d = c.propose(action, right_safer, state, now=1.0)
    assert d.avoidance_direction == first

    # 11. Clearance enters RECOVERY, then NORMAL after the hold interval.
    d = c.propose(action, rays(8.0), state, now=2.0)
    assert d.mode == RECOVERY
    d = c.propose(action, rays(8.0), state, now=3.0)
    assert d.mode == NORMAL

    # 12. Stuck detection is bounded and logged.
    c = HybridController(stuck_detection_window=3, minimum_progress_m=0.1)
    stuck_state = dict(state)
    c.propose(action, ahead, {**stuck_state, "goal_distance": 10.0}, now=0.0)
    c.propose(action, ahead, {**stuck_state, "goal_distance": 10.0}, now=1.0)
    d = c.propose(action, ahead, {**stuck_state, "goal_distance": 10.0}, now=2.0)
    assert d.stuck_event == "stuck_reassessment" and c.stuck_events >= 1

    # 13. Existing training convention: positive yaw action is left.
    c = HybridController(avoidance_yaw_magnitude=0.6)
    d = c.propose(action, left_safer, state, now=0.0)
    assert d.avoidance_direction == LEFT and d.final_action[1] > 0
    d = HybridController(avoidance_yaw_magnitude=0.6).propose(action, right_safer, state, now=0.0)
    assert d.avoidance_direction == RIGHT and d.final_action[1] < 0

    # 14. Proposal is separate from the PPO command (shadow-mode contract).
    original = action.copy()
    d = HybridController().propose(original, ahead, state, now=0.0)
    assert np.array_equal(original, action) and not np.array_equal(d.final_action, original)
    print("Hybrid controller V2 tests: PASS")


if __name__ == "__main__":
    main()
