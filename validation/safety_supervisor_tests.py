"""Synthetic depth tests for the shadow-mode safety supervisor."""
import numpy as np

from safety_supervisor import ObstacleSafetySupervisor


def main():
    supervisor = ObstacleSafetySupervisor(safety_distance=2.0, emergency_distance=0.8)
    clear = np.full(32, 8.0, dtype=np.float32)
    action = np.array([1.0, 0.4], dtype=np.float32)

    d = supervisor.propose(action, clear)
    assert not d.intervention and np.allclose(d.supervised_action, action)

    near = clear.copy(); near[10] = 1.4
    d = supervisor.propose(action, near)
    assert d.intervention and d.trigger == "forward_speed_limit"
    assert d.supervised_action[0] < action[0]
    assert d.supervised_action[1] == action[1]
    assert d.supervised_forward_speed < 3.0

    emergency = clear.copy(); emergency[18] = 0.5
    d = supervisor.propose(action, emergency)
    assert d.intervention and d.trigger == "emergency_forward_stop"
    assert d.supervised_action[0] == -1.0
    assert d.supervised_action[1] == action[1]

    right_only = clear.copy(); right_only[0] = 1.0
    d = supervisor.propose(action, right_only)
    assert d.intervention, "right-side ray must be inside the default corridor"

    reverse = supervisor.propose(np.array([-1.0, -0.4], dtype=np.float32), near)
    assert reverse.supervised_action[0] == -1.0
    assert reverse.supervised_action[1] == -0.4

    print("Safety supervisor tests: PASS")


if __name__ == "__main__":
    main()
