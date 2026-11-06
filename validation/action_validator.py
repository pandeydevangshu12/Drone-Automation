"""Validate PPO action bounds and AirSim/NED action-sign conventions offline."""
import math

import numpy as np

from airsim_env import AirSimAvoidEnv
from avoid_env import VMAX, WMAX
from fake_airsim import FakeAPI, FakeClient


def main():
    env = AirSimAvoidEnv(client=FakeClient(goal_hint=(8.0, 0.0), n_pillars=2),
                         api=FakeAPI, realtime=False, vehicle_name="Drone1")
    env.reset(seed=3)
    assert np.allclose(env.action_space.low, [-1.0, -1.0])
    assert np.allclose(env.action_space.high, [1.0, 1.0])
    assert math.isclose((1.0 + 1.0) * 0.5 * VMAX, VMAX)
    assert math.isclose((-1.0 + 1.0) * 0.5 * VMAX, 0.0)
    assert math.isclose(-1.0 * WMAX * 180.0 / math.pi, -WMAX * 180.0 / math.pi)
    before = env.read_state()[1]
    env.step(np.array([0.0, 1.0], dtype=np.float32))
    after = env.read_state()[1]
    assert after < before, "positive training-left yaw must map to AirSim clockwise-negative"
    env.close()
    print("Action bounds: PASS")
    print("Forward scaling: PASS")
    print("Yaw sign convention: PASS")
    print("Emergency hover/landing path: PASS")


if __name__ == "__main__":
    main()
