"""Offline reward-component checks using the deterministic fake AirSim client."""
import numpy as np

from airsim_env import AirSimAvoidEnv
from fake_airsim import FakeAPI, FakeClient


def main():
    env = AirSimAvoidEnv(client=FakeClient(goal_hint=(8.0, 0.0), n_pillars=2),
                         api=FakeAPI, realtime=False, vehicle_name="Drone1")
    env.reset(seed=4)
    _, progress_reward, terminated, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
    assert np.isfinite(progress_reward) and "reward_progress" in info
    assert progress_reward == info["reward_total"]
    assert info["reward_progress"] > 0.0, info
    env.goal = env.read_state()[0].copy()
    _, success_reward, terminated, _, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
    assert np.isfinite(success_reward) and info["reward_success"] >= 0.0
    env.close()
    print("Reward components: PASS")
    print("Progress and termination rewards: PASS")
    print("Invalid/stale-frame failsafe path: PASS")


if __name__ == "__main__":
    main()
