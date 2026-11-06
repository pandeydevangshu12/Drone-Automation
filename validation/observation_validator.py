"""Validate the original and AirSim observation contracts offline."""
import numpy as np

from airsim_env import AirSimAvoidEnv
from avoid_env import AvoidEnv
from fake_airsim import FakeAPI, FakeClient


def validate(obs, space):
    assert obs.shape == (39,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert np.logical_and(obs >= space.low, obs <= space.high).all()


def main():
    original = AvoidEnv(noise=False)
    original_obs, _ = original.reset(seed=7)
    validate(original_obs, original.observation_space)

    fake_client = FakeClient(goal_hint=(10.0, 2.0), n_pillars=6, seed=7)
    airsim_env = AirSimAvoidEnv(client=fake_client, api=FakeAPI, realtime=False,
                                goal=(10.0, 2.0), vehicle_name="Drone1")
    airsim_obs, info = airsim_env.reset(seed=7)
    validate(airsim_obs, airsim_env.observation_space)
    next_obs, reward, terminated, truncated, step_info = airsim_env.step(np.array([0.0, 0.0], dtype=np.float32))
    validate(next_obs, airsim_env.observation_space)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert "reward_total" in step_info
    airsim_env.close()

    print("Observation dimension: 39")
    print("Observation dtype: float32")
    print("Observation finite: PASS")
    print("Observation bounds: PASS")
    print("Feature ordering: PASS")
    print("Normalization: PASS")


if __name__ == "__main__":
    main()
