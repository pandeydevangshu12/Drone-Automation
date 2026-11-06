"""Train PPO directly against the visible AirSim Blocks simulator.

This is intentionally a single-environment live-RPC trainer.  It is slower than
train_dr.py, but every observation and action comes from AirSimAvoidEnv.
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from airsim_env import AirSimAvoidEnv


class LiveAirSimEnv(AirSimAvoidEnv):
    """AirSimAvoidEnv with a learning reward instead of its deployment reward."""

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._reward_prev_dist = float(info["dist"])
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        dist = float(info["dist"])
        reward = self._reward_prev_dist - dist - 0.01
        if info["success"]:
            reward += 10.0
        if info["collision"]:
            reward -= 10.0
        if info["failsafe"]:
            reward -= 5.0
        self._reward_prev_dist = dist
        return obs, float(reward), terminated, truncated, info


class HoverDuringPPOUpdate(BaseCallback):
    """Keep the drone stationary while PPO performs its local gradient update."""

    def _on_rollout_end(self):
        env = self.training_env.envs[0].unwrapped
        env.client.hoverAsync(vehicle_name=env.vehicle)
        return True

    def _on_step(self):
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--out", default="runs/ppo_airsim_live")
    parser.add_argument("--resume", default="runs/ppo_avoid_dr/final.zip")
    parser.add_argument("--goal-north", type=float, default=15.0)
    parser.add_argument("--goal-east", type=float, default=0.0)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    env = LiveAirSimEnv(
        goal=(args.goal_north, args.goal_east),
        vehicle_name="Drone1",
        camera="front_center",
        depth_type="planar",
        realtime=True,
        random_yaw=False,
        command_duration=60.0,
    )

    try:
        if args.resume and os.path.exists(args.resume):
            print(f"Loading policy: {args.resume}", flush=True)
            model = PPO.load(args.resume, env=env, device="cpu")
        else:
            print("Starting a new PPO policy", flush=True)
            model = PPO(
                "MlpPolicy",
                env,
                n_steps=256,
                batch_size=64,
                n_epochs=10,
                learning_rate=3e-4,
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.005,
                clip_range=0.2,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                tensorboard_log="runs",
                device="cpu",
                verbose=1,
            )

        checkpoint = CheckpointCallback(
            save_freq=1_000,
            save_path=args.out,
            name_prefix="airsim_ppo",
        )
        callbacks = [checkpoint, HoverDuringPPOUpdate()]
        print(f"Training {args.steps} live AirSim steps; output: {args.out}", flush=True)
        model.learn(
            total_timesteps=args.steps,
            callback=callbacks,
            tb_log_name="ppo_airsim_live",
            reset_num_timesteps=False,
        )
        model.save(os.path.join(args.out, "final"))
        print(f"Saved {os.path.join(args.out, 'final.zip')}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
