"""Small, resumable PPO fine-tuning runs against real AirSim."""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from airsim_env import AirSimAvoidEnv


class AirSimStatsCallback(BaseCallback):
    def _on_step(self):
        for info in self.locals.get("infos", []):
            for key in ("reward_progress", "reward_collision", "reward_success", "reward_failsafe"):
                if key in info:
                    self.logger.record(f"airsim/{key}", info[key])
        return True


class HoverDuringUpdate(BaseCallback):
    def _on_rollout_end(self):
        env = self.training_env.envs[0].unwrapped
        env.client.hoverAsync(vehicle_name=env.vehicle)
        return True

    def _on_step(self):
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--goal", default="10,0")
    p.add_argument("--vehicle", default="Drone1")
    p.add_argument("--depth-type", choices=["planar", "perspective"], default="planar")
    p.add_argument("--out", default="runs/ppo_airsim_finetuned")
    p.add_argument("--max-steps", type=int, default=200)
    args = p.parse_args()
    goal = tuple(float(x) for x in args.goal.split(","))
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "checkpoints"), exist_ok=True)
    env = AirSimAvoidEnv(goal=goal, vehicle_name=args.vehicle, depth_type=args.depth_type,
                         max_steps=args.max_steps, realtime=True, command_duration=60.0)
    model = PPO.load(args.model, env=env, device="cpu")
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        raise ValueError("model and AirSim environment spaces are incompatible")
    checkpoint = CheckpointCallback(save_freq=512, save_path=os.path.join(args.out, "checkpoints"),
                                    name_prefix="ppo_airsim")
    callbacks = [checkpoint, AirSimStatsCallback(), HoverDuringUpdate()]
    try:
        print(f"Fine-tuning {args.model} for {args.steps} live AirSim steps", flush=True)
        model.learn(total_timesteps=args.steps, callback=callbacks,
                    tb_log_name="ppo_airsim_finetuned", reset_num_timesteps=False)
        model.save(os.path.join(args.out, "final"))
        print(f"Saved {os.path.join(args.out, 'final.zip')}", flush=True)
    except KeyboardInterrupt:
        model.save(os.path.join(args.out, "interrupted"))
        print(f"Interrupted; saved {os.path.join(args.out, 'interrupted.zip')}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
