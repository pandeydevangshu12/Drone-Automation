"""
Retrain the PPO obstacle-avoidance policy with domain randomization.

    python train_dr.py                                  # from scratch, 5M steps, 8 envs
    python train_dr.py --steps 8000000 --envs 12
    python train_dr.py --resume runs/ppo_avoid_dr/final.zip --steps 4000000   # recommended: continue the DR model
                                                         # (now with random camera frame rate + latency)
    tensorboard --logdir runs                           # custom/success_rate, collision_rate, level

Needs avoid_env.py and avoid_env_dr.py in the same folder. Output: runs/ppo_avoid_dr2/final.zip

Notes
- Training success will look LOWER than your first run (e.g. 80-90 % at level 4 instead of 97 %): the drone now has a
  0.5 m collision radius and random lag / delay / wind / sensor faults. That is expected. Judge the new model with
  stress_test.py, the same table as before, and compare the two.
- Warm start (--resume) is usually faster, but if progress stalls try from scratch.
"""
import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from avoid_env_dr import AvoidEnvDR


class CurriculumLogger(BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_end(self):
        buf = self.model.ep_info_buffer
        if len(buf):
            self.logger.record("custom/success_rate", float(np.mean([e["success"] for e in buf])))
            self.logger.record("custom/collision_rate", float(np.mean([e["collision"] for e in buf])))
            self.logger.record("custom/level", float(np.mean([e["level"] for e in buf])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--out", type=str, default="runs/ppo_avoid_dr2")
    p.add_argument("--resume", type=str, default=None, help="path to a .zip to continue from")
    p.add_argument("--promote-at", type=float, default=0.8,
                   help="success rate needed to move up a level (lower it, e.g. 0.7, if training never reaches level 4)")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    env = make_vec_env(
        AvoidEnvDR,
        n_envs=args.envs,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=dict(dr=True, promote_at=args.promote_at),
        monitor_kwargs=dict(info_keywords=("success", "collision", "level")),
    )

    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=512,
            batch_size=512,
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

    callbacks = [
        CheckpointCallback(save_freq=max(250_000 // args.envs, 1), save_path=args.out, name_prefix="ckpt"),
        CurriculumLogger(),
    ]
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name="ppo_avoid_dr2",
                reset_num_timesteps=args.resume is None)
    model.save(os.path.join(args.out, "final"))
    print("saved", os.path.join(args.out, "final.zip"))


if __name__ == "__main__":
    main()