"""
Tests for the PPO drone policy (final_model.zip).

Run:
    python test_model.py                       # sanity tests only
    python test_model.py --env my_env:make_env # + rollout evaluation
"""
import argparse
import importlib
import numpy as np
from stable_baselines3 import PPO

MODEL_PATH = "final_model.zip"


def sanity_tests(model):
    print("== Sanity tests (no environment needed) ==")
    obs_space, act_space = model.observation_space, model.action_space
    print("obs space:", obs_space)
    print("act space:", act_space)
    assert obs_space.shape == (39,), "obs shape changed"
    assert act_space.shape == (2,), "action shape changed"

    rng = np.random.default_rng(0)
    obs = rng.uniform(obs_space.low, obs_space.high, size=(256, 39)).astype(np.float32)

    actions, _ = model.predict(obs, deterministic=True)
    assert actions.shape == (256, 2)
    assert np.all(actions >= act_space.low) and np.all(actions <= act_space.high)
    print("PASS: actions have the right shape and stay inside [-1, 1]")

    assert np.isfinite(actions).all()
    print("PASS: no NaN/Inf in outputs")

    a2, _ = model.predict(obs, deterministic=True)
    assert np.allclose(actions, a2)
    print("PASS: deterministic predict is repeatable")

    single = np.stack([model.predict(o, deterministic=True)[0] for o in obs[:10]])
    assert np.allclose(single, actions[:10], atol=1e-5)
    print("PASS: single and batched inference agree")

    import torch as th
    with th.no_grad():
        v = model.policy.predict_values(th.as_tensor(obs[:32]))
    assert th.isfinite(v).all()
    print("PASS: value head finite")

    assert actions.std(axis=0).min() > 1e-3, "policy output is nearly constant"
    print("PASS: policy output varies with observation")


def rollout_eval(model, env, episodes=50, deterministic=True):
    print(f"\n== Rollout evaluation ({episodes} episodes) ==")
    rets, lens, succ, coll = [], [], [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=ep)
        done, ret, steps = False, 0.0, 0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            ret += r
            steps += 1
            done = terminated or truncated
        rets.append(ret)
        lens.append(steps)
        succ.append(float(info.get("success", 0)))
        coll.append(float(info.get("collision", 0)))
    print(f"mean return   : {np.mean(rets):.2f} +/- {np.std(rets):.2f}")
    print(f"mean ep length: {np.mean(lens):.1f}")
    print(f"success rate  : {np.mean(succ):.1%}")
    print(f"collision rate: {np.mean(coll):.1%}")
    print("(training log, last 100 eps at level 4: ~97% success, ~3% collision, "
          "return ~17.4, length ~47)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_PATH)
    p.add_argument("--env", default=None, help="module:function returning your env")
    p.add_argument("--episodes", type=int, default=50)
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    sanity_tests(model)

    if args.env:
        mod, fn = args.env.split(":")
        env = getattr(importlib.import_module(mod), fn)()
        rollout_eval(model, env, args.episodes)