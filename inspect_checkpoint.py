
from stable_baselines3 import PPO
import numpy as np

MODEL_PATH = "runs/ppo_avoid_dr/final.zip"

print("Loading existing PPO checkpoint...")

model = PPO.load(MODEL_PATH, device="cpu")

print("\n========== MODEL INFORMATION ==========")

print("Algorithm:", type(model).__name__)

print("\nObservation space:")
print(model.observation_space)

print("\nAction space:")
print(model.action_space)

print("\nObservation shape:")
print(model.observation_space.shape)

print("\nAction shape:")
print(model.action_space.shape)

print("\nAction bounds:")

if hasattr(model.action_space, "low"):
    print("Low:", model.action_space.low)
    print("High:", model.action_space.high)

print("\n========== PPO CONFIGURATION ==========")

print("Learning rate:", model.learning_rate)
print("Gamma:", model.gamma)
print("GAE lambda:", model.gae_lambda)
print("Clip range:", model.clip_range)
print("Entropy coefficient:", model.ent_coef)
print("Value coefficient:", model.vf_coef)
print("Rollout steps:", model.n_steps)
print("Minibatch size:", model.batch_size)
print("Epochs:", model.n_epochs)

print("\n========== POLICY ARCHITECTURE ==========")

print(model.policy)

print("\n========== TEST INFERENCE ==========")

obs = np.zeros(
    model.observation_space.shape,
    dtype=np.float32
)

action, state = model.predict(
    obs,
    deterministic=True
)

print("Test observation:", obs)
print("Predicted action:", action)
print("Action shape:", action.shape)

print("\nCheckpoint inspection completed.")
