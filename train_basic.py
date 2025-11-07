import gymnasium as gym
import metaworld

from stable_baselines3 import PPO

env = gym.make(
    "Meta-World/MT1",
    env_name="pick-place-v3",
)

model = PPO(
    "MlpPolicy",
    env,
    *hyperparams,
)
model.learn(total_timesteps=25000)
