import gymnasium as gym
import metaworld
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env

seed = 42

# def make_env():
#     env = gym.make("Meta-World/MT1",
#     env_name="reach-v3",
#     seed=seed,
#     render_mode="human",
#     )
#     return env
#
# num_envs = 1  # Number of parallel environments
# env = DummyVecEnv([make_env for _ in range(num_envs)])

env = gym.make(
    "Meta-World/MT1",
    env_name="reach-v3",
    seed=seed,
    render_mode="human"
    )

model = PPO("MlpPolicy", env, verbose=1)
print(type(model))
model.learn(total_timesteps=1000)
obs, info = env.reset()  # reset the environment

for i in range(500):
    action, _states = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    if terminated or truncated:
        obs, info = env.reset()
env.close()

# for _ in range(500):
#     a = env.action_space.sample()  # sample an action
#     obs, reward, terminated, truncated, info = env.step(a)
#     env.render()  # render the environment
#     if terminated or truncated:
#         obs, info = env.reset()
#
# env.close()
