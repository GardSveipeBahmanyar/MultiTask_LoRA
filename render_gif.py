import numpy as np
from stable_baselines3 import PPO
import gymnasium as gym
import imageio.v2 as iio


def render_gif(mt1_name: str, model: PPO, path: str):
    env = gym.make(
        "Meta-World/MT1",
        env_name=mt1_name,
        render_mode="rgb_array",
        camera_name="corner",
    )  # single environment
    frames = []
    obs, info = env.reset()  # reset the environment

    for _ in range(100):
        a, _ = model.predict(obs)
        obs, reward, terminated, truncated, info = env.step(a)
        frames.append(np.rot90(env.render(), 2))  # type: ignore

    env.close()

    iio.mimsave(path, frames, fps=20, loop=0)
