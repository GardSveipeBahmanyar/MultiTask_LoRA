import gymnasium as gym
import metaworld  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import os

import argparse

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch

torch.set_num_threads(1)

seed = 42
model_folder = "models/"
parser = argparse.ArgumentParser()
parser.add_argument("--mt1_name", type=str, default="lever-pull-v3")
parser.add_argument("--timesteps", type=float, default=1e7)
args = parser.parse_args()
MT1_name = args.mt1_name
timesteps = int(args.timesteps)


def make_single():
    return gym.make("Meta-World/MT1", env_name=MT1_name, seed=seed)


if __name__ == "__main__":
    venv = make_vec_env(make_single, n_envs=1, vec_env_cls=SubprocVecEnv)

    model = PPO(
        "MlpPolicy",
        venv,
        verbose=1,
        device="cpu",
    )
    model.learn(total_timesteps=timesteps, log_interval=1)

    model.save(model_folder + MT1_name)
