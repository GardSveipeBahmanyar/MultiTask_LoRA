import gymnasium as gym
import metaworld  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.policies import ActorCriticPolicy
import os

import argparse
from datetime import datetime

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch

model_folder = "models/"
parser = argparse.ArgumentParser()
parser.add_argument("--mt1_name", type=str, default="lever-pull-v3")
parser.add_argument("--timesteps", type=float, default=1e7)
parser.add_argument("--nthreads", type=int, default=1)
parser.add_argument("--seed", type=int, default=12)
args = parser.parse_args()
MT1_name = args.mt1_name
timesteps = int(args.timesteps)
nthreads = args.nthreads
seed = args.seed

torch.set_num_threads(nthreads)

def make_single():
    return gym.make("Meta-World/MT1", env_name=MT1_name, seed=seed)


if __name__ == "__main__":
    venv = make_vec_env(make_single, n_envs=nthreads, vec_env_cls=SubprocVecEnv)

    model = PPO(
        # "MlpPolicy",
        ActorCriticPolicy,
        venv,
        verbose=1,
        device="cpu",
        policy_kwargs=dict(net_arch=[128, 128, 128]),
    )

    try:
        model.learn(total_timesteps=timesteps, log_interval=1)
    except KeyboardInterrupt:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        interrupt_path = os.path.join(model_folder, f"{MT1_name}_interrupt_{ts}")
        os.makedirs(model_folder, exist_ok=True)
        model.save(interrupt_path)
        print(f"\nInterrupted by user. Model saved to: {interrupt_path}")
    else:
        final_path = os.path.join(model_folder, MT1_name)
        os.makedirs(model_folder, exist_ok=True)
        model.save(final_path)
        print(f"Training complete. Model saved to: {final_path}")
