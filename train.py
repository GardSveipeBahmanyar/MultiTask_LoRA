import os
import gymnasium as gym
import metaworld  # noqa: F401
import torch as th
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import argparse
from datetime import datetime

from mlflow_setup import MLflowCallback, log_model
from git import Repo


model_folder = "models/"
parser = argparse.ArgumentParser()
parser.add_argument("--mt1_name", type=str, default="lever-pull-v3")
parser.add_argument("--timesteps", type=float, default=1e6)
parser.add_argument("--n_envs", type=int, default=1)
args = parser.parse_args()
MT1_name = args.mt1_name
timesteps = int(args.timesteps)
n_envs = args.n_envs


def make_single():
    return gym.make(
        "Meta-World/MT1",
        env_name=MT1_name,
    )


if __name__ == "__main__":
    venv = make_vec_env(make_single, n_envs=1, vec_env_cls=SubprocVecEnv)

    policy_kwargs = dict(
        activation_fn=th.nn.ReLU,
        # three hidden layers of 400 units for BOTH actor (pi) and critic (vf)
        net_arch=dict(pi=[400, 400, 400], vf=[400, 400, 400]),
        # SB3 uses orthogonal init by default; MetaWorld repo uses He/Kaiming.
        # Turning this off makes SB3 closer to that setup.
        ortho_init=False,
    )

    model = PPO(
        "MlpPolicy",
        venv,
        policy_kwargs=policy_kwargs,
        device="cpu",
        verbose=1,
        tensorboard_log="log",
    )
    with mlflow.start_run(run_name=MT1_name):
        path = ""
        try:
            model.learn(
                total_timesteps=timesteps,
                log_interval=1,
                callback=MLflowCallback(log_every=1000),
            )
        except KeyboardInterrupt:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = os.path.join(model_folder, f"{MT1_name}_interrupt_{ts}")
            print(f"\nInterrupted by user. Model saved to: {path}")
        else:
            path = os.path.join(model_folder, MT1_name)
            print(f"Training complete. Model saved to: {path}")
        finally:
            os.makedirs(model_folder, exist_ok=True)
            log_model(path, model)
