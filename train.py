import os
import gymnasium as gym
import metaworld  # noqa: F401
import torch as th
import mlflow
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    ProgressBarCallback,
    CallbackList,
)
import os

import argparse
from datetime import datetime

from mlflow_setup import MLflowCallback, log_model

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch

model_folder = "models/"
parser = argparse.ArgumentParser()
parser.add_argument("--mt1_name", type=str, default="pick-place-v3")
parser.add_argument("--timesteps", type=float, default=1e7)
parser.add_argument("--n_envs", type=int, default=1)
parser.add_argument("--nthreads", type=int, default=4)
parser.add_argument("--seed", type=int, default=12)
parser.add_argument("--run_name", type=str, default="")
args = parser.parse_args()
MT1_name = args.mt1_name
timesteps = int(args.timesteps)
n_envs = args.n_envs

nthreads = args.nthreads
seed = args.seed
run_name = (
    args.run_name
    if args.run_name
    else f"{MT1_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
)

torch.set_num_threads(nthreads)


def make_single():
    return gym.make(
        "Meta-World/MT1",
        env_name=MT1_name,
    )


if __name__ == "__main__":
    run_folder = os.path.join(model_folder, run_name)
    venv = make_vec_env(make_single, n_envs=nthreads, vec_env_cls=SubprocVecEnv)

    evalenv = make_vec_env(make_single, n_envs=1)
    eval_callback = EvalCallback(
        evalenv,
        best_model_save_path=run_folder,
        log_path=run_folder,
        eval_freq=5000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )
    progress_callback = ProgressBarCallback()
    callback = CallbackList(
        [
            eval_callback,
            progress_callback,
            MLflowCallback(
                run_path=run_folder, log_every=5000, eval_env=evalenv, n_eval_episodes=5
            ),
        ]
    )

    policy_kwargs = dict(
        activation_fn=th.nn.ReLU,
        net_arch=dict(pi=[256, 256], qf=[256, 256]),
    )

    sac_hyperparams = dict(
        batch_size=500,  # Meta-World SAC: batch size per gradient step
        learning_rate=3e-4,  # Shared actor/critic LR in SB3 matches 3e-4 from paper
        gamma=0.99,
        tau=5e-3,
        train_freq=500,  # Collect 500 environment steps before each update phase
        gradient_steps=500,
        ent_coef="auto",  # Automatic entropy tuning
    )

    model = SAC(
        "MlpPolicy",
        venv,
        policy_kwargs=policy_kwargs,
        device="cpu",
        verbose=1,
        **sac_hyperparams,  # type: ignore
    )
    with mlflow.start_run(run_name=MT1_name):
        path = ""
        try:
            model.learn(
                total_timesteps=timesteps,
                log_interval=1,
                callback=callback,
                # tb_log_name=run_name,
            )
        except KeyboardInterrupt:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = os.path.join(run_folder, f"{MT1_name}_interrupt_{ts}")
            print(f"\nInterrupted by user. Model saved to: {path}")
        else:
            path = os.path.join(run_folder, MT1_name)
            print(f"Training complete. Model saved to: {path}")
        finally:
            os.makedirs(model_folder, exist_ok=True)
            log_model(path=path, run_folder=run_folder, model=model, mt1_name=MT1_name)
