import os
import torch
import gymnasium as gym
import metaworld  # noqa: F401
import torch as th
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.callbacks import (
    EvalCallback,
    ProgressBarCallback,
    CallbackList,
)
import argparse
from datetime import datetime
from mlflow_setup import MLflowCallback, load_model, log_model
from render_gif import RenderGifCallback
from success_calback import EvalSuccessRateCallback
from pydantic import BaseModel, model_validator
from typing import Optional
import warnings

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", message=".*Box observation space.*")
warnings.filterwarnings("ignore", message=".*not within the observation space.*")


class TrainingInfo(BaseModel):
    """
    Configuration container for a PPO training run.

    Attributes
    ----------
    model_folder : str
        Folder where run artifacts and models are written.
    mt1_name : str
        Meta-World MT1 task name.
    timesteps : int
        Total number of environment steps to train.
    nthreads : int
        Number of parallel environments/subprocesses.
    n_steps : int
        PPO rollout length; divided by `nthreads` when creating the model.
    seed : int
        Random seed for reproducibility.
    run_name : str
        Human-readable run name. If empty, it is auto-filled by `_set_run_name`.
    run_id : Optional[str]
        Existing MLflow run id to resume from; if provided, the corresponding model
        is loaded and continued.
    """

    model_folder: str = "models/"
    mt1_name: str
    timesteps: int
    n_threads: int
    n_steps: int
    metrics_logging_freq: int
    eval_calback_freq: int = 0
    stopp_calback_freq: int = 0
    render_end_only: bool
    seed: int
    run_name: str
    run_id: Optional[str] = None

    # Populate Optional fields if not initialized
    @model_validator(mode="after")
    def _set_run_name(self):
        if not self.run_name:
            self.run_name = (
                f"{self.mt1_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            )
        return self

    @model_validator(mode="after")
    def _set_freqs(self):
        self.metrics_logging_freq = self.metrics_logging_freq // self.n_threads
        if not self.eval_calback_freq:
            self.eval_calback_freq = self.metrics_logging_freq * 5
        if not self.stopp_calback_freq:
            self.stopp_calback_freq = self.eval_calback_freq * 4
        return self


def train(info: TrainingInfo):
    """
    Run PPO training on a Meta-World MT1 task with evaluation, logging, and artifacts.

    This constructs vectorized training and single evaluation environments, wires up
    callbacks for progress, periodic GIF rendering, success-rate evaluation, and
    MLflow logging, and then trains a PPO agent. On normal completion or keyboard
    interrupt, the model and artifacts are saved under `info.model_folder/info.run_name`.

    Parameters
    ----------
    info : TrainingInfo
        Structured configuration for the training run.
    """
    run_folder = os.path.join(info.model_folder, info.run_name)

    def make_single():
        return gym.make(
            "Meta-World/MT1",
            env_name=info.mt1_name,
        )

    venv = make_vec_env(
        make_single,
        n_envs=info.n_threads,
        vec_env_cls=SubprocVecEnv,
    )
    n_eval_episodes = 5

    evalenv = make_single()

    eval_callback = EvalCallback(
        evalenv,
        best_model_save_path=run_folder,
        log_path=run_folder,
        eval_freq=info.eval_calback_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
    )
    success_callback = EvalSuccessRateCallback(
        eval_env=evalenv,
        n_eval_episodes=50,
        eval_freq=info.stopp_calback_freq,
        success_threshold=0.95,
        verbose=1,
    )
    callback = CallbackList(
        [
            ProgressBarCallback(),
            RenderGifCallback(
                mt1_name=info.mt1_name,
                save_path=os.path.join(run_folder, info.mt1_name) + ".gif",
                n_steps=info.stopp_calback_freq,
                enabled=not render_end_only,
            ),
            eval_callback,
            success_callback,
            MLflowCallback(
                run_path=run_folder,
                log_every=info.metrics_logging_freq,
                eval_env=evalenv,
                n_eval_episodes=n_eval_episodes,
            ),
        ]
    )

    policy_kwargs = dict(
        activation_fn=th.nn.ReLU,
        net_arch=dict(pi=[512, 512, 512], vf=[512, 512, 512]),
    )
    if info.run_id:
        model, old_mt1_name = load_model(run_id=info.run_id, use_best=False, env=venv)
        print(
            f"Further training a model trained for the task {old_mt1_name} for the new task {info.mt1_name}"
        )
    else:
        model = PPO(
            # "MlpPolicy",
            ActorCriticPolicy,
            venv,
            policy_kwargs=policy_kwargs,
            device="cpu",
            verbose=1,
            # tensorboard_log="log",
            n_steps=info.n_steps // info.n_threads,
        )
    with mlflow.start_run(run_name=info.mt1_name):
        path = ""
        try:
            model.learn(
                total_timesteps=info.timesteps,
                log_interval=1,
                callback=callback,
                # tb_log_name=run_name,
            )
        except KeyboardInterrupt:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = os.path.join(run_folder, f"{info.mt1_name}_interrupt_{ts}")
            print(f"\nInterrupted by user. Model saved to: {path}")
        else:
            path = os.path.join(run_folder, info.mt1_name)
            print(f"Training complete. Model saved to: {path}")
        finally:
            os.makedirs(info.model_folder, exist_ok=True)
            log_model(
                path=path, run_folder=run_folder, model=model, mt1_name=info.mt1_name
            )


if __name__ == "__main__":
    model_folder = "models/"
    parser = argparse.ArgumentParser()
    parser.add_argument("--mt1_name", type=str, default="pick-place-v3")
    parser.add_argument("--timesteps", type=float, default=1e7)
    parser.add_argument("--nthreads", type=int, default=4)
    parser.add_argument("--n_steps", type=int, default=8194)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--run_id", type=str, default="")
    parser.add_argument("--render_end_only", type=str, default="n")
    parser.add_argument("--logging_freq", type=int, default=5000)
    args = parser.parse_args()
    MT1_name = args.mt1_name
    timesteps = int(args.timesteps)

    n_steps = args.n_steps
    nthreads = args.nthreads
    seed = args.seed
    run_name = args.run_name if args.run_name else ""
    render_end_only = args.render_end_only != "n"

    run_id = args.run_id if len(args.run_id) else None
    logging_freq = args.logging_freq

    torch.set_num_threads(nthreads)

    info = TrainingInfo(
        model_folder=model_folder,
        mt1_name=MT1_name,
        timesteps=timesteps,
        n_threads=nthreads,
        n_steps=n_steps,
        seed=seed,
        render_end_only=render_end_only,
        run_name=run_name,
        run_id=run_id,
        metrics_logging_freq=logging_freq,
    )
    train(info)
