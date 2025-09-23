import os
import argparse
import warnings
from datetime import datetime
from typing import Optional, Sequence

import gymnasium as gym
import metaworld  # noqa: F401
import mlflow
import torch as th
import torch
from pydantic import BaseModel, model_validator
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import (
    CallbackList,
    EvalCallback,
    ProgressBarCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from LoRA import LoRAActorCriticPolicy
from mlflow_setup import MLflowCallback, load_model, log_model
from render_gif import RenderGifCallback
from success_calback import EvalSuccessRateCallback

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", message=".*Box observation space.*")
warnings.filterwarnings("ignore", message=".*not within the observation space.*")


class TrainingInfo(BaseModel):
    """
    Configuration container for a Meta-World training run.

    Attributes
    ----------
    algorithm : str
        Reinforcement learning algorithm to use ("ppo" or "sac").
    model_folder : str
        Folder where run artifacts and models are written.
    mt1_name : str
        Meta-World MT1 task name.
    timesteps : int
        Total number of environment steps to train.
    n_threads : int
        Number of parallel environments/subprocesses.
    n_steps : int
        PPO rollout length; divided by `n_threads` when creating the model; ignored when
        using SAC.
    metrics_logging_freq : int
        Frequency (per environment call) for MLflow metric logging.
    eval_calback_freq : int
        Evaluation callback frequency; auto-populated if zero.
    stopp_calback_freq : int
        Early stopping callback frequency; auto-populated if zero.
    render_end_only : bool
        Whether to wait until training finishes before producing GIF renders.
    seed : int
        Random seed for reproducibility.
    run_name : str
        Human-readable run name. If empty, it is auto-filled by `_set_run_name`.
    run_id : Optional[str]
        Existing MLflow run id to resume from or adapt via LoRA.
    use_lora : bool
        Enable LoRA fine-tuning using a pretrained checkpoint referenced by `run_id`.
    lora_rank : int
        Rank of the LoRA adapters when `use_lora` is enabled.
    lora_alpha : Optional[float]
        Scaling parameter for the LoRA adapters; defaults to `lora_rank` when `None`.
    lora_dropout : float
        Dropout probability applied inside the LoRA adapters.
    """

    algorithm: str = "ppo"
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
    use_lora: bool = False
    lora_rank: int = 4
    lora_alpha: Optional[float] = None
    lora_dropout: float = 0.0

    @model_validator(mode="after")
    def _set_run_name(self):
        if not self.run_name:
            self.run_name = (
                f"{self.mt1_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            )
        return self

    @model_validator(mode="after")
    def _normalise_frequencies(self):
        self.algorithm = self.algorithm.lower()
        if self.algorithm not in {"ppo", "sac"}:
            raise ValueError("algorithm must be either 'ppo' or 'sac'")
        if self.n_threads <= 0:
            raise ValueError("n_threads must be positive")
        self.metrics_logging_freq = max(1, self.metrics_logging_freq // self.n_threads)
        if not self.eval_calback_freq:
            self.eval_calback_freq = self.metrics_logging_freq * 5
        if not self.stopp_calback_freq:
            self.stopp_calback_freq = self.eval_calback_freq * 4
        if self.lora_rank <= 0:
            raise ValueError("lora_rank must be positive")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError("lora_dropout must be in [0, 1)")
        return self


def train(info: TrainingInfo) -> None:
    """
    Run Meta-World MT1 training with evaluation, logging, and artifact handling.

    This constructs vectorized training and single evaluation environments, wires up
    callbacks for progress, periodic GIF rendering, success-rate evaluation, and
    MLflow logging, and then trains either a PPO or SAC agent. On normal completion
    or keyboard interrupt, the model and artifacts are saved under
    `info.model_folder/info.run_name`.
    """

    run_folder = os.path.join(info.model_folder, info.run_name)

    def make_single():
        return gym.make("Meta-World/MT1", env_name=info.mt1_name)

    venv = make_vec_env(
        make_single,
        n_envs=info.n_threads,
        vec_env_cls=SubprocVecEnv,
    )

    evalenv = make_single()
    n_eval_episodes = 5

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
        success_threshold=0.80,
        verbose=1,
    )
    callback = CallbackList(
        [
            ProgressBarCallback(),
            # RenderGifCallback(
            #     mt1_name=info.mt1_name,
            #     save_path=os.path.join(run_folder, info.mt1_name) + ".gif",
            #     n_steps=info.stopp_calback_freq,
            #     enabled=not info.render_end_only,
            # ),
            # eval_callback,
            # success_callback,
            # MLflowCallback(
            #     run_path=run_folder,
            #     log_every=info.metrics_logging_freq,
            #     eval_env=evalenv,
            #     n_eval_episodes=n_eval_episodes,
            # ),
        ]
    )

    model: BaseAlgorithm
    if info.algorithm == "ppo":
        policy_kwargs = dict(
            activation_fn=th.nn.ReLU,
            net_arch=dict(pi=[400, 400, 400], vf=[400, 400, 400]),
        )

        if info.use_lora:
            if not info.run_id:
                raise ValueError("LoRA fine-tuning requires an existing run_id.")
            pretrained_model, old_mt1_name = load_model(
                run_id=info.run_id,
                use_best=False,
                env=venv,
            )
            print(
                "Further training a model trained for the task "
                f"{old_mt1_name} for the new task {info.mt1_name} using LoRA adapters"
            )
            lora_kwargs = dict(
                pretrained_model=pretrained_model,
                lora_rank=info.lora_rank,
            )
            if info.lora_alpha is not None:
                lora_kwargs["lora_alpha"] = info.lora_alpha
            if info.lora_dropout:
                lora_kwargs["lora_dropout"] = info.lora_dropout
            model = PPO(
                LoRAActorCriticPolicy,
                venv,
                policy_kwargs=lora_kwargs,
                device="cpu",
                verbose=1,
                n_steps=info.n_steps // info.n_threads,
            )
        else:
            if info.run_id:
                model, old_mt1_name = load_model(
                    run_id=info.run_id, use_best=False, env=venv
                )
                model.n_steps = info.n_steps // info.n_threads
                print(
                    "Further training a model trained for the task "
                    f"{old_mt1_name} for the new task {info.mt1_name}"
                )
            else:
                model = PPO(
                    "MLPolicy",
                    venv,
                    policy_kwargs=policy_kwargs,
                    device="cpu",
                    verbose=1,
                    n_steps=info.n_steps // info.n_threads,
                )
    elif info.algorithm == "sac":
        if info.use_lora:
            raise ValueError("LoRA fine-tuning is currently supported only for PPO.")
        if info.run_id:
            raise ValueError(
                "Loading pretrained checkpoints is only supported with PPO."
            )
        sac_policy_kwargs = dict(
            activation_fn=th.nn.ReLU,
            net_arch=dict(pi=[400, 400, 400], qf=[400, 400, 400]),
        )
        model = SAC(
            "MlpPolicy",
            venv,
            policy_kwargs=sac_policy_kwargs,
            device="cpu",
            verbose=1,
            buffer_size=int(1e6),
            batch_size=1280,
            learning_starts=4000,
            ent_coef="auto_1.0",
            target_entropy="auto",
        )
    else:
        raise AssertionError(f"Unsupported algorithm: {info.algorithm}")

    with mlflow.start_run(run_name=info.mt1_name):
        path = ""
        try:
            model.learn(
                total_timesteps=info.timesteps,
                log_interval=1,
                callback=callback,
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train RL agents on Meta-World MT1 tasks using PPO or SAC."
    )
    parser.add_argument(
        "--algorithm",
        choices=["ppo", "sac"],
        default="ppo",
        help="Reinforcement learning algorithm to use",
    )
    parser.add_argument(
        "--mt1-name", "--mt1_name", dest="mt1_name", type=str, default="pick-place-v3"
    )
    parser.add_argument("--timesteps", type=float, default=1e7)
    parser.add_argument(
        "--nthreads", "--n-threads", dest="n_threads", type=int, default=4
    )
    parser.add_argument(
        "--n_steps", "--n-steps", dest="n_steps", type=int, default=8194
    )
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument(
        "--run-name", "--run_name", dest="run_name", type=str, default=""
    )
    parser.add_argument("--run-id", "--run_id", dest="run_id", type=str, default=None)
    parser.add_argument(
        "--render-end-only",
        "--render_end_only",
        dest="render_end_only",
        action="store_true",
    )
    parser.add_argument(
        "--no-render-end-only",
        "--no_render_end_only",
        dest="render_end_only",
        action="store_false",
    )
    parser.set_defaults(render_end_only=False)
    parser.add_argument(
        "--logging-freq", "--logging_freq", dest="logging_freq", type=int, default=5000
    )
    parser.add_argument(
        "--use-lora", "--use_lora", dest="use_lora", action="store_true"
    )
    parser.add_argument(
        "--lora-rank", "--lora_rank", dest="lora_rank", type=int, default=4
    )
    parser.add_argument(
        "--lora-alpha", "--lora_alpha", dest="lora_alpha", type=float, default=None
    )
    parser.add_argument(
        "--lora-dropout", "--lora_dropout", dest="lora_dropout", type=float, default=0.0
    )

    args = parser.parse_args(argv)

    torch.set_num_threads(args.n_threads)

    info = TrainingInfo(
        algorithm=args.algorithm,
        model_folder="models/",
        mt1_name=args.mt1_name,
        timesteps=int(args.timesteps),
        n_threads=args.n_threads,
        n_steps=args.n_steps,
        seed=args.seed,
        render_end_only=args.render_end_only,
        run_name=args.run_name,
        run_id=args.run_id or None,
        metrics_logging_freq=args.logging_freq,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    train(info)


if __name__ == "__main__":
    main()
