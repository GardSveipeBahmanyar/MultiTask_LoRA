import os
import warnings
from datetime import datetime
from typing import Any, Optional
from stable_baselines3.common.policies import ActorCriticPolicy
import gymnasium as gym
import metaworld  # noqa: F401
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import torch
from train.LoRA import LoRAActorCriticPolicy
from train.callbacks import get_callbacks
from train.mlflow_setup import (
    ArtifactUploadError,
    dump_info,
    load_model,
    log_model,
    log_params,
)
from configs.config import ModelInfo, TrainingInfo


def _collect_ppo_kwargs(model_info: ModelInfo) -> dict[str, Any]:
    return {
        "device": model_info.device,
        "verbose": model_info.verbose,
        "n_steps": model_info.n_steps,
        "batch_size": model_info.batch_size,
        "learning_rate": model_info.learning_rate,
        "use_sde": model_info.use_sde,
        "ent_coef": model_info.ent_coef,
        "clip_range": model_info.clip_range,
        "gae_lambda": model_info.gae_lambda,
        "gamma": model_info.gamma,
        "vf_coef": model_info.vf_coef,
        "max_grad_norm": model_info.max_grad_norm,
        "n_epochs": model_info.n_epochs,
        "normalize_advantage": model_info.normalize_advantage,
    }


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", message=".*Box observation space.*")
warnings.filterwarnings("ignore", message=".*not within the observation space.*")


def get_envs(
    mt1_name: str,
    n_threads: int,
    seed: int | None = None,
    use_vec_normalize: bool = False,
) -> tuple[VecEnv, VecEnv]:
    def make_single():
        env = gym.make(
            "Meta-World/MT1",
            env_name=mt1_name,
        )
        return env

    venv = make_vec_env(
        make_single,
        n_envs=n_threads,
        seed=seed,
    )

    if use_vec_normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    evalenv = make_vec_env(
        make_single,
        n_envs=1,
        seed=seed,
    )
    if use_vec_normalize:
        evalenv = VecNormalize(
            evalenv,
            norm_obs=True,
            norm_reward=True,
            training=False,
        )
        evalenv.obs_rms = venv.obs_rms  # type: ignore
        evalenv.ret_rms = venv.ret_rms  # type: ignore

    return venv, evalenv  # type: ignore


def train(
    info: Optional[TrainingInfo] = None,
    *,
    progress_queue: Any | None = None,
    progress_id: str | None = None,
) -> str:
    training_info = info or TrainingInfo()
    lora_info = training_info.lora
    callback_info = training_info.callback
    model_info = training_info.model
    ppo_kwargs = _collect_ppo_kwargs(model_info)
    callback_info.callback_freq = max(
        256, callback_info.callback_freq // model_info.n_threads
    )

    venv, evalenv = get_envs(
        training_info.mt1_name,
        n_threads=model_info.n_threads,
        seed=training_info.seed,
        use_vec_normalize=training_info.vec_normalize,
    )

    model: BaseAlgorithm

    if lora_info is not None:
        if not training_info.run_id:
            raise ValueError("LoRA fine-tuning requires an existing run_id.")
        # Provide simple feedback as downloading artifacts can take time in batch runs
        if progress_queue is not None and progress_id is not None:
            try:
                progress_queue.put(
                    (
                        progress_id,
                        "warning",
                        f"Downloading artifacts for run_id={training_info.run_id} (LoRA base)…",
                    ),
                    block=False,
                )
            except Exception:
                pass
        # Load pretrained to ensure artifacts are available locally
        pretrained_model, old_mt1_name = load_model(
            run_id=training_info.run_id,
            use_best=training_info.use_best,
            env=venv,
        )
        if progress_queue is not None and progress_id is not None:
            try:
                progress_queue.put(
                    (
                        progress_id,
                        "warning",
                        "Artifact download complete.",
                    ),
                    block=False,
                )
            except Exception:
                pass
        # If using VecNormalize, load saved statistics into both envs
        if training_info.vec_normalize:
            try:
                from pathlib import Path
                vec_path = Path("models") / str(training_info.run_id) / "vecnormalize.pkl"
                if vec_path.exists():
                    base_train = venv.venv if isinstance(venv, VecNormalize) else venv
                    base_eval = evalenv.venv if isinstance(evalenv, VecNormalize) else evalenv
                    venv = VecNormalize.load(str(vec_path), base_train)  # type: ignore
                    venv.training = True  # type: ignore
                    evalenv = VecNormalize.load(str(vec_path), base_eval)  # type: ignore
                    evalenv.training = False  # type: ignore
                    evalenv.norm_reward = True  # type: ignore
            except Exception:
                pass
        if model_info.verbose:
            print(
                "Further training a model trained for the task "
                f"{old_mt1_name} for the new task {training_info.mt1_name} using LoRA adapters"
            )
        lora_kwargs = {
            **model_info.policy_kwargs,
            "pretrained_model": pretrained_model,
            "lora_rank": lora_info.lora_rank,
        }
        if lora_info.lora_alpha is not None:
            lora_kwargs["lora_alpha"] = lora_info.lora_alpha  # type: ignore
        if lora_info.lora_dropout:
            lora_kwargs["lora_dropout"] = lora_info.lora_dropout  # type: ignore
        model = PPO(
            LoRAActorCriticPolicy,
            venv,
            policy_kwargs=lora_kwargs,
            seed=training_info.seed,
            **ppo_kwargs,
        )
    else:
        if training_info.run_id:
            if progress_queue is not None and progress_id is not None:
                try:
                    progress_queue.put(
                        (
                            progress_id,
                            "warning",
                            f"Downloading artifacts for run_id={training_info.run_id}…",
                        ),
                        block=False,
                    )
                except Exception:
                    pass
            model, old_mt1_name = load_model(
                run_id=training_info.run_id, use_best=training_info.use_best, env=venv
            )
            if progress_queue is not None and progress_id is not None:
                try:
                    progress_queue.put(
                        (
                            progress_id,
                            "warning",
                            "Artifact download complete.",
                        ),
                        block=False,
                    )
                except Exception:
                    pass
            # Load VecNormalize stats if applicable
            if training_info.vec_normalize:
                try:
                    from pathlib import Path
                    vec_path = Path("models") / str(training_info.run_id) / "vecnormalize.pkl"
                    if vec_path.exists():
                        base_train = venv.venv if isinstance(venv, VecNormalize) else venv
                        base_eval = evalenv.venv if isinstance(evalenv, VecNormalize) else evalenv
                        venv = VecNormalize.load(str(vec_path), base_train)  # type: ignore
                        venv.training = True  # type: ignore
                        evalenv = VecNormalize.load(str(vec_path), base_eval)  # type: ignore
                        evalenv.training = False  # type: ignore
                        evalenv.norm_reward = True  # type: ignore
                except Exception:
                    pass
            model.set_env(venv)
            model.ent_coef = model_info.ent_coef
            if hasattr(model, "set_random_seed"):
                model.set_random_seed(training_info.seed)
            if model_info.verbose:
                print(
                    "Further training a model trained for the task "
                    f"{old_mt1_name} for the new task {training_info.mt1_name}\n"
                    f"Please note that the config from this run_id wil be used:{training_info.run_id}"
                )
            model.policy.optimizer = torch.optim.Adam(
                model.policy.optimizer.param_groups
            )

        else:
            model = PPO(
                model_info.policy,
                venv,
                policy_kwargs=dict(model_info.policy_kwargs),
                seed=training_info.seed,
                **ppo_kwargs,
            )

    # Ensure a unique run_folder for this execution to avoid cross-run artifact collisions
    # Use a timestamp suffix, e.g., models/<run_name>-YYYYMMDD-HHMMSS
    ts_suffix = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_run_folder = training_info.run_folder or os.path.join(training_info.model_folder, training_info.run_name or training_info.mt1_name)
    unique_run_folder = f"{base_run_folder}-{ts_suffix}"
    # Rebind the training_info.run_folder to the unique path for this session without triggering validators
    object.__setattr__(training_info, "run_folder", unique_run_folder)
    os.makedirs(training_info.run_folder, exist_ok=True)  # type: ignore
    # Create callbacks after envs are finalized
    callback = get_callbacks(
        training_info, callback_info, evalenv, progress_queue, progress_id
    )
    parent_run_id = os.environ.get("MLFLOW_BATCH_PARENT_RUN_ID")
    run_tags: dict[str, str] = {}
    if parent_run_id:
        run_tags["mlflow.parentRunId"] = parent_run_id

    # Prefer explicit run_name from config; fall back to task name when not provided
    run_kwargs: dict[str, Any] = {"run_name": training_info.run_name or training_info.mt1_name}
    if run_tags:
        run_kwargs["tags"] = run_tags
    if mlflow.active_run() is not None:
        run_kwargs["nested"] = True

    with mlflow.start_run(**run_kwargs) as active_run:
        run_identifier = active_run.info.run_id
        info_dict = dump_info(training_info)
        log_params(info_dict)
        path = ""
        min_chunk_size = model.n_steps * venv.num_envs
        if training_info.timesteps < min_chunk_size:  # type: ignore
            raise ValueError(
                "Total timesteps must be at least one full rollout across all environments; "
                f"got {training_info.timesteps}, requires >= {min_chunk_size}."
            )
        try:
            model.learn(
                total_timesteps=training_info.timesteps,  # type: ignore
                log_interval=1,
                callback=callback,
                progress_bar=progress_queue is None,
            )
        except KeyboardInterrupt:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = os.path.join(
                training_info.run_folder,  # type: ignore
                f"{training_info.mt1_name}_interrupt_{ts}",  # type: ignore
            )
            print(f"\nInterrupted by user. Model saved to: {path}")
        else:
            path = os.path.join(training_info.run_folder, training_info.mt1_name)  # type: ignore
            if model.verbose:
                print(f"Training complete. Model saved to: {path}")
        finally:
            os.makedirs(training_info.model_folder, exist_ok=True)
            # Save VecNormalize statistics for consistent eval/render
            try:
                if training_info.vec_normalize:
                    vec_path = os.path.join(training_info.run_folder or "", "vecnormalize.pkl")
                    if isinstance(venv, VecNormalize):
                        venv.save(vec_path)  # type: ignore
                    elif isinstance(evalenv, VecNormalize):
                        evalenv.save(vec_path)  # type: ignore
            except Exception:
                pass
            try:
                log_model(
                    path=path,
                    run_folder=training_info.run_folder,  # type: ignore
                    model=model,
                    mt1_name=training_info.mt1_name,
                    render=training_info.render,
                    end_gif_runs=getattr(training_info, "end_render_runs", 1),
                    vecnormalize_path=os.path.join(training_info.run_folder or "", "vecnormalize.pkl"),
                )
            except ArtifactUploadError as exc:
                message = (
                    f"MLflow artifact upload warning for '{training_info.mt1_name}': {exc}"
                )
                if progress_queue is not None and progress_id is not None:
                    try:
                        progress_queue.put((progress_id, "warning", message), block=False)
                    except Exception:
                        pass
                elif model.verbose:
                    print(message)
    return run_identifier
