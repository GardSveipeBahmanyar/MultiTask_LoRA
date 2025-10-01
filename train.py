import json
import os
import warnings
from datetime import datetime
from typing import Any, Dict, Iterable, Optional, Tuple

import gymnasium as gym
import metaworld  # noqa: F401
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import (
    CallbackList,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from LoRA import LoRAActorCriticPolicy
from mlflow_setup import MLflowCallback, load_model, log_model
from render_gif import RenderGifCallback
from success_calback import SuccessEntropyCallback
from configs.config import ModelInfo, TrainingInfo


def _collect_ppo_kwargs(model_info: ModelInfo) -> dict[str, Any]:
    return {
        "device": model_info.device,
        "verbose": model_info.verbose,
        "n_steps": model_info.n_steps,
        "batch_size": model_info.batch_size,
        "use_sde": model_info.use_sde,
        "ent_coef": model_info.ent_coef,
    }


def _stringify(value: Any) -> Any:
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return value


def _flatten_for_mlflow(prefix: str, value: Any) -> Iterable[Tuple[str, Any]]:
    if isinstance(value, dict):
        for key, val in value.items():
            new_key = f"{prefix}.{key}" if prefix else key
            yield from _flatten_for_mlflow(new_key, val)
    elif isinstance(value, (list, tuple)):
        serialized = json.dumps(
            [
                _stringify(item) if not isinstance(item, (dict, list, tuple)) else item
                for item in value
            ],
            default=_stringify,
        )
        yield prefix, serialized
    else:
        yield prefix, _stringify(value)


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", message=".*Box observation space.*")
warnings.filterwarnings("ignore", message=".*not within the observation space.*")


def train(info: Optional[TrainingInfo] = None) -> None:
    training_info = info or TrainingInfo()
    lora_info = training_info.lora
    callback_info = training_info.callback
    model_info = training_info.model
    ppo_kwargs = _collect_ppo_kwargs(model_info)

    thread_env_value = str(model_info.n_threads)
    os.environ["OMP_NUM_THREADS"] = thread_env_value
    os.environ["MKL_NUM_THREADS"] = thread_env_value

    callback_freq = max(1, callback_info.calback_freq // model_info.n_threads)

    run_folder = os.path.join(training_info.model_folder, training_info.run_name)  # type: ignore

    def make_single():
        env = gym.make(
            "Meta-World/MT1",
            env_name=training_info.mt1_name,
            reward_function_version="v1",
        )
        return env

    venv = make_vec_env(
        make_single,
        n_envs=model_info.n_threads,
    )

    evalenv = make_vec_env(
        make_single,
        n_envs=1,
    )

    eval_callback = EvalCallback(
        evalenv,
        best_model_save_path=run_folder,
        log_path=run_folder,
        eval_freq=callback_freq,
        n_eval_episodes=callback_info.n_eval_episodes,
        deterministic=True,
        render=False,
    )
    success_callback = SuccessEntropyCallback(
        eval_env=evalenv,
        n_eval_episodes=callback_info.n_eval_episodes,
        eval_freq=callback_freq * callback_info.success_multiplier,
        success_threshold=callback_info.success_threshold,
        verbose=0,
        deterministic=True,
    )
    callback = CallbackList(
        [
            RenderGifCallback(
                mt1_name=training_info.mt1_name,
                save_path=os.path.join(run_folder, training_info.mt1_name) + ".gif",
                n_steps=callback_info.success_multiplier * callback_freq,
                enabled=not callback_info.render_end_only,
            ),
            eval_callback,
            success_callback,
            MLflowCallback(
                run_path=run_folder,
                log_every=max(1, callback_freq * callback_info.mlflow_multiplier),
                eval_env=evalenv,
                n_eval_episodes=callback_info.n_eval_episodes,
            ),
        ]
    )

    model: BaseAlgorithm

    if lora_info is not None:
        if not training_info.run_id:
            raise ValueError("LoRA fine-tuning requires an existing run_id.")
        pretrained_model, old_mt1_name = load_model(
            run_id=training_info.run_id,
            use_best=False,
            env=venv,
        )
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
            **ppo_kwargs,
        )
    else:
        if training_info.run_id:
            model, old_mt1_name = load_model(
                run_id=training_info.run_id, use_best=False, env=venv
            )
            model.set_env(venv)
            model.policy.to(model_info.device)
            model.device = model.policy.device
            model.verbose = model_info.verbose
            model.n_steps = model_info.n_steps
            model.batch_size = model_info.batch_size
            model.use_sde = model_info.use_sde
            model.ent_coef = model_info.ent_coef
            print(
                "Further training a model trained for the task "
                f"{old_mt1_name} for the new task {training_info.mt1_name}"
            )
        else:
            model = PPO(
                model_info.policy,
                venv,
                policy_kwargs=dict(model_info.policy_kwargs),
                **ppo_kwargs,
            )

    with mlflow.start_run(run_name=training_info.mt1_name):
        info_dict = training_info.model_dump(mode="python")
        params: Dict[str, Any] = {}
        for key, value in _flatten_for_mlflow("", info_dict):
            params[key] = value
        mlflow.log_params(params)
        path = ""
        total_timesteps = int(training_info.timesteps)  # type: ignore[arg-type]
        repeat_steps = max(1, model_info.repeat_steps)
        base_chunk, remainder = divmod(total_timesteps, repeat_steps)
        chunks = [
            base_chunk + (1 if idx < remainder else 0) for idx in range(repeat_steps)
        ]
        chunks = [chunk for chunk in chunks if chunk > 0]
        if not chunks:
            chunks = [total_timesteps]
        try:
            for idx, chunk_steps in enumerate(chunks):
                reset_flag = idx == 0
                model.learn(
                    total_timesteps=chunk_steps,
                    log_interval=1,
                    callback=callback,
                    progress_bar=reset_flag,
                    reset_num_timesteps=reset_flag,
                )
        except KeyboardInterrupt:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = os.path.join(run_folder, f"{training_info.mt1_name}_interrupt_{ts}")
            print(f"\nInterrupted by user. Model saved to: {path}")
        else:
            path = os.path.join(run_folder, training_info.mt1_name)
            print(f"Training complete. Model saved to: {path}")
        finally:
            os.makedirs(training_info.model_folder, exist_ok=True)
            log_model(
                path=path,
                run_folder=run_folder,
                model=model,
                mt1_name=training_info.mt1_name,
            )
