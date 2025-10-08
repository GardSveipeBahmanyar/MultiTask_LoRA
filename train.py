import os
import warnings
from datetime import datetime
from typing import Any, Optional

import queue as queue_lib

import gymnasium as gym
import metaworld  # noqa: F401
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from LoRA import LoRAActorCriticPolicy
from mlflow_setup import (
    MLflowCallback,
    dump_info,
    load_model,
    log_model,
    log_params,
)
from render_gif import RenderGifCallback
from success_calback import SuccessEntropyCallback
from configs.config import ModelInfo, TrainingInfo


class _ProgressCallback(BaseCallback):
    def __init__(
        self,
        queue: Any,
        run_id: str,
        total_timesteps: int,
    ) -> None:
        super().__init__()
        self._queue = queue
        self._run_id = run_id
        self._total_timesteps = total_timesteps
        self._last_emitted = 0
        self._interval = max(1, total_timesteps // 200)

    def _notify(self, kind: str, value: int | None = None) -> None:
        try:
            self._queue.put((self._run_id, kind, value), block=False)
        except queue_lib.Full:  # pragma: no cover - safety net
            pass

    def _on_training_start(self) -> None:
        self._notify("start", self._total_timesteps)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_emitted >= self._interval:
            self._notify("update", self.num_timesteps)
            self._last_emitted = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self._notify("update", self.num_timesteps)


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
    }


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore", message=".*Box observation space.*")
warnings.filterwarnings("ignore", message=".*not within the observation space.*")


def train(
    info: Optional[TrainingInfo] = None,
    *,
    progress_queue: Any | None = None,
    progress_id: str | None = None,
) -> None:
    training_info = info or TrainingInfo()
    total_timesteps = int(training_info.timesteps)
    lora_info = training_info.lora
    callback_info = training_info.callback
    model_info = training_info.model
    ppo_kwargs = _collect_ppo_kwargs(model_info)
    seed = training_info.seed

    thread_env_value = str(model_info.n_threads)
    os.environ["OMP_NUM_THREADS"] = thread_env_value
    os.environ["MKL_NUM_THREADS"] = thread_env_value

    callback_freq = max(256, callback_info.calback_freq // model_info.n_threads)

    run_folder = os.path.join(training_info.model_folder, training_info.run_name)  # type: ignore

    def make_single():
        env = gym.make(
            "Meta-World/MT1",
            env_name=training_info.mt1_name,
        )
        return env

    venv = make_vec_env(
        make_single,
        n_envs=model_info.n_threads,
        seed=seed,
    )

    use_vec_normalize = training_info.vec_normalize
    if use_vec_normalize:
        venv = VecNormalize(
            venv,
            norm_obs=True,
            norm_reward=True,
            gamma=model_info.gamma,
        )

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
            gamma=model_info.gamma,
            training=False,
        )
        evalenv.obs_rms = venv.obs_rms
        evalenv.ret_rms = venv.ret_rms

    eval_callback = EvalCallback(
        evalenv,
        best_model_save_path=run_folder,
        log_path=run_folder,
        eval_freq=callback_freq,
        n_eval_episodes=callback_info.n_eval_episodes,
        deterministic=True,
        render=False,
        verbose=model_info.verbose,
    )
    success_callback = SuccessEntropyCallback(
        eval_env=evalenv,
        n_eval_episodes=callback_info.success_eval_episodes,
        eval_freq=callback_freq * callback_info.success_multiplier,
        success_threshold=callback_info.success_threshold,
        verbose=model_info.verbose,
        deterministic=True,
    )
    callbacks = [
        RenderGifCallback(
            mt1_name=training_info.mt1_name,
            save_path=os.path.join(run_folder, training_info.mt1_name) + ".gif",
            n_steps=callback_info.success_multiplier * callback_freq,
            enabled=not callback_info.render_end_only,
            verbose=model_info.verbose,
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

    progress_identifier = (
        progress_id or training_info.run_name or training_info.mt1_name
    )
    if progress_queue is not None and progress_identifier is not None:
        callbacks.append(
            _ProgressCallback(
                progress_queue,
                progress_identifier,
                total_timesteps=total_timesteps,
            )
        )

    callback = CallbackList(callbacks)

    model: BaseAlgorithm

    if lora_info is not None:
        if not training_info.run_id:
            raise ValueError("LoRA fine-tuning requires an existing run_id.")
        pretrained_model, old_mt1_name = load_model(
            run_id=training_info.run_id,
            use_best=False,
            env=venv,
        )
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
            seed=seed,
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
            model.learning_rate = model_info.learning_rate
            model.use_sde = model_info.use_sde
            model.ent_coef = model_info.ent_coef
            model.clip_range = model_info.clip_range
            model.gae_lambda = model_info.gae_lambda
            model.gamma = model_info.gamma
            model.vf_coef = model_info.vf_coef
            model.max_grad_norm = model_info.max_grad_norm
            model._setup_lr_schedule()
            if hasattr(model, "set_random_seed"):
                model.set_random_seed(seed)
            buffer_cls = model.rollout_buffer_class or type(model.rollout_buffer)
            model.rollout_buffer = buffer_cls(
                model.n_steps,
                model.observation_space,
                model.action_space,
                device=model.device,
                gamma=model.gamma,
                gae_lambda=model.gae_lambda,
                n_envs=model.n_envs,
                **getattr(model, "rollout_buffer_kwargs", {}),
            )
            if model_info.verbose:
                print(
                    "Further training a model trained for the task "
                    f"{old_mt1_name} for the new task {training_info.mt1_name}"
                )
        else:
            model = PPO(
                model_info.policy,
                venv,
                policy_kwargs=dict(model_info.policy_kwargs),
                target_kl=0.02,
                seed=seed,
                **ppo_kwargs,
            )

    os.makedirs(run_folder, exist_ok=True)
    parent_run_id = os.environ.get("MLFLOW_BATCH_PARENT_RUN_ID")
    run_tags: dict[str, str] = {}
    if parent_run_id:
        run_tags["mlflow.parentRunId"] = parent_run_id

    run_kwargs: dict[str, Any] = {"run_name": training_info.mt1_name}
    if run_tags:
        run_kwargs["tags"] = run_tags
    if mlflow.active_run() is not None:
        run_kwargs["nested"] = True

    with mlflow.start_run(**run_kwargs):
        info_dict = dump_info(training_info, run_folder)
        log_params(info_dict)
        path = ""
        min_chunk_size = model.n_steps * venv.num_envs
        if total_timesteps < min_chunk_size:
            raise ValueError(
                "Total timesteps must be at least one full rollout across all environments; "
                f"got {total_timesteps}, requires >= {min_chunk_size}."
            )
        try:
            model.learn(
                total_timesteps=total_timesteps,
                log_interval=1,
                callback=callback,
                progress_bar=progress_queue is None,
            )
        except KeyboardInterrupt:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = os.path.join(run_folder, f"{training_info.mt1_name}_interrupt_{ts}")
            print(f"\nInterrupted by user. Model saved to: {path}")
        else:
            path = os.path.join(run_folder, training_info.mt1_name)
            if model.verbose:
                print(f"Training complete. Model saved to: {path}")
        finally:
            os.makedirs(training_info.model_folder, exist_ok=True)
            log_model(
                path=path,
                run_folder=run_folder,
                model=model,
                mt1_name=training_info.mt1_name,
                render_best=True,
            )
