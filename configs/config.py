from __future__ import annotations
from copy import deepcopy
from datetime import datetime
from importlib import import_module
import os
from pathlib import Path
from typing import Any, Optional

import secrets

from pydantic import BaseModel, ConfigDict, Field, model_validator

import yaml

_CONFIG_PATH = Path(__file__).with_name("config_defaults.yaml")

with _CONFIG_PATH.open("r", encoding="utf-8") as file:
    _DEFAULTS: dict[str, Any] = yaml.safe_load(file)


def _resolve_attr(path: str) -> Any:
    module_path, _, attr_name = path.rpartition(".")
    if not module_path:
        msg = f"Invalid import path for attribute resolution: '{path}'"
        raise ValueError(msg)
    module = import_module(module_path)
    return getattr(module, attr_name)


def _policy_kwargs_factory() -> dict[str, Any]:
    policy_kwargs = deepcopy(_DEFAULTS["model"]["policy_kwargs"])
    activation = policy_kwargs.get("activation_fn")
    if isinstance(activation, str):
        policy_kwargs["activation_fn"] = _resolve_attr(activation)
    return policy_kwargs


_CALLBACK_DEFAULTS = _DEFAULTS["callback"]
_LORA_DEFAULTS = _DEFAULTS["lora"]
_MODEL_DEFAULTS = _DEFAULTS["model"]
_TRAINING_DEFAULTS = _DEFAULTS["training"]


class CallbackInfo(BaseModel):
    """Callback-related configuration."""

    model_config = ConfigDict(validate_assignment=True)

    callback_freq: int = Field(default=_CALLBACK_DEFAULTS["calback_freq"], ge=1)
    mlflow_multiplier: int = Field(default=_CALLBACK_DEFAULTS["mlflow_multiplier"])
    success_multiplier: int = Field(default=_CALLBACK_DEFAULTS["success_multiplier"])
    success_threshold: float = Field(default=_CALLBACK_DEFAULTS["success_threshold"])
    success_eval_episodes: int = Field(
        default=_CALLBACK_DEFAULTS["success_eval_episodes"]
    )
    stop_on_success: bool = Field(default=_CALLBACK_DEFAULTS["stop_on_success"])
    render_end_only: bool = Field(default=_CALLBACK_DEFAULTS["render_end_only"])
    n_eval_episodes: int = Field(default=_CALLBACK_DEFAULTS["n_eval_episodes"], ge=1)
    live_reward_plot: bool = Field(
        default=_CALLBACK_DEFAULTS.get("live_reward_plot", False)
    )


class LoraInfo(BaseModel):
    """LoRA-specific configuration parameters."""

    model_config = ConfigDict(validate_assignment=True)

    lora_rank: int = Field(default=_LORA_DEFAULTS["lora_rank"], ge=1)
    lora_alpha: Optional[float] = Field(default=_LORA_DEFAULTS.get("lora_alpha"), gt=0)
    lora_dropout: float = Field(default=_LORA_DEFAULTS["lora_dropout"], ge=0.0)


class ModelInfo(BaseModel):
    """PPO-specific configuration parameters."""

    model_config = ConfigDict(validate_assignment=True)

    policy: str | type = _MODEL_DEFAULTS["policy"]
    policy_kwargs: dict[str, Any] = Field(default_factory=_policy_kwargs_factory)
    device: str = _MODEL_DEFAULTS["device"]
    verbose: int = Field(default=_MODEL_DEFAULTS["verbose"], ge=0)
    n_threads: int = Field(default=_MODEL_DEFAULTS["n_threads"], ge=1)
    n_steps: int = Field(default=_MODEL_DEFAULTS["n_steps"], ge=1)
    n_epochs: int = Field(default=_MODEL_DEFAULTS["n_epochs"], ge=1)
    batch_size: int = Field(default=_MODEL_DEFAULTS["batch_size"], ge=1)
    learning_rate: float = Field(default=float(_MODEL_DEFAULTS["learning_rate"]), gt=0)
    repeat_steps: int = Field(default=_MODEL_DEFAULTS["repeat_steps"])
    use_sde: bool = Field(default=_MODEL_DEFAULTS["use_sde"])
    ent_coef: float = Field(default=_MODEL_DEFAULTS["ent_coef"])
    clip_range: float = Field(default=_MODEL_DEFAULTS["clip_range"], gt=0)
    gae_lambda: float = Field(default=_MODEL_DEFAULTS["gae_lambda"], ge=0, le=1)
    gamma: float = Field(default=_MODEL_DEFAULTS["gamma"], gt=0)
    vf_coef: float = Field(default=_MODEL_DEFAULTS["vf_coef"], ge=0)
    max_grad_norm: float = Field(default=_MODEL_DEFAULTS["max_grad_norm"], gt=0)
    normalize_advantage: bool = Field(default=_MODEL_DEFAULTS["normalize_advantage"])

    @model_validator(mode="after")
    def _nullify_ent_coef_for_sde(self) -> ModelInfo:
        if self.use_sde:
            object.__setattr__(self, "ent_coef", 0.0)
        return self

    @model_validator(mode="after")
    def _n_steps_updater(self) -> ModelInfo:
        adjusted_steps = max(256, self.n_steps // self.n_threads)
        object.__setattr__(self, "n_steps", adjusted_steps)
        return self

    @model_validator(mode="after")
    def _resolve_policy_kwargs(self) -> ModelInfo:
        policy_kwargs = dict(self.policy_kwargs)
        activation = policy_kwargs.get("activation_fn")
        if isinstance(activation, str):
            policy_kwargs["activation_fn"] = _resolve_attr(activation)
            object.__setattr__(self, "policy_kwargs", policy_kwargs)
        return self


class TrainingInfo(BaseModel):
    """Top-level training configuration."""

    model_config = ConfigDict(validate_assignment=True)

    mt1_name: str = _TRAINING_DEFAULTS["mt1_name"]
    run_name: Optional[str] = _TRAINING_DEFAULTS["run_name"]
    run_folder: Optional[str] = None
    model_folder: str = _TRAINING_DEFAULTS["model_folder"]
    timesteps: int | float | str = Field(default=_TRAINING_DEFAULTS["timesteps"])
    run_id: Optional[str] = Field(default=_TRAINING_DEFAULTS["run_id"])
    callback: CallbackInfo = Field(default_factory=CallbackInfo)
    model: ModelInfo = Field(default_factory=ModelInfo)
    lora: Optional[LoraInfo] = Field(default_factory=LoraInfo)
    use_lora: bool = Field(default=_TRAINING_DEFAULTS["use_lora"])
    seed: int = Field(default=_TRAINING_DEFAULTS["seed"])
    vec_normalize: bool = Field(default=_TRAINING_DEFAULTS["vec_normalize"])
    render: bool = Field(default=_TRAINING_DEFAULTS["render"])
    use_best: bool = Field(default=_TRAINING_DEFAULTS["use_best"])
    end_render_runs: int = Field(default=int(_TRAINING_DEFAULTS.get("end_render_runs", 1)), ge=1)

    @model_validator(mode="after")
    def _set_run_name(self) -> TrainingInfo:
        # If user did not provide a run_name, fall back to the mt1 task name.
        # (Timestamp-based auto-naming removed to ensure MLflow run_name fallback matches requirement.)
        if not self.run_name:
            object.__setattr__(self, "run_name", self.mt1_name)
        return self

    @model_validator(mode="after")
    def _set_timesteps(self) -> TrainingInfo:
        value = self.timesteps
        if isinstance(value, str):
            sanitized = value.strip().replace("_", "")
            try:
                value = float(sanitized)
            except ValueError as exc:
                msg = f"Invalid timesteps value: '{self.timesteps}'"
                raise ValueError(msg) from exc
        if isinstance(value, float):
            value = int(value)
        if value <= 0:
            msg = f"Timesteps must be positive; got {value}"
            raise ValueError(msg)
        object.__setattr__(self, "timesteps", value)
        return self

    @model_validator(mode="after")
    def _disable_lora(self) -> TrainingInfo:
        if not self.use_lora:
            object.__setattr__(self, "lora", None)
        return self

    @model_validator(mode="after")
    def _assign_random_seed(self) -> TrainingInfo:
        if self.seed == -1:
            object.__setattr__(self, "seed", secrets.randbits(32))
        return self

    @model_validator(mode="after")
    def _set_run_folder(self) -> TrainingInfo:
        object.__setattr__(
            self,
            "run_folder",
            os.path.join(self.model_folder, self.run_name),  # type: ignore
        )
        return self
