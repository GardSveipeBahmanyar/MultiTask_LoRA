from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Optional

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


class CalbackInfo(BaseModel):
    """Callback-related configuration."""

    model_config = ConfigDict(validate_assignment=True)

    calback_freq: int = Field(default=_CALLBACK_DEFAULTS["calback_freq"], ge=1)
    mlflow_multiplier: int = Field(default=_CALLBACK_DEFAULTS["mlflow_multiplier"])
    success_multiplier: int = Field(default=_CALLBACK_DEFAULTS["success_multiplier"])
    success_threshold: float = Field(default=_CALLBACK_DEFAULTS["success_threshold"])
    success_eval_episodes: int = Field(
        default=_CALLBACK_DEFAULTS["success_eval_episodes"]
    )
    render_end_only: bool = Field(default=_CALLBACK_DEFAULTS["render_end_only"])
    n_eval_episodes: int = Field(default=_CALLBACK_DEFAULTS["n_eval_episodes"], ge=1)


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
    batch_size: int = Field(default=_MODEL_DEFAULTS["batch_size"], ge=1)
    repeat_steps: int = Field(default=_MODEL_DEFAULTS["repeat_steps"])
    use_sde: bool = Field(default=_MODEL_DEFAULTS["use_sde"])
    ent_coef: float = Field(default=_MODEL_DEFAULTS["ent_coef"])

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
    def _resolve_and_merge_policy_kwargs(self) -> ModelInfo:
        """Ensure policy_kwargs is fully specified and types are resolved.

        - If activation_fn is provided as a string (e.g., "torch.nn.ReLU"),
          resolve it to the actual class.
        - Merge any missing keys from defaults (e.g., net_arch) without
          overwriting explicitly provided values.
        """
        # Start from provided dictionary (could be empty) and avoid mutating in-place
        provided: dict[str, Any] = dict(self.policy_kwargs or {})

        # Resolve activation function if provided as a string
        act = provided.get("activation_fn")
        if isinstance(act, str):
            try:
                provided["activation_fn"] = _resolve_attr(act)
            except Exception as exc:  # pragma: no cover - defensive
                raise ValueError(f"Invalid activation_fn path: {act}") from exc

        # Merge missing keys from defaults
        defaults = _policy_kwargs_factory()
        for key, value in defaults.items():
            if key not in provided:
                provided[key] = value

        object.__setattr__(self, "policy_kwargs", provided)
        return self


class TrainingInfo(BaseModel):
    """Top-level training configuration."""

    model_config = ConfigDict(validate_assignment=True)

    mt1_name: str = _TRAINING_DEFAULTS["mt1_name"]
    run_name: Optional[str] = _TRAINING_DEFAULTS["run_name"]
    model_folder: str = _TRAINING_DEFAULTS["model_folder"]
    timesteps: int | float | str = Field(default=_TRAINING_DEFAULTS["timesteps"], gt=0)
    run_id: Optional[str] = Field(default=_TRAINING_DEFAULTS["run_id"])
    callback: CalbackInfo = Field(default_factory=CalbackInfo)
    model: ModelInfo = Field(default_factory=ModelInfo)
    lora: Optional[LoraInfo] = Field(default_factory=LoraInfo)
    use_lora: bool = Field(default=_TRAINING_DEFAULTS["use_lora"])
    seed: int = Field(default=_TRAINING_DEFAULTS["seed"])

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
