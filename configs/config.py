from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator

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
    opt_cls = policy_kwargs.get("optimizer_class")
    if isinstance(opt_cls, str):
        path = opt_cls.strip()
        try:
            if "." in path:
                resolved = _resolve_attr(path)
            else:  # short name from torch.optim
                import torch  # local import
                resolved = getattr(torch.optim, path)
        except Exception as exc:  # pragma: no cover
            msg = f"Invalid optimizer_class '{opt_cls}': {exc}"
            raise ValueError(msg) from exc
        policy_kwargs["optimizer_class"] = resolved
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
    use_rollout_success: bool = Field(default=_CALLBACK_DEFAULTS.get("use_rollout_success", False))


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
    learning_rate: float | int | str = Field(default=_MODEL_DEFAULTS.get("learning_rate", 3e-4))
    clip_range: float | int | str = Field(default=_MODEL_DEFAULTS.get("clip_range", 0.2))
    @field_validator("clip_range", mode="before")
    @classmethod
    def _coerce_clip_range(cls, v: Any) -> Any:
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            s = v.strip().replace("_", "")
            try:
                return float(s)
            except Exception:
                return v
        return v

    @model_validator(mode="after")
    def _validate_clip_range(self) -> ModelInfo:
        cr = self.clip_range
        if isinstance(cr, str):
            try:
                cr = float(cr)
            except Exception as exc:
                raise ValueError(f"Invalid clip_range '{self.clip_range}'") from exc
        if not isinstance(cr, (int, float)):
            raise ValueError(f"clip_range must be numeric; got {type(cr)}")
        if float(cr) <= 0:
            raise ValueError(f"clip_range must be > 0; got {cr}")
        object.__setattr__(self, "clip_range", float(cr))
        return self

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
    def _resolve_activation_fn(self) -> ModelInfo:
        # Ensure activation_fn is a callable even when provided via overrides as a string
        pk = self.policy_kwargs or {}
        act = pk.get("activation_fn")
        if isinstance(act, str):
            path = act.strip()
            try:
                if "." in path:
                    resolved = _resolve_attr(path)
                else:
                    # Try torch.nn short name, e.g., "ReLU", "Tanh", etc.
                    import torch  # local import to avoid hard dependency at import time
                    resolved = getattr(torch.nn, path)
            except Exception as exc:  # pragma: no cover - defensive
                msg = f"Invalid activation_fn '{act}': {exc}"
                raise ValueError(msg) from exc
            pk["activation_fn"] = resolved
            object.__setattr__(self, "policy_kwargs", pk)
        return self

    @model_validator(mode="after")
    def _resolve_policy(self) -> ModelInfo:
        # Allow dotted import path for policy in overrides
        if isinstance(self.policy, str) and "." in self.policy:
            try:
                resolved = _resolve_attr(self.policy)
                object.__setattr__(self, "policy", resolved)
            except Exception as exc:  # pragma: no cover - defensive
                msg = f"Invalid policy '{self.policy}': {exc}"
                raise ValueError(msg) from exc
        return self

    @model_validator(mode="after")
    def _resolve_optimizer(self) -> ModelInfo:
        # Resolve optimizer_class in policy_kwargs when provided as a string in overrides
        pk = self.policy_kwargs or {}
        opt = pk.get("optimizer_class")
        if isinstance(opt, str):
            path = opt.strip()
            try:
                if "." in path:
                    resolved = _resolve_attr(path)
                else:
                    import torch  # local import
                    resolved = getattr(torch.optim, path)
            except Exception as exc:  # pragma: no cover
                msg = f"Invalid optimizer_class '{opt}': {exc}"
                raise ValueError(msg) from exc
            pk["optimizer_class"] = resolved
            object.__setattr__(self, "policy_kwargs", pk)
        return self

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _coerce_lr(cls, v: Any) -> Any:
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            s = v.strip().replace("_", "")
            try:
                return float(s)
            except Exception:
                return v
        return v

    @model_validator(mode="after")
    def _validate_lr(self) -> ModelInfo:
        lr = self.learning_rate
        if isinstance(lr, str):
            # last-ditch attempt
            try:
                lr = float(lr)
            except Exception as exc:
                raise ValueError(f"Invalid learning_rate '{self.learning_rate}'") from exc
        if not isinstance(lr, (int, float)):
            raise ValueError(f"learning_rate must be numeric; got {type(lr)}")
        if float(lr) <= 0:
            raise ValueError(f"learning_rate must be > 0; got {lr}")
        object.__setattr__(self, "learning_rate", float(lr))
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
    seed: Optional[int] = Field(default=_TRAINING_DEFAULTS["seed"])

    @model_validator(mode="after")
    def _set_run_name(self) -> TrainingInfo:
        # If user did not provide a run_name, fall back to the mt1 task name.
        # (Timestamp-based auto-naming removed to ensure MLflow run_name fallback matches requirement.)
        if not self.run_name:
            object.__setattr__(self, "run_name", self.mt1_name)
        return self

    @field_validator("timesteps", mode="before")
    @classmethod
    def _coerce_timesteps(cls, v: Any) -> Any:
        # Accept numeric, or strings like "2e6" or "2_000_000" and coerce to float first
        if isinstance(v, (int, float)):
            return v
        if isinstance(v, str):
            sanitized = v.strip().replace("_", "")
            try:
                return float(sanitized)
            except Exception:
                return v  # Let later validators raise a clearer error
        return v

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
