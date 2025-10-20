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
        path = activation.strip()
        try:
            if "." in path:
                resolved_act = _resolve_attr(path)
            else:
                import torch  # type: ignore
                resolved_act = getattr(torch.nn, path)
        except Exception as exc:
            raise ValueError(f"Invalid activation_fn '{activation}': {exc}") from exc
        policy_kwargs["activation_fn"] = resolved_act
    # Resolve optimizer_class from string to actual class
    opt_cls = policy_kwargs.get("optimizer_class")
    if isinstance(opt_cls, str):
        path = opt_cls.strip()
        try:
            if "." in path:
                resolved = _resolve_attr(path)
            else:
                import torch  # type: ignore
                resolved = getattr(torch.optim, path)
        except Exception as exc:
            raise ValueError(f"Invalid optimizer_class '{opt_cls}': {exc}") from exc
        policy_kwargs["optimizer_class"] = resolved
    return policy_kwargs


_CALLBACK_DEFAULTS = _DEFAULTS["callback"]
_LORA_DEFAULTS = _DEFAULTS["lora"]
_MODEL_DEFAULTS = _DEFAULTS["model"]
_TRAINING_DEFAULTS = _DEFAULTS["training"]


class CalbackInfo(BaseModel):
    """Callback-related configuration."""

    model_config = ConfigDict(validate_assignment=True)

    # Accept both the misspelled key in defaults (calback_freq) and the proper name (callback_freq)
    calback_freq: int = Field(default=_CALLBACK_DEFAULTS.get("calback_freq", 1000), ge=1)
    callback_freq: int = Field(default=_CALLBACK_DEFAULTS.get("calback_freq", 1000), ge=1)
    mlflow_multiplier: int = Field(default=_CALLBACK_DEFAULTS["mlflow_multiplier"])
    success_multiplier: int = Field(default=_CALLBACK_DEFAULTS["success_multiplier"])
    success_threshold: float = Field(default=_CALLBACK_DEFAULTS["success_threshold"])
    success_eval_episodes: int = Field(
        default=_CALLBACK_DEFAULTS["success_eval_episodes"]
    )
    render_end_only: bool = Field(default=_CALLBACK_DEFAULTS["render_end_only"])
    n_eval_episodes: int = Field(default=_CALLBACK_DEFAULTS["n_eval_episodes"], ge=1)
    stop_on_success: bool = Field(default=_CALLBACK_DEFAULTS.get("stop_on_success", False))
    live_reward_plot: bool = Field(default=_CALLBACK_DEFAULTS.get("live_reward_plot", False))
    reward_from_rollout: bool = Field(default=_CALLBACK_DEFAULTS.get("reward_from_rollout", True))

    @model_validator(mode="after")
    def _sync_callback_freq(self) -> "CalbackInfo":
        # Unify the two names; prefer explicitly set callback_freq, else calback_freq
        cf = getattr(self, "callback_freq", None)
        cfb = getattr(self, "calback_freq", None)
        value = cf or cfb
        object.__setattr__(self, "callback_freq", value)
        object.__setattr__(self, "calback_freq", value)
        return self
    reward_from_rollout: bool = Field(default=_CALLBACK_DEFAULTS.get("reward_from_rollout", True))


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
    n_epochs: int = Field(default=_MODEL_DEFAULTS.get("n_epochs", 10), ge=1)
    batch_size: int = Field(default=_MODEL_DEFAULTS["batch_size"], ge=1)
    learning_rate: float = Field(default=float(_MODEL_DEFAULTS.get("learning_rate", 3e-4)), gt=0)
    repeat_steps: int = Field(default=_MODEL_DEFAULTS["repeat_steps"])
    use_sde: bool = Field(default=_MODEL_DEFAULTS["use_sde"])
    ent_coef: float = Field(default=_MODEL_DEFAULTS["ent_coef"])
    clip_range: float = Field(default=float(_MODEL_DEFAULTS.get("clip_range", 0.2)))
    gae_lambda: float = Field(default=float(_MODEL_DEFAULTS.get("gae_lambda", 0.95)))
    gamma: float = Field(default=float(_MODEL_DEFAULTS.get("gamma", 0.99)))
    vf_coef: float = Field(default=float(_MODEL_DEFAULTS.get("vf_coef", 0.5)))
    max_grad_norm: float = Field(default=float(_MODEL_DEFAULTS.get("max_grad_norm", 0.5)))
    normalize_advantage: bool = Field(default=bool(_MODEL_DEFAULTS.get("normalize_advantage", True)))

    @model_validator(mode="after")
    def _resolve_policy_kwargs(self) -> "ModelInfo":
        # Ensure any user-provided policy_kwargs strings are resolved to callables/classes
        pk = dict(self.policy_kwargs)
        act = pk.get("activation_fn")
        if isinstance(act, str):
            path = act.strip()
            try:
                if "." in path:
                    resolved_act = _resolve_attr(path)
                else:
                    import torch  # type: ignore
                    resolved_act = getattr(torch.nn, path)
            except Exception as exc:
                raise ValueError(f"Invalid activation_fn '{act}': {exc}") from exc
            pk["activation_fn"] = resolved_act
        opt = pk.get("optimizer_class")
        if isinstance(opt, str):
            path = opt.strip()
            try:
                if "." in path:
                    resolved = _resolve_attr(path)
                else:
                    import torch  # type: ignore
                    resolved = getattr(torch.optim, path)
            except Exception as exc:
                raise ValueError(f"Invalid optimizer_class '{opt}': {exc}") from exc
            pk["optimizer_class"] = resolved
        object.__setattr__(self, "policy_kwargs", pk)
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
    # Fields used elsewhere with sensible defaults if not present in defaults
    vec_normalize: bool = Field(default=bool(_TRAINING_DEFAULTS.get("vec_normalize", False)))
    render: bool = Field(default=bool(_TRAINING_DEFAULTS.get("render", False)))
    use_best: bool = Field(default=bool(_TRAINING_DEFAULTS.get("use_best", False)))
    run_folder: Optional[str] = None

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
    def _set_run_folder(self) -> "TrainingInfo":
        # Derive a run_folder path combining model_folder and run_name
        object.__setattr__(
            self,
            "run_folder",
            str(Path(self.model_folder) / str(self.run_name)),
        )
        return self
