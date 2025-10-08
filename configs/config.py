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
    optimizer_class = policy_kwargs.get("optimizer_class")
    if isinstance(optimizer_class, str):
        policy_kwargs["optimizer_class"] = _resolve_attr(optimizer_class)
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
    def _merge_and_resolve_policy_kwargs(self) -> ModelInfo:
        """Merge default policy kwargs with user overrides and resolve dotted paths.

        Without this, providing a partial override for ``policy_kwargs`` in a YAML
        (e.g. only ``optimizer_class``) replaces the entire mapping, dropping other
        defaults like ``activation_fn``. Additionally, string values such as
        ``"torch.optim.AdamW"`` are not converted to the underlying attribute and
        later cause a ``'str' object is not callable`` error when SB3 tries to
        instantiate the optimizer.
        """
        try:
            default_kwargs = deepcopy(_DEFAULTS["model"]["policy_kwargs"])  # type: ignore[index]
        except Exception:
            # Fallback: keep what we have if defaults structure changes unexpectedly.
            return self

        provided = self.policy_kwargs or {}

        # Shallow merge with special handling for known nested dicts.
        merged: dict[str, Any] = {}
        for key, value in default_kwargs.items():
            if isinstance(value, dict):
                merged[key] = deepcopy(value)
            else:
                merged[key] = value
        for key, value in provided.items():
            if (
                key in merged
                and isinstance(merged[key], dict)
                and isinstance(value, dict)
            ):
                merged[key].update(value)  # type: ignore[assignment]
            else:
                merged[key] = value

        # Resolve string references for known callable entries.
        for ref_key in ("activation_fn", "optimizer_class"):
            val = merged.get(ref_key)
            if isinstance(val, str):
                try:
                    merged[ref_key] = _resolve_attr(val)
                except Exception as exc:  # pragma: no cover - defensive
                    raise ValueError(
                        f"Failed to resolve '{ref_key}' import path '{val}': {exc}"
                    ) from exc

        object.__setattr__(self, "policy_kwargs", merged)
        return self


class TrainingInfo(BaseModel):
    """Top-level training configuration."""

    model_config = ConfigDict(validate_assignment=True)

    mt1_name: str = _TRAINING_DEFAULTS["mt1_name"]
    run_name: Optional[str] = _TRAINING_DEFAULTS["run_name"]
    model_folder: str = _TRAINING_DEFAULTS["model_folder"]
    # Keep as int internally; accept str/float via pre validator to avoid union+constraint issue.
    # Parse default which may be in scientific notation (e.g. '1e7').
    timesteps: int = Field(
        default=int(float(str(_TRAINING_DEFAULTS["timesteps"]))), gt=0
    )
    run_id: Optional[str] = Field(default=_TRAINING_DEFAULTS["run_id"])
    callback: CalbackInfo = Field(default_factory=CalbackInfo)
    model: ModelInfo = Field(default_factory=ModelInfo)

    lora: Optional[LoraInfo] = Field(default=_TRAINING_DEFAULTS.get("lora"))
    use_lora: bool = Field(default=_TRAINING_DEFAULTS.get("use_lora"))
    seed: Optional[int] = Field(default=_TRAINING_DEFAULTS.get("seed"))

    @model_validator(mode="after")
    def _set_run_name(self) -> TrainingInfo:
        if not self.run_name:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            object.__setattr__(self, "run_name", f"{self.mt1_name}-{timestamp}")
        return self

    @field_validator("timesteps", mode="before")
    @classmethod
    def _parse_timesteps(cls, v: object) -> int:
        """Parse timesteps allowing int, float, or numeric string (supports 1e6)."""
        if isinstance(v, (int,)):
            value = v
        else:
            if isinstance(v, str):
                sanitized = v.strip().replace("_", "")
            else:
                sanitized = str(v)
            try:
                num = float(sanitized)
            except ValueError as exc:  # pragma: no cover - defensive
                raise ValueError(f"Invalid timesteps value: '{v}'") from exc
            value = int(num)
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

    @field_validator("seed", mode="before")
    @classmethod
    def _parse_seed(cls, v: object) -> Optional[int]:
        if v in (None, "", "null"):
            return None
        if isinstance(v, int):
            return v
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return None
            if s.lower() in {"none", "null"}:
                return None
            try:
                return int(s)
            except ValueError as exc:  # pragma: no cover - defensive
                raise ValueError(f"Invalid seed value '{v}'") from exc
        raise ValueError(f"Seed must be an int or null; got {type(v)}")
