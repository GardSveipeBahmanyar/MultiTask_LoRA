from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

import torch as th


def _default_policy_kwargs() -> dict[str, Any]:
    return {
        "activation_fn": th.nn.ReLU,
        "net_arch": dict(pi=[400, 400, 400], vf=[400, 400, 400]),
    }


class CalbackInfo(BaseModel):
    """Callback-related configuration."""

    model_config = ConfigDict(validate_assignment=True)

    calback_freq: int = Field(default=5000, ge=1)
    mlflow_multiplier: int = Field(default=2)
    success_multiplier: int = Field(default=20)
    success_threshold: float = Field(default=0.8)
    render_end_only: bool = False
    n_eval_episodes: int = Field(default=5, ge=1)


class LoraInfo(BaseModel):
    """LoRA-specific configuration parameters."""

    model_config = ConfigDict(validate_assignment=True)

    lora_rank: int = Field(default=4, ge=1)
    lora_alpha: Optional[float] = Field(default=None, gt=0)
    lora_dropout: float = Field(default=0.0, ge=0.0)


class ModelInfo(BaseModel):
    """PPO-specific configuration parameters."""

    model_config = ConfigDict(validate_assignment=True)

    policy: str | type = "MlpPolicy"
    policy_kwargs: dict[str, Any] = Field(default_factory=_default_policy_kwargs)
    device: str = "cpu"
    verbose: int = Field(default=1, ge=0)
    n_threads: int = Field(default=4, ge=1)
    n_steps: int = Field(default=4096, ge=1)
    batch_size: int = Field(default=128, ge=1)
    repeat_steps: int = Field(default=4)
    use_sde: bool = False
    ent_coef: float = Field(default=0.5)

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

    mt1_name: str = "drawer-open-v3"
    run_name: Optional[str] = None
    model_folder: str = "models"
    timesteps: int | float = Field(default=int(1e7), gt=0)
    run_id: Optional[str] = None
    callback: CalbackInfo = Field(default_factory=CalbackInfo)
    model: ModelInfo = Field(default_factory=ModelInfo)
    lora: Optional[LoraInfo] = None

    @model_validator(mode="after")
    def _set_run_name(self) -> TrainingInfo:
        if not self.run_name:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            object.__setattr__(self, "run_name", f"{self.mt1_name}-{timestamp}")
        return self

    @model_validator(mode="after")
    def _set_timesteps(self) -> TrainingInfo:
        if isinstance(self.timesteps, float):
            object.__setattr__(self, "timesteps", int(self.timesteps))
        return self
