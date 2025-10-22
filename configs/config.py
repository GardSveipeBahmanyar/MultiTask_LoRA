from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Optional, Callable
import ast
import re
import math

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
    # Accept either numeric value or SB3 LinearSchedule reference (string)
    learning_rate: Any = Field(default=_MODEL_DEFAULTS.get("learning_rate", 3e-4))
    repeat_steps: int = Field(default=_MODEL_DEFAULTS["repeat_steps"])
    use_sde: bool = Field(default=_MODEL_DEFAULTS["use_sde"])
    ent_coef: float = Field(default=_MODEL_DEFAULTS["ent_coef"])
    clip_range: Any = Field(default=_MODEL_DEFAULTS.get("clip_range", 0.2))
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
    def _resolve_lr_clip(self) -> "ModelInfo":
        """Resolve learning_rate and clip_range from numeric or LinearSchedule spec.

        Supported forms:
        - numeric types (int/float)
        - numeric-like strings, e.g., "3e-4" -> 0.0003
        - "LinearSchedule(x[, end[, end_fraction]])" (short name)
        - "stable_baselines3.common.utils.LinearSchedule(x[, end[, end_fraction]])" (dotted)
        Values resolve to float or an instance of LinearSchedule.
        """

        def _maybe_linear_schedule(text: str) -> Any:
            s = text.strip()
            # numeric-like string
            try:
                return float(s)
            except ValueError:
                pass
            # match ...LinearSchedule( args ) optionally dotted
            m = re.match(r"^(?:[\w\.]+\.)?LinearSchedule\((.*)\)$", s)
            if not m:
                # Leave as-is; PPO may still accept callables or will raise
                return s
            arg_str = m.group(1).strip()
            args: list[float] = []
            if arg_str:
                for part in arg_str.split(","):
                    val = float(part.strip())
                    args.append(val)
            import stable_baselines3.common.utils as sb3_utils

            LS = getattr(sb3_utils, "LinearSchedule", None)
            if LS is None:
                raise ValueError("Stable-Baselines3 does not expose LinearSchedule in this version")
            if len(args) == 1:
                # Some versions expose LinearSchedule(initial_value) and compute end=0 by default
                try:
                    return LS(args[0])
                except TypeError:
                    # Fallback to emulate linear schedule with end=0 at end_fraction=1.0
                    start = args[0]
                    end = 0.0
                    end_fraction = 1.0
                    return LS(start, end, end_fraction)
            elif len(args) == 3:
                return LS(*args)
            else:
                raise ValueError("LinearSchedule expects 1 or 3 float arguments")

        # learning_rate
        lr_val = self.learning_rate
        if isinstance(lr_val, str):
            lr_val = _maybe_linear_schedule(lr_val)
        elif isinstance(lr_val, (int, float)):
            lr_val = float(lr_val)
        # clip_range
        cr_val = self.clip_range
        if isinstance(cr_val, str):
            cr_val = _maybe_linear_schedule(cr_val)
        elif isinstance(cr_val, (int, float)):
            cr_val = float(cr_val)
        object.__setattr__(self, "learning_rate", lr_val)
        object.__setattr__(self, "clip_range", cr_val)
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

    @model_validator(mode="after")
    def _resolve_piecewise_schedules(self) -> "TrainingInfo":
        """Parse PiecewiseSchedule(...) strings for learning_rate and clip_range.

        Supports forms like:
        - "PiecewiseSchedule([(0, 3e-4), (1_000_000, 1e-4), (2_000_000, 1e-5)])"
        - "stable_baselines3.common.utils.PiecewiseSchedule([...])" (treated the same)

    The schedule is exponentially interpolated over absolute timesteps, using
        this TrainingInfo.timesteps to map SB3 progress_remaining to steps.
        """

        def _maybe_piecewise(text: Any) -> Any:
            if not isinstance(text, str):
                return text
            s = text.strip()
            m = re.match(r"^(?:[\w\.]+\.)?PiecewiseSchedule\((.*)\)$", s)
            if not m:
                return text
            inner = m.group(1).strip()
            try:
                # Parse Python-literal-like list of tuples safely
                pieces = ast.literal_eval(inner)
            except Exception as exc:
                raise ValueError(f"Invalid PiecewiseSchedule spec: {text}: {exc}") from exc
            if not isinstance(pieces, (list, tuple)):
                raise ValueError(f"PiecewiseSchedule expects a list of (step, value) pairs, got: {pieces!r}")
            norm_pieces: list[tuple[int, float]] = []
            for idx, item in enumerate(pieces):
                if not (isinstance(item, (list, tuple)) and len(item) == 2):
                    raise ValueError(
                        f"PiecewiseSchedule item at index {idx} must be a pair (step, value), got: {item!r}"
                    )
                step_raw, val_raw = item
                try:
                    step = int(float(step_raw))
                except Exception as exc:
                    raise ValueError(f"PiecewiseSchedule step at index {idx} is not a number: {step_raw!r}") from exc
                try:
                    val = float(val_raw)
                except Exception as exc:
                    raise ValueError(f"PiecewiseSchedule value at index {idx} is not a float: {val_raw!r}") from exc
                norm_pieces.append((step, val))
            # Sort by step to be safe
            norm_pieces.sort(key=lambda x: x[0])
            return PiecewiseSchedule(norm_pieces, total_timesteps=int(self.timesteps))

        lr = _maybe_piecewise(self.model.learning_rate)
        cr = _maybe_piecewise(self.model.clip_range)
        # Assign back if changed
        object.__setattr__(self.model, "learning_rate", lr)
        object.__setattr__(self.model, "clip_range", cr)
        return self


class PiecewiseSchedule:
    """Exponentially interpolated schedule over absolute timesteps.

        The schedule takes a list of (step, value) pairs and a total number of
        timesteps. When called with SB3's progress_remaining in [0, 1], it maps to
        the current absolute step and interpolates between adjacent points in
        log-space (i.e., linear in log(value)).

        - For steps before the first knot, returns the first value.
        - For steps after the last knot, returns the last value.
        - Between knots (s0, v0) and (s1, v1), returns exp((1-t)*log(v0) + t*log(v1))
            where t = (step - s0) / (s1 - s0).

        If any of the values to interpolate are non-positive, falls back to linear
        interpolation in value space for that segment to avoid log-domain errors.
        """

    def __init__(self, pieces: list[tuple[int, float]], total_timesteps: int) -> None:
        if not pieces:
            raise ValueError("PiecewiseSchedule requires at least one (step, value) pair")
        self.pieces = sorted([(int(s), float(v)) for s, v in pieces], key=lambda x: x[0])
        self.total_timesteps = int(total_timesteps)

    def __call__(self, progress_remaining: float) -> float:
        # Map progress in [1->0] to absolute step in [0->total_timesteps]
        step_now = (1.0 - float(progress_remaining)) * float(self.total_timesteps)

        # Before first step
        first_step, first_val = self.pieces[0]
        if step_now <= first_step:
            return float(first_val)

        # Walk segments to find bracket [s0, s1]
        for (s0, v0), (s1, v1) in zip(self.pieces[:-1], self.pieces[1:]):
            if step_now <= s1:
                # Handle degenerate segment
                if s1 <= s0:
                    return float(v1)
                t = (step_now - s0) / float(s1 - s0)
                # Exponential interpolation (linear in log-space) when values are positive
                if v0 > 0.0 and v1 > 0.0:
                    log_v0 = math.log(v0)
                    log_v1 = math.log(v1)
                    return float(math.exp((1.0 - t) * log_v0 + t * log_v1))
                # Fallback to linear interpolation in value space
                return float((1.0 - t) * v0 + t * v1)

        # After last step
        return float(self.pieces[-1][1])

    def __repr__(self) -> str:
        return f"PiecewiseSchedule({self.pieces})"
