import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd
import mlflow
from git import Repo
from pathlib import Path
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv
import gymnasium as gym
import yaml

from configs.config import TrainingInfo
from train.render_gif import render_gif


class ArtifactUploadError(RuntimeError):
    """Raised when MLflow artifact uploads or related logging fail."""


def _stringify(value: Any) -> Any:
    """Convert objects to MLflow/YAML-friendly representations.

    - types -> module.path
    - SB3 LinearSchedule instances -> readable string e.g., "LinearSchedule(start=..., end=..., end_fraction=...)"
    - callables -> function qualified name if possible, else repr
    - other primitives passed through
    """
    # Types: convert to module path
    if isinstance(value, type):
        module = value.__module__
        if module.startswith("torch.nn.modules."):
            module = "torch.nn"
        return f"{module}.{value.__qualname__}"

    # Stable-Baselines3 LinearSchedule instance
    try:
        from stable_baselines3.common.utils import LinearSchedule  # type: ignore

        if isinstance(value, LinearSchedule):  # type: ignore[arg-type]
            start = getattr(value, "start", None)
            end = getattr(value, "end", None)
            end_fraction = getattr(value, "end_fraction", None)
            return (
                f"LinearSchedule(start={start}, end={end}, end_fraction={end_fraction})"
            )
    except Exception:
        # If SB3 isn't available or class not importable here, skip special-case
        pass

    # Our custom PiecewiseSchedule instance
    try:
        from configs.config import PiecewiseSchedule  # type: ignore

        if isinstance(value, PiecewiseSchedule):  # type: ignore[arg-type]
            pieces = getattr(value, "pieces", None)
            return f"PiecewiseSchedule({pieces})"
    except Exception:
        # If not importable, fall back
        pass

    # Generic callables (functions, lambdas, functors)
    if callable(value):
        name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
        mod = getattr(value, "__module__", None)
        if name and mod:
            return f"{mod}.{name}"
        return repr(value)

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


def log_params(info: Mapping[str, Any]) -> None:
    """Flatten `info` and log it to MLflow as parameters."""
    params = {key: value for key, value in _flatten_for_mlflow("", info)}
    if params:
        mlflow.log_params(params)


def _stringify_nested(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _stringify_nested(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stringify_nested(item) for item in value]
    return _stringify(value)


def dump_info(info: TrainingInfo) -> dict[str, Any]:
    if hasattr(info, "model_dump"):
        info_dict = info.model_dump(mode="python")
    elif isinstance(info, dict):
        info_dict = dict(info)
    else:
        raise TypeError("dump_info expects a model with model_dump() or a mapping.")
    yaml_path = Path(info.run_folder) / "training_info.yaml"  # type: ignore
    training_section = {
        key: value
        for key, value in info_dict.items()
        if key not in {"callback", "model", "lora"}
    }
    yaml_data = {
        "callback": info_dict.get("callback"),
        "lora": info_dict.get("lora"),
        "model": info_dict.get("model"),
        "training": training_section,
    }
    yaml_text = yaml.safe_dump(_stringify_nested(yaml_data), sort_keys=False)
    yaml_path.write_text(yaml_text, encoding="utf-8")
    # Upload the config snapshot immediately so it shows up even if training fails early
    try:
        mlflow.log_artifact(str(yaml_path))
    except Exception:
        # Non-fatal: final artifact sync at end of training will try again
        pass
    return info_dict


class MLflowCallback(BaseCallback):
    """
    Callback that logs metrics and artifacts to MLflow during training.

    It optionally evaluates the policy on an evaluation environment and logs
    summary reward statistics alongside success rate if available.
    """

    def __init__(
        self,
        log_every=1000,
        run_path: str | None = None,
        eval_env=None,
        n_eval_episodes: int = 5,
        reward_hook: Callable[[int, float], None] | None = None,
    ):
        """
        Parameters
        ----------
        log_every : int, default 1000
            Frequency (in callback calls) to push metrics/artifacts to MLflow.
        run_path : str | None
            Local directory whose contents are uploaded as artifacts.
        eval_env : gym.Env | VecEnv | None
            Optional evaluation environment for periodic `evaluate_policy` calls.
        n_eval_episodes : int, default 5
            Number of evaluation episodes per logging step.
        reward_hook : Callable[[int, float], None] | None, default None
            Optional callback invoked with (timestep, reward) whenever a new
            mean reward is computed.
        """
        super().__init__()
        self.log_every = log_every
        self.run_path = run_path
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        self.reward_hook = reward_hook
        self._eval_callback = None

    def attach_eval_callback(self, eval_callback: Any) -> None:
        """Store a reference to an EvalCallback to reuse its results."""
        self._eval_callback = eval_callback

    def _fetch_eval_reward(self) -> tuple[float | None, float | None]:
        if self._eval_callback is None:
            return (None, None)
        mean_reward = getattr(self._eval_callback, "last_mean_reward", None)
        if mean_reward is None:
            return (None, None)
        std_reward = getattr(self._eval_callback, "last_std_reward", None)
        return float(mean_reward), float(std_reward) if std_reward is not None else None

    def _on_training_start(self) -> None:
        mlflow.log_param("trainable_parameters", get_trainable_parameters(self.model))

    def _on_step(self) -> bool:
        """
        Log success rate (if present) and evaluation rewards to MLflow at the
        configured frequency, and upload artifacts from `run_path`.

        Returns
        -------
        bool
            True to continue training.
        """
        if self.log_every <= 0:
            return True

        if self.n_calls % self.log_every != 0:
            return True

        mean_reward, std_reward = self._fetch_eval_reward()

        if mean_reward is not None:
            mlflow.log_metric("reward", mean_reward, step=self.num_timesteps)
            if std_reward is not None:
                mlflow.log_metric("reward_std", std_reward, step=self.num_timesteps)
            if self.reward_hook is not None:
                self.reward_hook(self.num_timesteps, mean_reward)
        return True


class SaveBestModelCallback(BaseCallback):
    def __init__(self, run_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.run_path = run_path
        self._artifact_warning_emitted = False

    def _on_step(self) -> bool:
        if self._artifact_warning_emitted:
            return True
        try:
            log_model(self.run_path)
        except ArtifactUploadError as exc:
            self._artifact_warning_emitted = True
            if self.verbose > 0:
                print(f"[MLflow] {exc}")
        return True


MLFLOW_URI = "http://158.39.200.135:8885"
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(Repo(".").active_branch.name)
client = mlflow.MlflowClient()


def get_rewards_and_timesteps_from_batch(
    batch_run_id: str,
) -> tuple[list[list[float]], list[list[int]], list[list[float]]]:
    parent_run = client.get_run(batch_run_id)
    experiment_id = parent_run.info.experiment_id
    finished_runs = client.search_runs(
        [experiment_id],
        filter_string=(f'tags.mlflow.parentRunId = "{batch_run_id}"'),
        order_by=["attributes.start_time ASC"],
        max_results=10000,
    )

    trainable_params = []
    for run in finished_runs:
        raw = run.data.params.get("trainable_params")
        if raw is None:
            raw = run.data.params.get("trainable_parameters")
        try:
            trainable_params.append(float(raw) if raw is not None else 0.0)
        except (TypeError, ValueError):
            trainable_params.append(0.0)

    metric_histories = [
        client.get_metric_history(run.info.run_id, "reward") for run in finished_runs
    ]

    rewards = [[entry.value for entry in history] for history in metric_histories]
    timesteps = [[entry.step for entry in history] for history in metric_histories]
    timesteps_times_trainable = [
        [step * trainable_params[idx] for step in history_steps]
        for idx, history_steps in enumerate(timesteps)
    ]

    return rewards, timesteps, timesteps_times_trainable


def get_rewards_and_timesteps(
    run_name: str, use_lora: bool, lora_rank: str | None = None
) -> tuple[list[list[float]], list[list[int]]]:
    filter_parts = [
        f'attributes.run_name = "{run_name}"',
        f'params.use_lora = "{str(use_lora)}"',
    ]
    if use_lora and lora_rank is not None:
        filter_parts.append(f'params.lora.lora_rank = "{lora_rank}"')
    filter_string = " AND ".join(filter_parts)
    runs: pd.DataFrame = mlflow.search_runs(
        experiment_names=["batch_run"],
        filter_string=filter_string,
    )  # type: ignore

    run_ids = runs["run_id"].tolist()
    metric_histories = [
        client.get_metric_history(run_id, "reward") for run_id in run_ids
    ]

    rewards = [[entry.value for entry in history] for history in metric_histories]
    timesteps = [[entry.step for entry in history] for history in metric_histories]

    return rewards, timesteps


def get_trainable_parameters(model: BaseAlgorithm | None = None) -> int:
    """Get the number of trainable parameters in a model.

    Parameters
    ----------
    model : BaseAlgorithm | None
        The model to count trainable parameters for.

    Returns
    -------
    int
        Number of trainable parameters, or 0 if no model provided.
    """
    if model is None:
        return 0
    return sum(p.numel() for p in model.policy.parameters() if p.requires_grad)


def log_model(
    run_folder: str,
    path: str | None = None,
    model: PPO | None = None,
    mt1_name: str | None = None,
    render: bool = False,
):
    """
    Save and log the current model and run artifacts to MLflow.

    If `model`, `path`, and `mt1_name` are provided, the model is saved to `path`
    and a demonstration GIF is rendered next to it. The `run_folder` directory is
    then logged as artifacts, and the current number of timesteps is recorded.

    Parameters
    ----------
    run_folder : str
        Folder containing run outputs to be logged as artifacts.
    path : str | None
        Optional path to save the model under `run_folder`.
    model : PPO | None
        Optional PPO model to save and use for GIF rendering.
    mt1_name : str | None
        Optional MT1 task name required for GIF rendering.
    """
    if render and mt1_name:
        best_model_path = Path(run_folder) / "best_model.zip"
        if best_model_path.exists():
            best_model = PPO.load(str(best_model_path))
            render_gif(mt1_name, best_model, str(best_model_path.with_suffix(".gif")))
    if model and path and mt1_name:
        model.save(path)
        if render:
            render_gif(mt1_name, model, path + ".gif")
    try:
        mlflow.log_artifacts(run_folder)
    except (MlflowException, OSError) as exc:
        raise ArtifactUploadError(
            f"Failed to upload artifacts from '{run_folder}': {exc}"
        ) from exc
    if model:
        try:
            mlflow.log_metric("timesteps", model.num_timesteps)
        except (MlflowException, OSError) as exc:
            raise ArtifactUploadError(
                f"Failed to log 'timesteps' metric for run '{mt1_name or run_folder}': {exc}"
            ) from exc


def first_match(strings: list[str], substring: str) -> str | None:
    """
    Return the first element in `strings` that contains `substring`, if any.

    Parameters
    ----------
    strings : list[str]
        List of strings to scan.
    substring : str
        Substring to search for.

    Returns
    -------
    str | None
        The first matching string, or None if no element contains the substring.
    """
    for s in strings:
        if substring in s and "zip" in s:
            return s
    return None


def load_model(
    run_id: str, use_best: bool, env: gym.Env | VecEnv | None = None
) -> tuple[PPO, str]:
    """
    Download artifacts for an MLflow run and load a PPO checkpoint.

    Parameters
    ----------
    run_id : str
        MLflow run identifier whose artifacts should be fetched.
    use_best : bool
        If True, try to load the checkpoint matching "best"; otherwise load the
        checkpoint matching the run name (task name).
    env : gym.Env | VecEnv | None
        Optional environment to bind to the loaded model.

    Returns
    -------
    tuple[PPO, str]
        The loaded PPO model and the MT1 task name (run name).
    """
    mt1_name = str(mlflow.get_run(run_id).info.run_name)
    client = MlflowClient()
    artifact_dir = Path("models") / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = artifact_dir / ".artifact_manifest.json"
    try:
        manifest: dict[str, dict[str, int | str]] = json.loads(
            manifest_path.read_text()
        )
    except FileNotFoundError:
        manifest = {}
    except json.JSONDecodeError:
        manifest = {}

    def iter_artifacts(path: str = ""):
        for info in client.list_artifacts(run_id, path):
            if info.is_dir:
                yield from iter_artifacts(info.path)
            else:
                yield info

    def hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    updated_manifest: dict[str, dict[str, int | str]] = {}
    for info in iter_artifacts():
        relative_path = info.path
        local_file = artifact_dir / relative_path
        recorded = manifest.get(relative_path)
        unchanged = (
            recorded is not None
            and local_file.exists()
            and recorded.get("size") == info.file_size
        )
        if not unchanged:
            mlflow.artifacts.download_artifacts(  # type: ignore
                run_id=run_id,
                artifact_path=relative_path,
                dst_path=str(artifact_dir),
            )
        if local_file.exists():
            if unchanged and recorded and isinstance(recorded.get("hash"), str):
                file_hash = str(recorded["hash"])
            else:
                file_hash = hash_file(local_file)
        else:
            file_hash = ""
        updated_manifest[relative_path] = {"size": info.file_size, "hash": file_hash}

    manifest_path.write_text(json.dumps(updated_manifest))
    artifact_path = artifact_dir.as_posix() + "/"
    artifacts = [x.path for x in client.list_artifacts(run_id)]
    assert isinstance(artifacts, list)
    assert len(artifacts) and isinstance(artifacts[0], str)
    if use_best:
        artifact = first_match(artifacts, "best")  # type: ignore
    else:
        artifact = first_match(artifacts, mt1_name)  # type: ignore
    assert artifact, f"{artifact}, {artifacts}, use_best: {use_best}"

    if env:
        model = PPO.load(artifact_path + artifact, env=env)
    else:
        model = PPO.load(artifact_path + artifact)
    return model, mt1_name
