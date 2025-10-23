from git import Repo
import hashlib
import json
from typing import Any, Iterable, Mapping, Tuple
import numpy as np
import mlflow
from pathlib import Path
from mlflow.tracking import MlflowClient
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym
import yaml
import torch.nn as nn

from render_gif import render_gif

from flop_calculations import get_flop_estimate


def _stringify(value: Any) -> Any:
    if isinstance(value, type):
        module = value.__module__
        if module.startswith("torch.nn.modules."):
            module = "torch.nn"
        return f"{module}.{value.__qualname__}"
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


def dump_info(info: Any, run_folder: str) -> dict[str, Any]:
    if hasattr(info, "model_dump"):
        info_dict = info.model_dump(mode="python")
    elif isinstance(info, dict):
        info_dict = dict(info)
    else:
        raise TypeError("dump_info expects a model with model_dump() or a mapping.")
    yaml_path = Path(run_folder) / "training_info.yaml"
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
    yaml_path.write_text(
        yaml.safe_dump(_stringify_nested(yaml_data), sort_keys=False),
        encoding="utf-8",
    )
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
        """
        super().__init__()
        self.log_every = log_every
        self.run_path = run_path
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes

    def _on_training_start(self) -> None:

        mlflow.log_param("trainable_parameters", get_trainable_parameters(self.model))
        try:
            action_space = getattr(self.model, "action_space", None)
            if action_space is not None and hasattr(action_space, "shape"):
                action_dim = int(np.prod(action_space.shape))
            else:
                action_dim = None


            f_fwd, f_bwd, f_tot, meta = get_flop_estimate(self.model, action_dim=action_dim)

            n_steps  = getattr(self.model, "n_steps")
            n_epochs = getattr(self.model, "n_epochs")
            env = self.model.get_env()
            n_envs = getattr(env, "num_envs", 1)
            
            ##print everything in one line
            print(f"[FLOP logging] n_steps: {n_steps}, n_epochs: {n_epochs}, n_envs: {n_envs}, action_dim: {action_dim}")



            # Rollout: forward per sample (policy + value + distribusjon)
            flop_per_update_rollout = int(f_fwd * n_steps * n_envs)

            # Trening: (forward + backward) per sample, ganger n_epochs
            flop_per_update_train = int(f_tot * n_steps * n_envs * n_epochs)

            flop_per_update_total = flop_per_update_rollout + flop_per_update_train
            mlflow.log_param("forward_flop", int(f_fwd))
            mlflow.log_param("backward_flop", int(f_bwd))
            mlflow.log_param("total_flop_per_sample", int(f_tot))
            mlflow.log_param("flop_per_update_rollout", int(flop_per_update_rollout))
            mlflow.log_param("flop_per_update_train", int(flop_per_update_train))
            mlflow.log_param("flop_per_update_total", int(flop_per_update_total))

        except Exception as e:
            print(f"[FLOP logging] Skipping due to error: {e}")


    def _on_step(self) -> bool:
        """
        Log success rate (if present) and evaluation rewards to MLflow at the
        configured frequency, and upload artifacts from `run_path`.

        Returns
        -------
        bool
            True to continue training.
        """
        if self.n_calls % self.log_every == 0:

            if self.eval_env is not None:
                rewards, lengths = evaluate_policy(
                    self.model,
                    self.eval_env,
                    n_eval_episodes=self.n_eval_episodes,
                    deterministic=True,
                    render=False,
                    return_episode_rewards=True,
                    warn=False,
                )
                mlflow.log_metric(
                    "reward", float(np.mean(rewards)), step=self.num_timesteps
                )

            if self.run_path:
                log_model(self.run_path)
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
    render_best: bool = False,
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
    if render_best and mt1_name:
        best_model_path = Path(run_folder) / "best_model.zip"
        if best_model_path.exists():
            best_model = PPO.load(str(best_model_path))
            render_gif(mt1_name, best_model, str(best_model_path.with_suffix(".gif")))
    if model and path and mt1_name:
        model.save(path)
        render_gif(mt1_name, model, path + ".gif")
    mlflow.log_artifacts(run_folder)
    if model:
        mlflow.log_metric("timesteps", model.num_timesteps)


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

    print(f"using {artifact_path + artifact}")
    if env:
        model = PPO.load(artifact_path + artifact, env=env)
    else:
        model = PPO.load(artifact_path + artifact)
    return model, mt1_name
