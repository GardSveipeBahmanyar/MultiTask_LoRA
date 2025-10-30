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
from flop_calculations import get_flop_estimate
from configs.config import TrainingInfo
from train.render_gif import render_gif


class ArtifactUploadError(RuntimeError):
    """Raised when MLflow artifact uploads or related logging fail."""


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

            # Rollout: forward per sample (policy + value + distribution)
            flop_per_update_rollout = int(f_fwd * n_steps * n_envs)

            # Training: (forward + backward) per sample, times n_epochs
            flop_per_update_train = int(f_tot * n_steps * n_envs * n_epochs)

            flop_per_update_total = flop_per_update_rollout + flop_per_update_train
            mlflow.log_param("forward_flop", int(f_fwd))
            mlflow.log_param("backward_flop", int(f_bwd))
            mlflow.log_param("total_flop_per_sample", int(f_tot))
            mlflow.log_param("flop_per_update_rollout", int(flop_per_update_rollout))
            mlflow.log_param("flop_per_update_train", int(flop_per_update_train))
            mlflow.log_param("flop_per_update_total", int(flop_per_update_total))
            mlflow.log_param("n_steps", int(n_steps))
            mlflow.log_param("n_envs", int(n_envs))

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

def get_flop_on_runs_in_batch(batch_id: str):
    flop_runs = []
    parent_run = client.get_run(batch_id)
    experiment_id = parent_run.info.experiment_id
    finished_runs = client.search_runs(
            [experiment_id],
            filter_string=(f'tags.mlflow.parentRunId = "{batch_id}"'),
            order_by=["attributes.start_time ASC"],
            max_results=10000,
        )
    for run in finished_runs:
        flop_data = {}

        run_id = run.info.run_id
        run_name = run.info.run_name
        flop_data["run_id"] = run_id
        flop_data["run_name"] = run_name

        flop_fwd = run.data.params.get("forward_flop")
        flop_bwd = run.data.params.get("backward_flop")
        flop_total = run.data.params.get("total_flop_per_sample")
        n_steps = run.data.params.get("n_steps")
        n_envs = run.data.params.get("n_envs")
        flop_per_update_rollout = run.data.params.get("flop_per_update_rollout")
        flop_per_update_train = run.data.params.get("flop_per_update_train")
        flop_per_update_total = run.data.params.get("flop_per_update_total")

        flop_data["flop_fwd"] = flop_fwd
        flop_data["flop_bwd"] = flop_bwd
        flop_data["flop_total"] = flop_total
        flop_data["n_steps"] = n_steps
        flop_data["n_envs"] = n_envs
        flop_data["flop_per_update_rollout"] = flop_per_update_rollout
        flop_data["flop_per_update_train"] = flop_per_update_train
        flop_data["flop_per_update_total"] = flop_per_update_total
        
        flop_runs.append(flop_data)
    return flop_runs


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
    end_gif_runs: int = 1,
    vecnormalize_path: str | None = None,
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
    # Ensure VecNormalize stats are saved if a path is provided and a model env contains them
    if vecnormalize_path and model is not None:
        try:
            from stable_baselines3.common.vec_env import VecNormalize as VN  # local import to avoid heavy deps at top-level
            env = model.get_env()
            # Try to save stats from the bound env if not already present
            vpath = Path(vecnormalize_path)
            if env is not None and isinstance(env, VN) and not vpath.exists():
                vpath.parent.mkdir(parents=True, exist_ok=True)
                env.save(str(vpath))  # type: ignore
        except Exception:
            pass

    if render and mt1_name:
        # Render multiple GIFs from the best checkpoint into a subfolder
        best_model_path = Path(run_folder) / "best_model.zip"
        if best_model_path.exists():
            try:
                best_model = PPO.load(str(best_model_path))
                best_dir = Path(run_folder) / "best-gif"
                best_dir.mkdir(parents=True, exist_ok=True)
                runs = max(1, int(end_gif_runs))
                for i in range(runs):
                    gif_path = best_dir / f"{mt1_name}_{i+1:02d}.gif"
                    render_gif(mt1_name, best_model, str(gif_path), seed=i, vecnormalize_path=vecnormalize_path)
            except Exception:
                # Do not fail training if rendering fails
                pass
    if model and path and mt1_name:
        model.save(path)
        if render:
            try:
                # Render multiple GIFs from the final model into a subfolder
                final_dir = Path(run_folder) / "final-gif"
                final_dir.mkdir(parents=True, exist_ok=True)
                runs = max(1, int(end_gif_runs))
                for i in range(runs):
                    gif_path = final_dir / f"{mt1_name}_{i+1:02d}.gif"
                    render_gif(mt1_name, model, str(gif_path), seed=i, vecnormalize_path=vecnormalize_path)
            except Exception:
                pass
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
    # Local cache directory for this run's artifacts
    artifact_dir = Path("models") / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    def load_run_name_from_local() -> str | None:
        """Try to infer the run name (MT1 task) from local artifacts to avoid server calls."""
        # Prefer a non-best zip file name if present (e.g., drawer-open-v3.zip)
        try:
            zips = [p for p in artifact_dir.glob("*.zip") if p.name != "best_model.zip"]
            if len(zips) == 1:
                return zips[0].stem
        except Exception:
            pass
        # Try training_info.yaml if available
        try:
            info_path = artifact_dir / "training_info.yaml"
            if info_path.exists():
                data = yaml.safe_load(info_path.read_text())
                if isinstance(data, dict):
                    training = data.get("training")
                    if isinstance(training, dict):
                        rn = training.get("run_name") or training.get("mt1_name")
                        if isinstance(rn, str) and rn:
                            return rn
        except Exception:
            pass
        return None

    def ensure_file(artifact_path: str) -> Path | None:
        """Ensure a single artifact file exists locally; download directly if missing."""
        local_path = artifact_dir / artifact_path
        if local_path.exists():
            return local_path
        # Try direct download of the specific file without listing the entire artifact tree
        try:
            mlflow.artifacts.download_artifacts(  # type: ignore
                run_id=run_id,
                artifact_path=artifact_path,
                dst_path=str(artifact_dir),
            )
            if local_path.exists():
                return local_path
        except Exception:
            # Swallow and let callers decide on fallback
            return None
        return None

    # Fast local path selection: avoid network when cache is present
    selected_local: Path | None = None
    if use_best:
        candidate = artifact_dir / "best_model.zip"
        if candidate.exists():
            selected_local = candidate
    else:
        # If exactly one non-best zip is present, use it without contacting server
        non_best = [p for p in artifact_dir.glob("*.zip") if p.name != "best_model.zip"]
        if len(non_best) == 1:
            selected_local = non_best[0]

    # If not resolved locally, determine run name with minimal calls
    mt1_name_local = load_run_name_from_local()
    if selected_local is None and not use_best and mt1_name_local:
        candidate = artifact_dir / f"{mt1_name_local}.zip"
        if candidate.exists():
            selected_local = candidate

    # If still unresolved and needed, fetch run_name from MLflow (single call)
    mt1_name = mt1_name_local or str(mlflow.get_run(run_id).info.run_name)

    # Ensure required files exist locally, downloading only the specific ones
    if selected_local is None:
        target_name = "best_model.zip" if use_best else f"{mt1_name}.zip"
        selected_local = ensure_file(target_name)

    # Opportunistically fetch VecNormalize stats if missing
    try:
        vec_path = artifact_dir / "vecnormalize.pkl"
        if not vec_path.exists():
            ensure_file("vecnormalize.pkl")
    except Exception:
        pass

    # Final fallback: if still not found, list only top-level artifacts to locate the zip
    if selected_local is None:
        client = MlflowClient()
        try:
            artifacts: list[str] = [str(x.path) for x in client.list_artifacts(run_id)]
        except Exception:
            artifacts = []
        artifact = first_match(artifacts, "best") if use_best else first_match(artifacts, mt1_name)
        assert artifact, f"No model artifact found for run {run_id}; use_best={use_best}"
        selected_local = ensure_file(artifact)  # attempt direct download by explicit path
        assert selected_local and selected_local.exists(), "Failed to download selected artifact"

    # Load the model from the resolved local path
    if env:
        model = PPO.load(str(selected_local), env=env)
    else:
        model = PPO.load(str(selected_local))
    return model, mt1_name
