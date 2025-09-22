from typing import List
from git import Repo
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import VecEnv
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym

from render_gif import render_gif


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
            if hasattr(self, "logger") and hasattr(self.logger, "get_log_dict"):
                vals = self.logger.get_log_dict()
            else:
                vals = getattr(self.logger, "name_to_value", {})

            if "eval/success_rate" in vals:
                mlflow.log_metric(
                    "success_rate", vals["eval/success_rate"], step=self.num_timesteps
                )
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
                mlflow.log_metric(
                    "reward_std", float(np.std(rewards)), step=self.num_timesteps
                )

            if self.run_path:
                log_model(self.run_path)
        return True


MLFLOW_URI = "http://158.39.48.155:8885"
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(Repo(".").active_branch.name)


def log_model(
    run_folder: str,
    path: str | None = None,
    model: PPO | None = None,
    mt1_name: str | None = None,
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
    artifact_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, dst_path="models/" + run_id
    )
    artifacts = [x.path for x in MlflowClient().list_artifacts(run_id)]
    assert isinstance(artifacts, list)
    assert len(artifacts) and isinstance(artifacts[0], str)
    if use_best:
        artifact = first_match(artifacts, "best")  # type: ignore
    else:
        artifact = first_match(artifacts, mt1_name)  # type: ignore
    assert artifact

    print(f"using {artifact_path + artifact}")
    if env:
        model = PPO.load(artifact_path + artifact, env=env)
    else:
        model = PPO.load(artifact_path + artifact)
    return model, mt1_name
