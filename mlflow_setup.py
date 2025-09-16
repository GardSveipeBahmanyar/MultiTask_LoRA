from typing import List
from git import Repo
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy

from render_gif import render_gif


METRICS_TO_DROP = ("train/clip_range", "train/learning_rate", "train/n_updates")


class MLflowCallback(BaseCallback):
    def __init__(
        self,
        log_every=1000,
        run_path: str | None = None,
        eval_env=None,
        n_eval_episodes: int = 5,
    ):
        super().__init__()
        self.log_every = log_every
        self.run_path = run_path
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes

    def _on_step(self) -> bool:
        if self.n_calls % self.log_every == 0:
            vals = getattr(self.model.logger, "name_to_value", {})
            filtered_vals = [
                (k, v) for k, v in vals.items() if k not in METRICS_TO_DROP
            ]
            for k, v in filtered_vals:
                if isinstance(v, (int, float)):
                    # Use short metric names like before
                    mlflow.log_metric(
                        k.split("/")[-1], float(v), step=self.num_timesteps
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
    if model and path and mt1_name:
        model.save(path)
        render_gif(mt1_name, model, path + ".gif")
    mlflow.log_artifacts(run_folder)
    if model:
        mlflow.log_metric("timesteps", model.num_timesteps)


def first_match(strings: list[str], substring: str) -> str | None:
    for s in strings:
        if substring in s:
            return s
    return None


def load_model(run_id: str, use_best: bool) -> tuple[PPO, str]:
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
    return PPO.load(artifact_path + artifact), mt1_name
