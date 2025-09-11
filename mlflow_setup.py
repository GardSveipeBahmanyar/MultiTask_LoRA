from git import Repo
import mlflow
from mlflow.tracking import MlflowClient
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


METRICS_TO_DROP = ("train/clip_range", "train/learning_rate", "train/n_updates")


class MLflowCallback(BaseCallback):
    def __init__(self, log_every=1000):
        super().__init__()
        self.log_every = log_every

    def _on_step(self) -> bool:
        if self.n_calls % self.log_every == 0:
            # SB3 keeps latest scalars here:
            vals = getattr(self.model.logger, "name_to_value", {})
            filtered_vals = [
                (k, v) for k, v in vals.items() if k not in METRICS_TO_DROP
            ]
            for k, v in filtered_vals:
                if isinstance(v, (int, float)):
                    mlflow.log_metric(
                        k.split("/")[-1], float(v), step=self.num_timesteps
                    )
        return True


MLFLOW_URI = "http://158.39.48.155:8885"
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(Repo(".").active_branch.name)


def log_model(path: str, run_folder: str, model: PPO):
    model.save(path)
    mlflow.log_artifacts(run_folder)
    mlflow.log_metric("timesteps", model.num_timesteps)


def load_model(run_id: str) -> tuple[PPO, str]:
    mlflow.artifacts.download_artifacts(run_id=run_id, dst_path="models")
    artifacts = MlflowClient().list_artifacts(run_id)
    assert len(artifacts)
    assert artifacts[0].path[-4:] == ".zip"

    mt1_name = str(mlflow.get_run(run_id).info.run_name)

    return PPO.load("models/" + artifacts[0].path[:-4]), mt1_name
