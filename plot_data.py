from git import Repo
import mlflow
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import DEFAULT_PLOTLY_COLORS

MLFLOW_URI = "http://158.39.48.155:8885"
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(Repo(".").active_branch.name)
client = mlflow.MlflowClient()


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


rewards_full, timesteps_full = get_rewards_and_timesteps(
    run_name="dial-turn-v3",
    use_lora=False,
)
rewards_lora_3, timesteps_lora_3 = get_rewards_and_timesteps(
    run_name="dial-turn-v3", use_lora=True, lora_rank="3"
)

print(rewards_lora_3)
