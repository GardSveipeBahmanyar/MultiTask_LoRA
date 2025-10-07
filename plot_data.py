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
        filter_parts.append(f'params.lora_rank = "{lora_rank}"')

    runs: pd.DataFrame = mlflow.search_runs(
        experiment_names=["batch_run"],
        filter_string=" AND ".join(filter_parts),
    )  # type: ignore

    run_ids = runs["run_id"].tolist()
    metric_histories = [
        client.get_metric_history(run_id, "reward") for run_id in run_ids
    ]

    rewards = [[entry.value for entry in history] for history in metric_histories]
    timesteps = [[entry.step for entry in history] for history in metric_histories]

    return rewards, timesteps


def plot_reward_histories(
    reward_sets: list[list[list[float]]],
    timestep_sets: list[list[list[int]]],
    series_names: list[str] | None = None,
) -> None:
    if len(reward_sets) != len(timestep_sets):
        raise ValueError("reward_sets and timestep_sets must have the same length")

    fig = go.Figure()

    def _as_rgba(color_value: str, alpha: float) -> str:
        color_value = color_value.strip()

        if color_value.startswith("#"):
            hex_color = color_value.lstrip("#")
            if len(hex_color) != 6:
                raise ValueError("Expected hex color in format RRGGBB")
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)
        elif color_value.startswith("rgb(") or color_value.startswith("rgba("):
            start = color_value.index("(") + 1
            end = color_value.index(")")
            components = [
                component.strip() for component in color_value[start:end].split(",")
            ]
            if len(components) < 3:
                raise ValueError("Expected at least three components in rgb/rgba color")
            r, g, b = (int(float(component)) for component in components[:3])
        else:
            raise ValueError("Unsupported color format")

        return f"rgba({r}, {g}, {b}, {alpha})"

    for series_index, (rewards, timesteps) in enumerate(
        zip(reward_sets, timestep_sets), start=1
    ):
        if len(rewards) != len(timesteps):
            raise ValueError(
                "Each reward history collection must match the timestep collection in length"
            )

        color = DEFAULT_PLOTLY_COLORS[(series_index - 1) % len(DEFAULT_PLOTLY_COLORS)]
        name = (
            series_names[series_index - 1]
            if series_names and series_index - 1 < len(series_names)
            else f"Series {series_index}"
        )

        step_stats: dict[int, list[float]] = {}
        for history_timesteps, history_rewards in zip(timesteps, rewards):
            for step, reward in zip(history_timesteps, history_rewards):
                stats = step_stats.setdefault(step, [0.0, 0.0, 0.0])
                stats[0] += reward
                stats[1] += reward * reward
                stats[2] += 1.0

        if not step_stats:
            continue

        mean_steps = sorted(step_stats)
        mean_rewards: list[float] = []
        std_devs: list[float] = []
        counts: list[int] = []
        for step in mean_steps:
            sum_reward, sum_sq, count = step_stats[step]
            mean_reward = sum_reward / count
            variance = max(sum_sq / count - mean_reward * mean_reward, 0.0)
            std_dev = variance**0.5
            mean_rewards.append(mean_reward)
            std_devs.append(std_dev)
            counts.append(int(count))

        lower_bounds = [mean - std for mean, std in zip(mean_rewards, std_devs)]
        upper_bounds = [mean + std for mean, std in zip(mean_rewards, std_devs)]
        fill_color = _as_rgba(color, 0.18)

        fig.add_trace(
            go.Scatter(
                x=mean_steps,
                y=lower_bounds,
                mode="lines",
                line=dict(width=0, color=color),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        fig.add_trace(
            go.Scatter(
                x=mean_steps,
                y=upper_bounds,
                mode="lines",
                line=dict(width=0, color=color),
                fill="tonexty",
                fillcolor=fill_color,
                name=f"{name} Mean ± σ",
                hovertemplate="Step %{x}<br>Mean ± σ range<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=mean_steps,
                y=mean_rewards,
                mode="lines+markers",
                line=dict(color=color, width=3),
                marker=dict(
                    color=counts,
                    colorscale="Blues",
                    showscale=series_index == 1,
                    colorbar=dict(title="Runs contributing"),
                    size=6,
                    line=dict(width=1, color=color),
                ),
                customdata=counts,
                hovertemplate="Step %{x}<br>Mean reward %{y:.3f}<br>Runs contributing %{customdata}<extra></extra>",
                name=f"{name} Mean reward",
            )
        )

    fig.update_layout(
        xaxis_title="Step",
        yaxis_title="Reward",
        hovermode="x unified",
    )

    fig.show()


rewards_full, timesteps_full = get_rewards_and_timesteps(
    run_name="dial-turn-v3",
    use_lora=False,
)
rewards_lora_3, timesteps_lora_3 = get_rewards_and_timesteps(
    run_name="dial-turn-v3", use_lora=True
)

plot_reward_histories(
    [rewards_full, rewards_lora_3],
    [timesteps_full, timesteps_lora_3],
    ["full", "lora"],
)
print(rewards_lora_3)
