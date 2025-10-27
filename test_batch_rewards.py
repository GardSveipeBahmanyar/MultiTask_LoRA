import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from typing import Any

from train.mlflow_setup import get_rewards_and_timesteps_from_batch

BATCH_RUN_CONFIGS = {
    "Mean Reward (Baseline)": {
        "run_id": "7e272237228e40c6913fe8fc9d782483",
        "color": "tab:blue",
        "fill_alpha": 0.2,
        "forward_backward_flops": 3976859,
    },
    "Mean Reward (LoRA)": {
        "run_id": "c8a61fb9aa9c4416b1966ce912e9b7ea",
        "color": "tab:orange",
        "fill_alpha": 0.15,
        "forward_backward_flops": 2832155,
    },
}


def _compute_mean_and_band(
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    run_id = config["run_id"]
    rewards,_ , _, timesteps = get_rewards_and_timesteps_from_batch(
        run_id,
        min_success_rate=0.8,
        default_forward_backward_flops=config.get("forward_backward_flops"),
    )

    step_arrays = [
        np.asarray(steps, dtype=float) for steps in timesteps if len(steps) > 0
    ]
    if not step_arrays:
        print(f"No step data available for batch run ID {run_id}.")
        return None

    all_steps = np.unique(np.concatenate(step_arrays))

    if all_steps.size == 0:
        print(f"No reward data available for batch run ID {run_id}.")
        return None

    interpolated_rewards = []
    for reward_series, scaled_steps in zip(rewards, timesteps):
        if len(reward_series) < 2 or len(scaled_steps) < 2:
            continue
        run_steps = np.asarray(scaled_steps, dtype=float)
        run_rewards = np.asarray(reward_series, dtype=float)
        unique_steps, unique_indices = np.unique(run_steps, return_index=True)
        unique_rewards = run_rewards[unique_indices]

        # Only interpolate within the range covered by the run.
        interpolated = np.full_like(all_steps, np.nan, dtype=float)
        in_range = (all_steps >= unique_steps[0]) & (all_steps <= unique_steps[-1])
        interpolated[in_range] = np.interp(
            all_steps[in_range], unique_steps, unique_rewards
        )
        interpolated_rewards.append(interpolated)

    if not interpolated_rewards:
        print(f"Not enough data to compute statistics for batch {run_id}.")
        return None

    reward_matrix = np.vstack(interpolated_rewards)
    means = np.nanmean(reward_matrix, axis=0)
    variances = np.nanvar(reward_matrix, axis=0)
    stds = np.sqrt(variances)
    lower_bound = means - stds
    upper_bound = means + stds

    def _median_smooth(values: np.ndarray, window_size: int = 5) -> np.ndarray:
        if values.size <= 1:
            return values
        window_size = min(window_size, values.size)
        if window_size % 2 == 0:
            window_size -= 1
        if window_size <= 1:
            return values
        pad_width = window_size // 2
        padded = np.pad(values, pad_width, mode="edge")
        windows = sliding_window_view(padded, window_size)
        return np.median(windows, axis=-1)

    means = _median_smooth(means)
    lower_bound = _median_smooth(lower_bound)
    upper_bound = _median_smooth(upper_bound)

    return all_steps, means, lower_bound, upper_bound


def main() -> None:
    computed_stats: dict[
        str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    for label, config in BATCH_RUN_CONFIGS.items():
        stats = _compute_mean_and_band(config)
        if stats is not None:
            computed_stats[label] = stats

    if not computed_stats:
        return

    plt.figure(figsize=(10, 6))

    for label, stats in computed_stats.items():
        steps, mean, lower, upper = stats
        color = BATCH_RUN_CONFIGS[label].get("color")
        fill_alpha = BATCH_RUN_CONFIGS[label].get("fill_alpha", 0.2)
        plot_kwargs = {"label": label}
        if color:
            plot_kwargs["color"] = color

        plt.plot(steps, mean, **plot_kwargs)
        plt.fill_between(
            steps,
            lower,
            upper,
            color=color,
            alpha=fill_alpha,
        )

    plt.xlabel("Timesteps × Trainable Params")
    plt.ylabel("Reward")
    plt.title(
        "Reward vs. Timesteps × Trainable Params\n vs. ".join(computed_stats.keys())
    )
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
