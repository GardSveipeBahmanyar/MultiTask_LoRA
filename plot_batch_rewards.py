import matplotlib.pyplot as plt
import numpy as np

from train.mlflow_setup import get_rewards_and_timesteps_from_batch

BATCH_RUN_ID = "862e59b7f29741ee8982c88064bb65de"
LORA_BATCH_RUN_ID = "69dff0ce1ecb49d097f37cd1a5e03cc1"


def _compute_mean_and_band(
    batch_run_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    rewards, _, timesteps_times_trainable = get_rewards_and_timesteps_from_batch(
        batch_run_id
    )

    step_arrays = [
        np.asarray(steps, dtype=float)
        for steps in timesteps_times_trainable
        if len(steps) > 0
    ]
    if not step_arrays:
        print(f"No step data available for batch run ID {batch_run_id}.")
        return None

    all_steps = np.unique(np.concatenate(step_arrays))

    if all_steps.size == 0:
        print(f"No reward data available for batch run ID {batch_run_id}.")
        return None

    interpolated_rewards = []
    for reward_series, scaled_steps in zip(rewards, timesteps_times_trainable):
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
        print(f"Not enough data to compute statistics for batch {batch_run_id}.")
        return None

    reward_matrix = np.vstack(interpolated_rewards)
    means = np.nanmean(reward_matrix, axis=0)
    variances = np.nanvar(reward_matrix, axis=0)
    stds = np.sqrt(variances)
    lower_bound = means - stds
    upper_bound = means + stds

    return all_steps, means, lower_bound, upper_bound


def main() -> None:
    primary_stats = _compute_mean_and_band(BATCH_RUN_ID)
    lora_stats = _compute_mean_and_band(LORA_BATCH_RUN_ID)

    if primary_stats is None and lora_stats is None:
        return

    plt.figure(figsize=(10, 6))

    if primary_stats is not None:
        steps, mean, lower, upper = primary_stats
        plt.plot(steps, mean, color="tab:blue", label="Mean Reward (Baseline)")
        plt.fill_between(
            steps,
            lower,
            upper,
            color="tab:blue",
            alpha=0.2,
        )

    if lora_stats is not None:
        steps, mean, lower, upper = lora_stats
        plt.plot(steps, mean, color="tab:orange", label="Mean Reward (LoRA)")
        plt.fill_between(
            steps,
            lower,
            upper,
            color="tab:orange",
            alpha=0.15,
        )

    plt.xlabel("Timesteps × Trainable Params")
    plt.ylabel("Reward")
    plt.title(
        "Reward vs. Timesteps × Trainable Params\n"
        f"Batch {BATCH_RUN_ID} vs. LoRA {LORA_BATCH_RUN_ID}"
    )
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
