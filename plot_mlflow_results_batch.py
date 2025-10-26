import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import uniform_filter1d
from train.mlflow_setup import get_rewards_and_timesteps_from_batch, get_flop_on_runs_in_batch


def plot_reward_vs_efficiency(batch_id, title="MLflow Results Batch", save_path=None, smooth_window=10):
    """
    Plot reward vs (timesteps × trainable parameters) for all runs in a batch.
    """

    all_rewards, all_timesteps, all_timesteps_times_trainable = get_rewards_and_timesteps_from_batch(batch_id)

    trainable_params = [ttt[0] // tt[0] if len(ttt) and len(tt) and tt[0] != 0 else 1
                        for ttt, tt in zip(all_timesteps_times_trainable, all_timesteps)]

    sns.set_style("whitegrid")
    print(trainable_params)
    fig, ax = plt.subplots(figsize=(10, 8))

    min_len = min(len(r) for r in all_rewards)
    x_vals = [np.array(t[:min_len]) * tp for t, tp in zip(all_timesteps, trainable_params)]
    smoothed_rewards = [uniform_filter1d(r[:min_len], size=smooth_window) for r in all_rewards]

    for x, y in zip(x_vals, smoothed_rewards):
        ax.plot(x, y, alpha=0.2, linewidth=1)

    mean_x = np.mean(x_vals, axis=0)
    mean_reward = np.mean(smoothed_rewards, axis=0)
    std_reward = np.std(smoothed_rewards, axis=0)
    ax.plot(mean_x, mean_reward, linewidth=2.5, label="Mean reward")
    ax.fill_between(mean_x, mean_reward - std_reward, mean_reward + std_reward, alpha=0.2)

    ax.set_xlabel("Timesteps × Trainable Parameters")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend()
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved to {save_path}")
    else:
        plt.show()


def plot_reward_vs_timesteps(batch_id, title="MLflow Results Batch", save_path=None, smooth_window=10):
    """
    Plot reward vs timesteps for all runs in a batch.
    """

    all_rewards, all_timesteps, _ = get_rewards_and_timesteps_from_batch(batch_id)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 8))

    min_len = min(len(r) for r in all_rewards)
    x_vals = [np.array(t[:min_len]) for t in all_timesteps]
    smoothed_rewards = [uniform_filter1d(r[:min_len], size=smooth_window) for r in all_rewards]

    for x, y in zip(x_vals, smoothed_rewards):
        ax.plot(x, y, alpha=0.2, linewidth=1)

    mean_x = np.mean(x_vals, axis=0)
    mean_reward = np.mean(smoothed_rewards, axis=0)
    std_reward = np.std(smoothed_rewards, axis=0)
    ax.plot(mean_x, mean_reward, linewidth=2.5, label="Mean reward")
    ax.fill_between(mean_x, mean_reward - std_reward, mean_reward + std_reward, alpha=0.2)

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend()
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved to {save_path}")
    else:
        plt.show()


def _prep_batch(batch_id, x_mode, smooth_window):
    """
    Hjelpefunksjon for plot_compare_batches.
    x_mode: 'efficiency' (timesteps × trainable_params) eller 'timesteps'
    """
    all_rewards, all_timesteps, all_timesteps_times_trainable = get_rewards_and_timesteps_from_batch(batch_id)

    if not all_rewards or not all_timesteps:
        raise ValueError("Batch ser tom ut: mangler rewards/timesteps.")

    min_len_rewards  = min(len(r) for r in all_rewards)
    min_len_timesteps = min(len(t) for t in all_timesteps)
    min_len = min(min_len_rewards, min_len_timesteps)
    if min_len <= 0:
        raise ValueError("Batch inneholder tomme serier (min_len == 0).")

    k = max(1, min(smooth_window, min_len))

    if x_mode == "efficiency":
        trainable_params = [
            (ttt[0] // tt[0]) if (len(ttt) and len(tt) and tt[0] != 0) else 1
            for ttt, tt in zip(all_timesteps_times_trainable, all_timesteps)
        ]
        x_vals = [np.array(t[:min_len]) * tp for t, tp in zip(all_timesteps, trainable_params)]
    elif x_mode == "timesteps":
        x_vals = [np.array(t[:min_len]) for t in all_timesteps]
    else:
        raise ValueError("x_mode must be 'efficiency' or 'timesteps'")

    y_vals = [uniform_filter1d(r[:min_len], size=k) for r in all_rewards]

    return x_vals, y_vals



def plot_compare_batches(
    lora_batch_id,
    full_batch_id,
    x_mode="efficiency",
    title=None,
    lora_label="LoRA",
    full_label="Full",
    smooth_window=10,
    save_path=None
):
    """
    Sammenligner LoRA vs Full på ett plot (kun to grafer: mean ± std for hver).
    x_mode: 'efficiency' (timesteps × trainable_params) eller 'timesteps'
    """
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(20, 8))

    x_lora, y_lora = _prep_batch(lora_batch_id, x_mode, smooth_window)
    x_full, y_full = _prep_batch(full_batch_id, x_mode, smooth_window)

    min_len = min(min(len(x) for x in x_lora), min(len(x) for x in x_full))
    x_lora = [x[:min_len] for x in x_lora]; y_lora = [y[:min_len] for y in y_lora]
    x_full = [x[:min_len] for x in x_full]; y_full = [y[:min_len] for y in y_full]

    mean_x_lora = np.mean(np.stack(x_lora, axis=0), axis=0)
    mean_x_full = np.mean(np.stack(x_full, axis=0), axis=0)

    mean_y_lora = np.mean(np.stack(y_lora, axis=0), axis=0)
    std_y_lora  = np.std (np.stack(y_lora, axis=0), axis=0)

    mean_y_full = np.mean(np.stack(y_full, axis=0), axis=0)
    std_y_full  = np.std (np.stack(y_full, axis=0), axis=0)

    ax.plot(mean_x_lora, mean_y_lora, linewidth=2.5, label=lora_label)
    ax.fill_between(mean_x_lora, mean_y_lora - std_y_lora, mean_y_lora + std_y_lora, alpha=0.2)

    ax.plot(mean_x_full, mean_y_full, linewidth=2.5, label=full_label)
    ax.fill_between(mean_x_full, mean_y_full - std_y_full, mean_y_full + std_y_full, alpha=0.2)

    x_label = "Timesteps × Trainable Parameters" if x_mode == "efficiency" else "Timesteps"
    ax.set_xlabel(x_label)
    ax.set_ylabel("Reward")
    ax.set_title(title or f"{lora_label} vs {full_label} — Reward vs {x_label}")
    ax.legend()
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved to {save_path}")
    else:
        plt.show()

    return fig, ax


def compare_flop_between_runs(batch_id: str):
    all_rewards, all_timesteps, _ = get_rewards_and_timesteps_from_batch(batch_id)
    flop_runs = get_flop_on_runs_in_batch(batch_id)
    for run in flop_runs:
        print(run)
    
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 8))
    
    flop_estimates = []

    colors = sns.color_palette("husl", len(all_rewards))

    for i, (rewards, timesteps, flop_data) in enumerate(zip(all_rewards, all_timesteps, flop_runs)):
        run_name = flop_data.get("run_name", f"Run {i+1}")
        flop_per_update_total = int(flop_data.get('flop_per_update_total', '0'))
        n_steps = int(flop_data.get('n_steps', '1'))
        n_envs = int(flop_data.get('n_envs', '1'))

        flop_per_timestep = flop_per_update_total / (n_steps * n_envs)
        flops = [int(ts) * flop_per_timestep / 1e12 for ts in timesteps]  
        flop_estimates.append(flops)

        smoothed_rewards = uniform_filter1d(rewards, size=20)

        line, = ax.plot(flops, smoothed_rewards[:len(flops)], color=colors[i], linewidth=1.8, label=run_name)

        ax.text(flops[-1], smoothed_rewards[min(len(flops), len(smoothed_rewards)) - 1], f" {run_name}", color=colors[i], fontsize=9, va="center")

    ax.set_xlabel("Total Compute (×10¹² FLOPs)", fontsize=12)
    ax.set_ylabel("Average Episode Reward", fontsize=12)
    ax.set_title("Compute Efficiency: LoRA Fine-tuning vs Full Fine-tuning", fontsize=14, weight="bold")

    ax.legend(title="Run", loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig("flop_vs_reward.png", bbox_inches="tight", dpi=300)
    print("✅ Saved to 'flop_vs_reward.png'")
    return fig, ax


# lora_batch_id = "cee2e670edc144508fe54f98753a1df6"
# full_batch_id = "35d47299a07245aeab49b3fbe09d501f"

# smooth_factor = 20

# plot_reward_vs_efficiency(lora_batch_id, title="LoRA Runs", save_path="lora_runs_efficiency.png", smooth_window=smooth_factor)
# plot_reward_vs_efficiency(full_batch_id, title="Full Model Runs", save_path="full_model_runs_efficiency.png", smooth_window=smooth_factor)
# plot_compare_batches(lora_batch_id, full_batch_id, x_mode="efficiency", title="LoRA vs Full — Efficiency", save_path="compare_efficiency.png", smooth_window=smooth_factor)
# plot_compare_batches(lora_batch_id, full_batch_id, x_mode="timesteps",  title="LoRA vs Full — Timesteps",  save_path="compare_timesteps.png", smooth_window=smooth_factor)

batch_test_flop = "b128a4048aa4498a966b820a5348f501"
compare_flop_between_runs(batch_test_flop)