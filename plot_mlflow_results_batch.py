import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import uniform_filter1d
from mlflow_setup import get_rewards_and_timesteps_from_batch


def plot_reward_vs_efficiency(batch_id, title="MLflow Results Batch", save_path=None, smooth_window=10):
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


def plot_efficiency_ratio(batch_id, title="Efficiency Ratio (Reward / Compute)", save_path=None, smooth_window=10, eps=1e-9):
    """
    Efficiency ratio = Reward / (Timesteps × Trainable Parameters)
    Bruker samme input som plot_reward_vs_efficiency, men plottet viser ratio.
    """
    all_rewards, all_timesteps, all_timesteps_times_trainable = get_rewards_and_timesteps_from_batch(batch_id)

    trainable_params = [
        (ttt[0] // tt[0]) if (len(ttt) and len(tt) and tt[0] != 0) else 1
        for ttt, tt in zip(all_timesteps_times_trainable, all_timesteps)
    ]

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 8))

    min_len = min(len(r) for r in all_rewards)
    x_compute = [np.array(t[:min_len]) * tp for t, tp in zip(all_timesteps, trainable_params)]
    smoothed_rewards = [uniform_filter1d(r[:min_len], size=max(1, min(smooth_window, min_len))) for r in all_rewards]

    ratios = [y / (x + eps) for x, y in zip(x_compute, smoothed_rewards)]

    for x, r in zip(x_compute, ratios):
        ax.plot(x, r, alpha=0.2, linewidth=1)

    mean_x = np.mean(x_compute, axis=0)
    mean_ratio = np.mean(ratios, axis=0)
    std_ratio = np.std(ratios, axis=0)

    ax.plot(mean_x, mean_ratio, linewidth=2.5, label="Mean efficiency ratio")
    ax.fill_between(mean_x, mean_ratio - std_ratio, mean_ratio + std_ratio, alpha=0.2)

    ax.set_xlabel("Timesteps × Trainable Parameters")
    ax.set_ylabel("Efficiency Ratio (Reward / Compute)")
    ax.set_title(title)
    ax.legend()
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved to {save_path}")
    else:
        plt.show()



lora_batch_id = "cee2e670edc144508fe54f98753a1df6"
full_batch_id = "35d47299a07245aeab49b3fbe09d501f"

smooth_factor = 20

plot_reward_vs_efficiency(lora_batch_id, title="LoRA Runs", save_path="lora_runs_efficiency.png", smooth_window=smooth_factor)
plot_reward_vs_efficiency(full_batch_id, title="Full Model Runs", save_path="full_model_runs_efficiency.png", smooth_window=smooth_factor)
plot_compare_batches(lora_batch_id, full_batch_id, x_mode="efficiency", title="LoRA vs Full — Efficiency", save_path="compare_efficiency.png", smooth_window=smooth_factor)
plot_compare_batches(lora_batch_id, full_batch_id, x_mode="timesteps",  title="LoRA vs Full — Timesteps",  save_path="compare_timesteps.png", smooth_window=smooth_factor)
