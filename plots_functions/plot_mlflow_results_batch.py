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


def compare_flop_between_runs(batch_id: str, save_path: str = "flop_vs_reward.png"):
    """
    Plot reward vs estimated FLOPs for all runs in a batch.
    """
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
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    print("✅ Saved to ", save_path)
    return fig, ax

def plot_compare_batches_flops(
    lora_batch_id,
    full_batch_id,
    lora_label="LoRA",
    full_label="Full",
    smooth_window=20,
    units="TFLOPs",           # "GFLOPs", "TFLOPs", "PFLOPs"
    title=None,
    save_path=None,
):
    scale = {"GFLOPs":1e9, "TFLOPs":1e12, "PFLOPs":1e15}.get(units, 1e12)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))

    x_lora, y_lora = _prep_batch_flops(lora_batch_id, smooth_window, scale)
    x_full, y_full = _prep_batch_flops(full_batch_id, smooth_window, scale)

    # Finn felles lengde på tvers av alle kurver i begge batcher
    min_len_lora = min(len(x) for x in x_lora)
    min_len_full = min(len(x) for x in x_full)
    m = min(min_len_lora, min_len_full)

    # Kutt alle til felles lengde og stack
    X_lora = np.stack([x[:m] for x in x_lora], axis=0)
    Y_lora = np.stack([y[:m] for y in y_lora], axis=0)
    X_full = np.stack([x[:m] for x in x_full], axis=0)
    Y_full = np.stack([y[:m] for y in y_full], axis=0)

    # x antas lik innen batch (samme tidssteg*FLOPs), ta middel
    x_lora_mean = X_lora.mean(axis=0)
    x_full_mean = X_full.mean(axis=0)

    y_lora_mean = Y_lora.mean(axis=0)
    y_lora_std  = Y_lora.std(axis=0)

    y_full_mean = Y_full.mean(axis=0)
    y_full_std  = Y_full.std(axis=0)

    ax.plot(x_lora_mean, y_lora_mean, linewidth=2.2, label=lora_label)
    ax.fill_between(x_lora_mean, y_lora_mean - y_lora_std, y_lora_mean + y_lora_std, alpha=0.2)

    ax.plot(x_full_mean, y_full_mean, linewidth=2.2, label=full_label)
    ax.fill_between(x_full_mean, y_full_mean - y_full_std, y_full_mean + y_full_std, alpha=0.2)

    ax.set_xlabel(f"Total compute ({units})")
    ax.set_ylabel("Average episode reward")
    ax.set_title(title or f"{lora_label} vs {full_label} — Reward vs Compute")
    ax.legend()
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved to {save_path}")

    return fig, ax


def _prep_batch_flops(batch_id, smooth_window, scale):
    """Returnerer lister av (x=FLOPs, y=smoothet reward) per run, uten interpolering."""
    all_rewards, all_timesteps, _ = get_rewards_and_timesteps_from_batch(batch_id)
    flop_runs = get_flop_on_runs_in_batch(batch_id)
    n = min(len(all_rewards), len(all_timesteps), len(flop_runs))
    if n == 0:
        raise ValueError("Batch ser tom ut.")

    xs, ys = [], []
    for rewards, timesteps, flop_data in zip(all_rewards[:n], all_timesteps[:n], flop_runs[:n]):
        if len(rewards) == 0 or len(timesteps) == 0:
            continue

        flop_total = int(flop_data.get("flop_per_update_total", "0"))
        n_steps    = int(flop_data.get("n_steps", "1"))
        n_envs     = int(flop_data.get("n_envs", "1"))
        denom = max(n_steps * n_envs, 1)
        flop_per_timestep = flop_total / denom  # FLOPs per env-step

        m = min(len(rewards), len(timesteps))
        rewards = np.asarray(rewards[:m], dtype=float)
        timesteps = np.asarray(timesteps[:m], dtype=float)

        x = timesteps * (flop_per_timestep / scale)
        k = max(1, min(int(smooth_window), len(rewards)))
        y = uniform_filter1d(rewards, size=k)

        xs.append(x)
        ys.append(y)

    if not xs:
        raise ValueError("Fant ingen gyldige serier i batchen.")
    return xs, ys


def plot_batches_flops(batch_ids, labels=None, smooth_window=20, units="TFLOPs", title=None, save_path=None):
    scale = {"GFLOPs":1e9, "TFLOPs":1e12, "PFLOPs":1e15}.get(units, 1e12)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, batch_id in enumerate(batch_ids):
        label = labels[i] if labels and i < len(labels) else f"Batch {batch_id}"
        x_vals, y_vals = _prep_batch_flops(batch_id, smooth_window, scale)

        min_len = min(len(x) for x in x_vals)
        x_vals = [x[:min_len] for x in x_vals]
        y_vals = [y[:min_len] for y in y_vals]

        X = np.stack(x_vals, axis=0)
        Y = np.stack(y_vals, axis=0)

        x_mean = X.mean(axis=0)
        y_mean = Y.mean(axis=0)
        y_std  = Y.std(axis=0)

        ax.plot(x_mean, y_mean, linewidth=2.2, label=label)
        ax.fill_between(x_mean, y_mean - y_std, y_mean + y_std, alpha=0.2)

    ax.set_xlabel(f"Total compute ({units})")
    ax.set_ylabel("Average episode reward")
    ax.set_title(title or "Reward vs Compute for Multiple Batches")
    ax.legend()
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved to {save_path}")
    print("✅ Plotted batches FLOPs comparison.")
    return fig, ax


print("hei")
if __name__ == "__main__":
    # batch_test_flop = "b128a4048aa4498a966b820a5348f501"
    # lora_batch = "233421a8d25c49e2bb8cb66de0c78fad"
    # full_batch = "15a1c237e2a248c68e8ce1df0130977e"

    # compare_flop_between_runs(batch_test_flop, save_path="flop_vs_reward_test.png")
    # plot_compare_batches_flops(lora_batch, full_batch, save_path="compare_flops.png")
    full = "93fa755c357f470db8e6dd1d1cfcadfc"
    rank2 = "f94e4acf586c485b981468f43b73e4d3"
    rank4 = "c660a7afd26641b2b89366176df898cd"
    rank8 = "c33b5aea707c49b3a59d5448e9baea3e"
    rank12 = "80052b9299244b74be9d1ca0c9e3262d"

    batch_ids = [full, rank2, rank4, rank8, rank12]
    labels = ["Full", "LoRA Rank 2", "LoRA Rank 4", "LoRA Rank 8", "LoRA Rank 12"]
    plot_batches_flops(
        batch_ids,
        labels=labels,
        smooth_window=20,
        units="TFLOPs",
        title="Reward vs Compute for Different LoRA Ranks",
        save_path="compare_lora_ranks_flops.png"
    )