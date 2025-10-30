import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import uniform_filter1d
from train.mlflow_setup import get_rewards_and_timesteps_from_batch, get_flop_on_runs_in_batch

def plot_flops_endlabels(
    label_to_batch: dict,
    smooth_window: int = 20,
    units: str = "TFLOPs",
    title: str = "Compute Efficiency: LoRA Fine-tuning vs Full Fine-tuning",
    save_path: str | None = None,
    show_faint_runs: bool = False,      # tegn svake enkeltruns i tillegg til mean
    annotate_last_n: int = 1            # end-label på mean (1) eller fler siste punkter
):
    """
    Eksempel:
    label_to_batch = {
        "lora_full": "batch_full",
        "rank_2":    "batch_r2",
        "rank_4":    "batch_r4",
        "rank_8":    "batch_r8",
        "rank_12":   "batch_r12",
    }
    """
    scale = {"GFLOPs":1e9, "TFLOPs":1e12, "PFLOPs":1e15}.get(units, 1e12)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 8))

    # Farger som holder seg stabile på tvers av kall
    palette = sns.color_palette("husl", len(label_to_batch))
    colors = {lbl: palette[i] for i, lbl in enumerate(label_to_batch.keys())}

    x_max_seen = 0.0
    y_min_seen, y_max_seen = float("inf"), float("-inf")

    for lbl, batch_id in label_to_batch.items():
        # Hent alle runs i batch
        x_runs, y_runs = _prep_batch_flops(batch_id, smooth_window, scale)  # lister av np-arrays

        # Klipp til felles lengde (unngå nan i stack)
        min_len = min(len(x) for x in x_runs)
        X = np.stack([x[:min_len] for x in x_runs], axis=0)
        Y = np.stack([y[:min_len] for y in y_runs], axis=0)

        # Mean-kurve
        x_mean = X.mean(axis=0)
        y_mean = Y.mean(axis=0)

        # (Valgfritt) tegn hver run svakt under mean
        if show_faint_runs:
            for xr, yr in zip(X, Y):
                ax.plot(xr, yr, linewidth=1.0, alpha=0.25, color=colors[lbl])

        # Tegn mean-kurven
        ax.plot(x_mean, y_mean, linewidth=2.2, color=colors[lbl], label=lbl)

        # End-label tett ved høyre kant
        k = max(1, int(annotate_last_n))
        x_last = x_mean[-k:].mean()
        y_last = y_mean[-k:].mean()
        ax.text(
            x_last, y_last, f" {lbl}",
            color=colors[lbl], fontsize=10, va="center"
        )

        # Track aksegrenser
        x_max_seen = max(x_max_seen, float(x_mean[-1]))
        y_min_seen = min(y_min_seen, float(y_mean.min()))
        y_max_seen = max(y_max_seen, float(y_mean.max()))

    # Litt luft til høyre for end-labels
    ax.set_xlim(left=0, right=x_max_seen * 1.05 if x_max_seen > 0 else None)
    # Litt luft oppe/nede
    y_pad = 0.05 * (y_max_seen - y_min_seen) if np.isfinite(y_min_seen) else 0
    if np.isfinite(y_min_seen) and np.isfinite(y_max_seen):
        ax.set_ylim(y_min_seen - y_pad, y_max_seen + y_pad)

    ax.set_xlabel("Total Compute (x10^12 FLOPs)", fontsize=12)
    ax.set_ylabel("Average Episode Reward", fontsize=12)
    ax.set_title(title, fontsize=14, weight="bold")

    # Legend er ofte overflødig med end-labels; slå den av/på slik du vil:
    # ax.legend(title="Run", loc="best", fontsize=9)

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

    run_names, xs, ys = [], [], []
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
        run_names.append(flop_data.get("run_name", "unknown"))

    if not xs:
        raise ValueError("Fant ingen gyldige serier i batchen.")
    return run_names, xs, ys

def plot_flops_for_runs_in_batch(
    batch_id: str,
    smooth_window: int = 20,
    units: str = "TFLOPs",
    title: str | None = None,
    save_path: str | None = None
):
    """
    Tegn FLOPs vs Reward for alle runs i en batch.
    """
    scale = {"GFLOPs":1e9, "TFLOPs":1e12, "PFLOPs":1e15}.get(units, 1e12)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))

    run_names, x_runs, y_runs = _prep_batch_flops(batch_id, smooth_window, scale)  # lister av np-arrays

    for run_name, (x, y) in zip(run_names, zip(x_runs, y_runs)):
        ax.plot(x, y, label=run_name)
        k = 1 
        x_last = x[-k:].mean()
        y_last = y[-k:].mean()
        ax.text(
            x_last, y_last, f" {run_name}",
            fontsize=9, va="center"
        )

    ax.set_xlabel(f"Total Compute ({units})", fontsize=12)
    ax.set_ylabel("Episode Reward", fontsize=12)
    if title:
        ax.set_title(title, fontsize=14, weight="bold")
    ax.legend(title="Run", loc="best", fontsize=9)


    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved to {save_path}")
    return fig, ax 


def plot_flops_subplots_for_batches(
    batches: dict[str, str],      # {"Full": batch_id, "LoRA r=2": batch_id, ...}
    smooth_window: int = 20,
    units: str = "TFLOPs",
    title: str | None = "FLOPs vs Reward — All Batches",
    save_path: str | None = None
):
    """
    Makes one big figure with subplots — one subplot per batch.
    """
    scale = {"GFLOPs":1e9, "TFLOPs":1e12, "PFLOPs":1e15}.get(units, 1e12)
    sns.set_style("whitegrid")

    n_batches = len(batches)
    n_cols = 2
    n_rows = int(np.ceil(n_batches / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 6 * n_rows), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)  # Flatten even if 1 row

    for i, (batch_label, batch_id) in enumerate(batches.items()):
        ax = axes[i]
        try:
            run_names, x_runs, y_runs = _prep_batch_flops(batch_id, smooth_window, scale)
        except Exception as e:
            print(f"⚠️ Skipping {batch_label}: {e}")
            continue

        #sort based on run_names
        sorted_indices = np.argsort(run_names)
        run_names = [run_names[i] for i in sorted_indices]
        x_runs = [x_runs[i] for i in sorted_indices]
        y_runs = [y_runs[i] for i in sorted_indices]

        for run_name, (x, y) in zip(run_names, zip(x_runs, y_runs)):
            ax.plot(x, y, label=run_name, alpha=0.9)
        
        ax.set_title(batch_label, fontsize=13, weight="bold")
        ax.set_xlabel(f"Total Compute ({units})")
        ax.set_ylabel("Episode Reward")
        ax.legend(fontsize=8, loc="best")

    # Remove unused subplots if any
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    if title:
        fig.suptitle(title, fontsize=16, weight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"✅ Saved figure to {save_path}")

    return fig, axes

def test1():
    full = "93fa755c357f470db8e6dd1d1cfcadfc"
    rank2 = "f94e4acf586c485b981468f43b73e4d3"
    rank4 = "c660a7afd26641b2b89366176df898cd"
    rank8 = "c33b5aea707c49b3a59d5448e9baea3e"
    rank12 = "80052b9299244b74be9d1ca0c9e3262d"

    # plot_flops_for_runs_in_batch(batch_id=rank12, save_path="test_rank12.png", title="LoRA Rank 12 Fine-tuning FLOPs vs Reward")
    # plot_flops_for_runs_in_batch(batch_id=full, save_path="test_full.png", title="Full Fine-tuning FLOPs vs Reward")
    # plot_flops_for_runs_in_batch(batch_id=rank2, save_path="test_rank2.png", title="LoRA Rank 2 Fine-tuning FLOPs vs Reward")
    # plot_flops_for_runs_in_batch(batch_id=rank4, save_path="test_rank4.png", title="LoRA Rank 4 Fine-tuning FLOPs vs Reward")
    # plot_flops_for_runs_in_batch(batch_id=rank8, save_path="test_rank8.png", title="LoRA Rank 8 Fine-tuning FLOPs vs Reward")
    # batches = {
    #     "Full Fine-tuning": "93fa755c357f470db8e6dd1d1cfcadfc",
    #     "LoRA Rank 2": "f94e4acf586c485b981468f43b73e4d3",
    #     "LoRA Rank 4": "c660a7afd26641b2b89366176df898cd",
    #     "LoRA Rank 8": "c33b5aea707c49b3a59d5448e9baea3e",
    #     "LoRA Rank 12": "80052b9299244b74be9d1ca0c9e3262d",
    # }

    # plot_flops_subplots_for_batches(
    #     batches=batches,
    #     smooth_window=20,
    #     units="TFLOPs",
    #     title="FLOPs vs Reward per Batch (Full vs LoRA ranks)",
    #     save_path="flops_vs_reward_subplots.png"
    # )



    # label_to_batch = {
    #     "lora_full": full,
    #     "rank_2":    rank2,
    #     "rank_4":    rank4,
    #     "rank_8":    rank8,
    #     "rank_12":   rank12,
    # }
    # plot_flops_endlabels(label_to_batch=label_to_batch, save_path="test", show_faint_runs=True)
    return



#----------------------------------------------------------------------------------------------------------------------------------




def prep_batch_flops(batch_id, label, smooth_window, scale):
    """Returnerer lister av (x=FLOPs, y=smoothet reward) per run, uten interpolering."""
    all_rewards, all_timesteps, _ = get_rewards_and_timesteps_from_batch(batch_id)
    flop_runs = get_flop_on_runs_in_batch(batch_id)
    n = min(len(all_rewards), len(all_timesteps), len(flop_runs))
    if n == 0:
        raise ValueError("Batch ser tom ut.")

    run_names, labels, xs, ys = [], [], [], []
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

        run_names.append(flop_data.get("run_name", "unknown"))
        x = timesteps * (flop_per_timestep / scale)
        k = max(1, min(int(smooth_window), len(rewards)))
        y = uniform_filter1d(rewards, size=k)
        xs.append(x)
        ys.append(y)
        labels.append(label)

    sorted_indices = np.argsort(run_names)
    run_names = [run_names[i] for i in sorted_indices]
    labels = [labels[i] for i in sorted_indices]
    xs = [xs[i] for i in sorted_indices]
    ys = [ys[i] for i in sorted_indices]

    return run_names, labels, xs, ys


def make_data(batch_ids: dict[str, str]):
    run_name_data = {}
    for labels, batch_id in batch_ids.items():
        run_names, labels, x_runs, y_runs = prep_batch_flops(batch_id, labels, smooth_window=20, scale=1e12)
        for run_name, label, x, y in zip(run_names, labels, x_runs, y_runs):
            data = run_name_data.get(run_name, {"x": [], "y": [], "labels": []})
            data["x"].append(x)
            data["y"].append(y)
            data["labels"].append(label)
            run_name_data[run_name] = data

    return run_name_data


def plot_one_batch_from_data(data, run_name):
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    run_data = data.get(run_name)
    if not run_data:
        print(f"No data found for run: {run_name}")
        return fig, ax

    for x, y, label in zip(run_data["x"], run_data["y"], run_data["labels"]):
        ax.plot(x, y, label=label)

    ax.set_xlabel("Total Compute (TFLOPs)", fontsize=12)
    ax.set_ylabel("Episode Reward", fontsize=12)
    ax.set_title(f"FLOPs vs Reward for Run: {run_name}", fontsize=14, weight="bold")
    ax.legend(title="Batch", loc="best", fontsize=9)

    fig.tight_layout()
    return fig, ax

def test2():
    full = "93fa755c357f470db8e6dd1d1cfcadfc"
    rank2 = "f94e4acf586c485b981468f43b73e4d3"
    rank4 = "c660a7afd26641b2b89366176df898cd"
    rank8 = "c33b5aea707c49b3a59d5448e9baea3e"
    rank12 = "80052b9299244b74be9d1ca0c9e3262d"

    batches = {
        "Full Fine-tuning": full,
        "LoRA Rank 2": rank2,
        "LoRA Rank 4": rank4,
        "LoRA Rank 8": rank8,
        "LoRA Rank 12": rank12,
    }
    data = make_data(batches)
    for data_key in data.keys():
        fig, ax = plot_one_batch_from_data(data, data_key)
        fig.savefig(f"flops_vs_reward_{data_key}.png", bbox_inches="tight", dpi=300)
        print(f"✅ Saved figure for {data_key} to flops_vs_reward_{data_key}.png")
        
    

test2()