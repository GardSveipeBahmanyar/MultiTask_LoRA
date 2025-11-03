import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import uniform_filter1d
from train.mlflow_setup import get_rewards_and_timesteps_from_batch, get_flop_on_runs_in_batch
import math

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


# def compare_flop_between_runs(batch_id: str, title = "", save_path: str = "flop_vs_reward.png"):
#     """
#     Plot reward vs estimated FLOPs for all runs in a batch.
#     """
#     all_rewards, all_timesteps, _ = get_rewards_and_timesteps_from_batch(batch_id)
#     flop_runs = get_flop_on_runs_in_batch(batch_id)
#     for run in flop_runs:
#         print(run)
    
#     sns.set_style("whitegrid")
#     fig, ax = plt.subplots(figsize=(10, 8))

#     flop_estimates = []

#     colors = sns.color_palette("husl", len(all_rewards))
#     always_use_color = ["rank_2", "rank_4", "rank_8", "rank_12", "full"]
#     for i, flop_data in enumerate(flop_runs):
#         run_name = flop_data.get("run_name", f"Run {i+1}")
#         if run_name in always_use_color:
#             index = always_use_color.index(run_name)
#             colors[i] = sns.color_palette("husl", len(always_use_color))[index]


#     for i, (rewards, timesteps, flop_data) in enumerate(zip(all_rewards, all_timesteps, flop_runs)):
#         run_name = flop_data.get("run_name", f"Run {i+1}")
#         flop_per_update_total = int(flop_data.get('flop_per_update_total', '0'))
#         n_steps = int(flop_data.get('n_steps', '1'))
#         n_envs = int(flop_data.get('n_envs', '1'))

#         flop_per_timestep = flop_per_update_total / (n_steps * n_envs)
#         flops = [int(ts) * flop_per_timestep / 1e12 for ts in timesteps]  
#         flop_estimates.append(flops)

#         smoothed_rewards = uniform_filter1d(rewards, size=20)

#         line, = ax.plot(flops, smoothed_rewards[:len(flops)], color=colors[i], linewidth=1.8, label=run_name)

#         ax.text(flops[-1], smoothed_rewards[min(len(flops), len(smoothed_rewards)) - 1], f" {run_name}", color=colors[i], fontsize=9, va="center")

#     ax.set_xlabel("Total Compute (×10¹² FLOPs)", fontsize=12)
#     ax.set_ylabel("Average Episode Reward", fontsize=12)
#     ax.set_title(f"Compute Efficiency: LoRA Fine-tuning vs Full Fine-tuning for {title}", fontsize=14, weight="bold")

#     ax.legend(title="Run", loc="best", fontsize=9)
#     fig.tight_layout()
#     fig.savefig(save_path, bbox_inches="tight", dpi=300)
#     print("✅ Saved to ", save_path)
#     return fig, ax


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


def compare_flop_between_runs(batch_id: str, title="", save_path: str = "flop_vs_reward.png"):
    """
    Plot reward vs estimated FLOPs for all runs in a batch, with deterministic ordering & colors.
    """
    import numpy as np
    from scipy.ndimage import uniform_filter1d
    import seaborn as sns
    import matplotlib.pyplot as plt

    all_rewards, all_timesteps, _ = get_rewards_and_timesteps_from_batch(batch_id)
    flop_runs = get_flop_on_runs_in_batch(batch_id)

    # Sikkerhet: trim til felles lengde
    n = min(len(all_rewards), len(all_timesteps), len(flop_runs))
    all_rewards, all_timesteps, flop_runs = all_rewards[:n], all_timesteps[:n], flop_runs[:n]

    # Lag records med navn
    records = []
    for rewards, timesteps, flop_data in zip(all_rewards, all_timesteps, flop_runs):
        run_name = flop_data.get("run_name", None)
        if run_name is None:
            # Fallback - men vi vil helst ha run_name
            run_name = flop_data.get("run_id", "unknown")
        records.append((run_name, rewards, timesteps, flop_data))

    # Ønsket sorteringsrekkefølge
    desired = ["rank_2", "rank_4", "rank_8", "rank_12", "full"]
    order = {k: i for i, k in enumerate(desired)}
    # Sorter deterministisk: kjente først i definert rekkefølge, ukjente til slutt alfabetisk
    records.sort(key=lambda r: (order.get(r[0], 10_000), r[0]))

    # Farger: lås farger pr navn
    base_palette = sns.color_palette("husl", max(len(desired), len(records)))
    color_map = {}
    for i, name in enumerate(desired):
        color_map[name] = base_palette[i]
    # Udefinerte navn får påfølgende farger
    next_color_idx = len(desired)
    for name, *_ in records:
        if name not in color_map:
            color_map[name] = base_palette[next_color_idx % len(base_palette)]
            next_color_idx += 1

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(10, 10))

    for run_name, rewards, timesteps, flop_data in records:
        try:
            flop_per_update_total = float(flop_data.get('flop_per_update_total', '0'))
            n_steps = float(flop_data.get('n_steps', '1'))
            n_envs = float(flop_data.get('n_envs', '1'))
            flop_per_timestep = flop_per_update_total / max(n_steps * n_envs, 1.0)
        except Exception:
            flop_per_timestep = 0.0

        # Vectoriser tryggt
        ts = np.asarray(timesteps, dtype=float)
        flops = (ts * flop_per_timestep) / 1e12  # til TFLOPs

        # Smooth med kant-håndtering
        rewards_arr = np.asarray(rewards, dtype=float)
        if rewards_arr.size >= 3:
            smoothed = uniform_filter1d(rewards_arr, size=20, mode="nearest")
        else:
            smoothed = rewards_arr

        L = min(len(flops), len(smoothed))
        if L == 0:
            continue

        line = ax.plot(flops[:L], smoothed[:L], linewidth=1.8, label=run_name, color=color_map.get(run_name))[0]
        ax.text(flops[L-1], smoothed[L-1], f" {run_name}", color=line.get_color(), fontsize=9, va="center")

    ax.set_xlabel("Total Compute (×10¹² FLOPs)", fontsize=12)
    ax.set_ylabel("Average Episode Reward", fontsize=12)
    title_prefix = "Compute Efficiency"
    if title:
        ax.set_title(f"{title_prefix}: LoRA Fine-tuning vs Full Fine-tuning for {title}", fontsize=14, weight="bold")
    else:
        ax.set_title(f"{title_prefix}: LoRA Fine-tuning vs Full Fine-tuning", fontsize=14, weight="bold")

    # Unngå duplikat-etiketter
    handles, labels = ax.get_legend_handles_labels()
    by_name = dict(zip(labels, handles))
    ax.legend(by_name.values(), by_name.keys(), title="Run", loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    print("✅ Saved to", save_path)
    return fig, ax

def compare_flop_grid(
    batches,                      # liste av (batch_id, tittel)
    units="TFLOPs",
    smooth_window=20,
    ncols=2,
    desired_order=("rank_2","rank_4","rank_8","rank_12","full"),
    sharey=False,
    suptitle="Compute Efficiency Across Tasks",
    save_path=None,
):
    """
    Tegner flere 'compute vs reward'-plott i ett subplot-grid.

    batches: liste av (batch_id, title)
    units:   "GFLOPs" | "TFLOPs" | "PFLOPs"
    ncols:   antall kolonner i grid (rader beregnes automatisk)
    sharey:  om y-akse skal deles mellom subplots
    """

    scale = {"GFLOPs":1e9, "TFLOPs":1e12, "PFLOPs":1e15}[units]
    desired_order = list(desired_order)
    order_idx = {name: i for i, name in enumerate(desired_order)}

    # --- Første pass: samle alle run-navn på tvers av batcher for en global fargekart ---
    all_run_names = []
    per_batch_data = []  # holder på (title, records) for andre pass
    for batch_id, title in batches:
        rewards_list, timesteps_list, _ = get_rewards_and_timesteps_from_batch(batch_id)
        flop_runs = get_flop_on_runs_in_batch(batch_id)
        n = min(len(rewards_list), len(timesteps_list), len(flop_runs))
        records = []
        for rewards, timesteps, flop_data in zip(rewards_list[:n], timesteps_list[:n], flop_runs[:n]):
            run_name = flop_data.get("run_name") or flop_data.get("run_id") or "unknown"
            records.append((run_name, rewards, timesteps, flop_data))
            all_run_names.append(run_name)
        per_batch_data.append((title, records))

    # Stabil global fargekart: ønsket rekkefølge først, ukjente etterpå alfabetisk
    unique_names = []
    # legg inn kjente i ønsket rekkefølge hvis de faktisk finnes
    for name in desired_order:
        if name in all_run_names and name not in unique_names:
            unique_names.append(name)
    # legg inn resten alfabetisk
    for name in sorted(set(all_run_names)):
        if name not in unique_names:
            unique_names.append(name)

    base_palette = sns.color_palette("husl", max(5, len(unique_names)))
    color_map = {name: base_palette[i % len(base_palette)] for i, name in enumerate(unique_names)}

    # --- Opprett subplot-grid ---
    nplots = len(batches)
    nrows = math.ceil(nplots / ncols)
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(10*ncols, 10*nrows), sharey=sharey)
    if isinstance(axes, np.ndarray):
        axes = axes.ravel()
    else:
        axes = [axes]

    legend_handles_labels = None

    for idx, ((title), records) in enumerate(per_batch_data):
        ax = axes[idx]

        # sorter records etter ønsket rekkefølge (ukjente sist alfabetisk)
        records.sort(key=lambda r: (order_idx.get(r[0], 10_000), r[0]))

        for run_name, rewards, timesteps, flop_data in records:
            # FLOPs per timestep
            flop_total = float(flop_data.get("flop_per_update_total", 0.0))
            n_steps    = float(flop_data.get("n_steps", 1.0))
            n_envs     = float(flop_data.get("n_envs", 1.0))
            denom = max(n_steps * n_envs, 1.0)
            flop_per_timestep = flop_total / denom

            ts = np.asarray(timesteps, dtype=float)
            x_flops = (ts * flop_per_timestep) / scale  # skaler til valgt enhet
            print(ts[-1])
            r = np.asarray(rewards, dtype=float)
            if r.size >= 3 and smooth_window > 1:
                r_smooth = uniform_filter1d(r, size=smooth_window, mode="nearest")
            else:
                r_smooth = r

            L = min(x_flops.size, r_smooth.size)
            if L == 0:
                continue

            line, = ax.plot(x_flops[:L], r_smooth[:L], linewidth=1.8, label=run_name, color=color_map[run_name])
            # label ved enden
            ax.text(x_flops[L-1], r_smooth[L-1], f" {run_name}", color=line.get_color(), fontsize=8, va="center")

        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_xlabel(f"Total Compute ({units})")
        if sharey or idx % ncols == 0:
            ax.set_ylabel("Average Episode Reward")

        # hent legend fra første ikke-tomme akse for en felles legend
        if legend_handles_labels is None:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                # fjern duplikater
                by_name = dict(zip(labels, handles))
                legend_handles_labels = (list(by_name.values()), list(by_name.keys()))

    # Fjern overskytende akser hvis grid > antall plott
    for j in range(nplots, len(axes)):
        fig.delaxes(axes[j])

    if suptitle:
        fig.suptitle(suptitle, fontsize=16, weight="bold")

    # Felles legend nederst (hvis vi faktisk har noe)
    if legend_handles_labels is not None:
        handles, labels = legend_handles_labels
        fig.legend(handles, labels, title="Run", loc="lower center", ncol=min(len(handles), 5), fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))  # gi plass til legend
    else:
        fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        print("✅ Saved to", save_path)

    return fig, axes


if __name__ == "__main__":
    # batch_test_flop = "b128a4048aa4498a966b820a5348f501"
    # lora_batch = "233421a8d25c49e2bb8cb66de0c78fad"
    # full_batch = "15a1c237e2a248c68e8ce1df0130977e"

    # compare_flop_between_runs(batch_test_flop, save_path="flop_vs_reward_test.png")
    # plot_compare_batches_flops(lora_batch, full_batch, save_path="compare_flops.png")
    # full = "93fa755c357f470db8e6dd1d1cfcadfc"
    # rank2 = "f94e4acf586c485b981468f43b73e4d3"
    # rank4 = "c660a7afd26641b2b89366176df898cd"
    # rank8 = "c33b5aea707c49b3a59d5448e9baea3e"
    # rank12 = "80052b9299244b74be9d1ca0c9e3262d"

    # batch_ids = [full, rank2, rank4, rank8, rank12]
    # labels = ["Full", "LoRA Rank 2", "LoRA Rank 4", "LoRA Rank 8", "LoRA Rank 12"]
    # plot_batches_flops(
    #     batch_ids,
    #     labels=labels,
    #     smooth_window=20,
    #     units="TFLOPs",
    #     title="Reward vs Compute for Different LoRA Ranks",
    #     save_path="compare_lora_ranks_flops.png"
    # )

    basket_ball = "b53f34ccb3ee463c811ba22d6b35251d"
    button_press_wall = "291745615fc1408dadd373c56a34a84f"
    drawer_open = "a8f0a8a26899435ca4780bba8020325b"
    hammer = "0936c2ba1d4b457484e74ab3ef1e94b1"
    peg_unplug_side = "f2d9f82f650547b79d4fbe2f7ae64a15"
    window_open = "8f9a7c48dc294c0d80b18267691d6f8a"

    # compare_flop_between_runs(basket_ball, title="Basket Ball", save_path="flop_vs_reward_basket_ball.png")
    # compare_flop_between_runs(button_press_wall, title="Button Press Wall", save_path="flop_vs_reward_button_press_wall.png")
    # compare_flop_between_runs(drawer_open, title="Drawer Open", save_path="flop_vs_reward_drawer_open.png")
    # compare_flop_between_runs(hammer, title="Hammer", save_path="flop_vs_reward_hammer.png")
    # compare_flop_between_runs(peg_unplug_side, title="Peg Unplug Side", save_path="flop_vs_reward_peg_unplug_side.png")
    # compare_flop_between_runs(window_open, title="Window Open", save_path="flop_vs_reward_window_open.png")

    # compare_flop_grid(
    #     batches=[
    #         (basket_ball, "Basket Ball"),
    #         (button_press_wall, "Button Press Wall"),
    #         (drawer_open, "Drawer Open"),
    #         (hammer, "Hammer"),
    #         (peg_unplug_side, "Peg Unplug Side"),
    #         (window_open, "Window Open"),
    #     ],
    #     units="TFLOPs",
    #     smooth_window=20,
    #     ncols=2,
    #     sharey=True,
    #     suptitle="Compute Efficiency",
    #     save_path="flop_vs_reward_grid.png"
    # )

    basket_ball2 = "9797737bae4a4016ab3a92a874fb4003"
    button_press_wall2 = "f77620834a27400789f1522b155bb411"
    drawer_open2 = "6f90456e5ff44ee8946b20b5d1cbb392"
    hammer2 = "cb140cfb0bce4fab952a71e96cf07c19"
    peg_unplug_side2 = "e18164197ea24fd193ccd6f9d2cc27a5"
    window_open2 = "8f9a7c48dc294c0d80b18267691d6f8a"

    
    # compare_flop_between_runs(basket_ball2, title="Basket Ball", save_path="flop_vs_reward_basket_ball2.png")
    # compare_flop_between_runs(button_press_wall2, title="Button Press Wall", save_path="flop_vs_reward_button_press_wall2.png")
    # compare_flop_between_runs(drawer_open2, title="Drawer Open", save_path="flop_vs_reward_drawer_open2.png")
    # compare_flop_between_runs(hammer2, title="Hammer", save_path="flop_vs_reward_hammer2.png")
    # compare_flop_between_runs(peg_unplug_side2, title="Peg Unplug Side", save_path="flop_vs_reward_peg_unplug_side2.png")
    # compare_flop_between_runs(window_open2, title="Window Open", save_path="flop_vs_reward_window_open2.png")


    compare_flop_grid(
        batches=[
            (basket_ball2, "Basket Ball"),
            (button_press_wall2, "Button Press Wall"),
            (drawer_open2, "Drawer Open"),
            (hammer2, "Hammer"),
            (peg_unplug_side2, "Peg Unplug Side"),
            (window_open2, "Window Open"),
        ],
        units="TFLOPs",
        smooth_window=20,
        ncols=2,
        sharey=True,
        suptitle="Compute Efficiency (Run 2)",
        save_path="flop_vs_reward_grid_run2.png"
    )