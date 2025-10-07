"""Plot reward vs timesteps across multiple MLflow runs.

Usage examples:

# Plot all runs in the current experiment (derived from git branch name)
uv run plot_runs.py

# Explicit experiment name and save figure
uv run plot_runs.py --experiment my-experiment --output rewards.png

# Only specific run IDs
uv run plot_runs.py --runs 123abc 456def 789ghi

# Filter by substring in run_name
uv run plot_runs.py --name-contains wd-0.01 wd-0.1

The script downloads metric histories ("reward"). If reward is not found it
optionally falls back to eval/success_rate if --fallback-success is passed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import os
from typing import Iterable

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import Experiment, Run  # type: ignore
import numpy as np

try:
    import matplotlib.pyplot as plt  # type: ignore
except ImportError as exc:  # pragma: no cover
    print("matplotlib is required. Install with: pip install matplotlib", file=sys.stderr)
    raise

try:
    from git import Repo  # type: ignore
except Exception:  # pragma: no cover - fallback when git missing
    Repo = None  # type: ignore


def iter_runs(client: MlflowClient, experiment_id: str) -> Iterable[Run]:
    page_token: str | None = None
    while True:
        page = client.search_runs(
            experiment_ids=[experiment_id],
            max_results=500,
            page_token=page_token,
            order_by=["attributes.start_time ASC"],
        )
        for run in page:
            yield run
        page_token = page.token  # type: ignore[attr-defined]
        if not page_token:
            break


def _resolve_tracking_uri(cli_uri: str | None) -> str | None:
    # Priority: CLI arg > env var > mlflow_setup.MLFLOW_URI (if importable) > None
    if cli_uri:
        return cli_uri
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    try:  # Attempt to import project-defined URI
        from mlflow_setup import MLFLOW_URI  # type: ignore

        return MLFLOW_URI
    except Exception:  # pragma: no cover
        return None


def _list_experiments(client: MlflowClient) -> None:
    exps = client.search_experiments()
    if not exps:
        print("No experiments found on tracking server.")
        return
    print("Available experiments:")
    for e in sorted(exps, key=lambda x: x.name.lower()):
        print(f"  - {e.name} (id={e.experiment_id})")


def _find_experiment_by_name(client: MlflowClient, name: str) -> Experiment | None:
    # Exact first
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp
    # Case-insensitive / partial fallback
    lowered = name.lower()
    matches = [e for e in client.search_experiments() if e.name.lower() == lowered]
    if matches:
        return matches[0]
    contains = [e for e in client.search_experiments() if lowered in e.name.lower()]
    return contains[0] if contains else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot reward vs timesteps for MLflow runs.")
    parser.add_argument("--experiment", help="Experiment name (defaults to current git branch or 'default')")
    parser.add_argument(
        "--runs",
        nargs="*",
        help="Explicit run IDs to include (skip experiment scan).",
    )
    parser.add_argument(
        "--name-contains",
        nargs="*",
        default=None,
        help="Substring filters applied to run_name (case-insensitive).",
    )
    parser.add_argument(
        "--metric",
        default="reward",
        help="Primary metric name (default: reward)",
    )
    parser.add_argument(
        "--fallback-success",
        action="store_true",
        help="If primary metric missing, use eval/success_rate if available.",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the plot (PNG). If omitted, shows interactively.",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=0,
        help="Moving average window for smoothing (0 = no smoothing).",
    )
    parser.add_argument(
        "--ylog",
        action="store_true",
        help="Use log scale for y-axis.",
    )
    parser.add_argument(
        "--mark-success",
        action="store_true",
        help="Mark the first timestep a run reaches the success threshold (default threshold >0).",
    )
    parser.add_argument(
        "--success-metric",
        default="eval/success_rate",
        help="Metric name to detect first success (default: eval/success_rate).",
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=0.0,
        help="Threshold considered a success (default: > 0.0).",
    )
    parser.add_argument(
        "--tracking-uri",
        help="MLflow tracking URI (overrides env & project default).",
    )
    parser.add_argument(
        "--list-experiments",
        action="store_true",
        help="List experiments on the tracking server and exit.",
    )
    args = parser.parse_args()

    tracking_uri = _resolve_tracking_uri(args.tracking_uri)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        print("[warn] No tracking URI resolved; using MLflow default (local store).", file=sys.stderr)

    client = MlflowClient()

    if args.list_experiments:
        _list_experiments(client)
        return

    if args.runs:
        run_ids = args.runs
        runs = [client.get_run(rid) for rid in run_ids]
    else:
        # Determine experiment
        exp_name = args.experiment
        if not exp_name:
            if Repo is not None:
                try:
                    exp_name = Repo(Path(".")).active_branch.name
                except Exception:
                    exp_name = "default"
            else:
                exp_name = "default"
        experiment = _find_experiment_by_name(client, exp_name)
        if experiment is None:
            print(f"Experiment '{exp_name}' not found on tracking server '{tracking_uri}'.", file=sys.stderr)
            _list_experiments(client)
            sys.exit(1)
        print(f"Using experiment: {experiment.name} (id={experiment.experiment_id})")
        runs = list(iter_runs(client, experiment.experiment_id))

    name_filters = [s.lower() for s in (args.name_contains or [])]

    def include_run(r: Run) -> bool:
        if not name_filters:
            return True
        rn = (r.info.run_name or "").lower()
        return any(sub in rn for sub in name_filters)

    selected = [r for r in runs if include_run(r)]
    if not selected:
        print("No runs match criteria.", file=sys.stderr)
        sys.exit(1)

    metric_name = args.metric
    fallback_name = "eval/success_rate"

    plt.figure(figsize=(10, 6))

    def smooth(arr: np.ndarray, window: int) -> np.ndarray:
        if window <= 1 or arr.size < window:
            return arr
        kernel = np.ones(window) / window
        return np.convolve(arr, kernel, mode="valid")

    legend_entries = []
    added_success_legend = False
    for run in selected:
        rid = run.info.run_id
        rname = run.info.run_name or rid
        history = client.get_metric_history(rid, metric_name)
        if not history and args.fallback_success:
            history = client.get_metric_history(rid, fallback_name)
            if history:
                metric_name = fallback_name  # Show actual metric used if mixed
        if not history:
            continue
        steps = np.array([m.step for m in history], dtype=float)
        values = np.array([m.value for m in history], dtype=float)
        if args.smooth > 0:
            values = smooth(values, args.smooth)
            # Align steps (centered trailing)
            steps = steps[-values.size :]
        plt.plot(steps, values, label=rname)
        legend_entries.append(rname)

        # Success marking
        if args.mark_success:
            success_hist = client.get_metric_history(rid, args.success_metric)
            if success_hist:
                # Find first success point meeting threshold condition (> threshold if threshold == 0 else >=)
                if args.success_threshold == 0.0:
                    chosen = next((m for m in success_hist if m.value > 0.0), None)
                else:
                    chosen = next((m for m in success_hist if m.value >= args.success_threshold), None)
                if chosen is not None:
                    success_step = float(chosen.step)
                    # Determine y value at or before success_step
                    # Use original (post-smoothing) arrays
                    # If success_step not in steps, pick last <= success_step
                    idx_candidates = np.where(steps <= success_step)[0]
                    if idx_candidates.size == 0:
                        continue
                    idx = idx_candidates[-1]
                    success_y = float(values[idx])
                    label = None if added_success_legend else "first success"
                    plt.scatter([success_step], [success_y], marker="*", s=140, edgecolors="black", linewidths=0.6, zorder=5, label=label, color="gold")
                    added_success_legend = True
                    # Optional annotation (small offset)
                    plt.annotate(
                        rname,
                        (success_step, success_y),
                        textcoords="offset points",
                        xytext=(4, 4),
                        fontsize=7,
                        color="goldenrod",
                    )

    if not legend_entries:
        print("No metrics found to plot.", file=sys.stderr)
        sys.exit(1)

    plt.title(f"{metric_name} vs timesteps ({len(legend_entries)} runs)")
    plt.xlabel("Timesteps")
    plt.ylabel(metric_name)
    if args.ylog:
        plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.output, dpi=150)
        print(f"Saved plot to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":  # pragma: no cover
    main()
