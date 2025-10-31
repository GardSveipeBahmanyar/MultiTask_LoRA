from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Optional

import mlflow
from mlflow.tracking import MlflowClient
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Try to inherit project-level MLflow setup if available
try:
    # New layout: train/mlflow_setup.py
    from train import mlflow_setup as _mlsetup  # noqa: F401
except Exception:
    # Fallback: respect env or default to known server; users can override via --tracking-uri
    default_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://158.39.200.135:8885")
    mlflow.set_tracking_uri(default_uri)


def _sanitize(name: str) -> str:
    # Safe for directories: letters, numbers, dash, underscore
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip())
    return safe.strip("-_") or "unnamed"


def _get_children_of_parent(parent_run_id: str, experiment_id: Optional[str] = None, silent: bool = False) -> List[dict]:
    """Return child runs for a given parent run.

    Optimization: Prefer searching within the parent's experiment only, rather than iterating all experiments.
    """
    client = MlflowClient()
    exp_ids: List[str]
    if experiment_id:
        exp_ids = [str(experiment_id)]
    else:
        # Try to infer the parent's experiment id
        try:
            parent_run = client.get_run(parent_run_id)
            exp_ids = [str(parent_run.info.experiment_id)]
            if not silent:
                print(f"Using parent experiment_id={exp_ids[0]} for search.")
        except Exception:
            # Fallback: scan all experiments (slower)
            if not silent:
                print("Could not infer parent experiment; scanning all experiments (slower)...")
            exps = client.search_experiments()
            exp_ids = [e.experiment_id for e in exps]

    all_frames = []
    for exp_id in exp_ids:
        try:
            res = mlflow.search_runs(
                experiment_ids=[exp_id],
                filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}'",
            )
        except Exception:
            continue
        try:
            is_empty = bool(getattr(res, "empty", False))
        except Exception:
            is_empty = True
        if res is not None and not is_empty:
            all_frames.append(res)
    if not all_frames:
        return []
    import pandas as pd

    df_all = pd.concat(all_frames, ignore_index=True)
    # Normalize column names
    if "tags.mlflow.runName" in df_all.columns and "run_name" not in df_all.columns:
        df_all = df_all.rename(columns={"tags.mlflow.runName": "run_name"})
    records = df_all.to_dict(orient="records")
    return records


def _fetch_metric_history(client: MlflowClient, run_id: str, metric: str) -> List[Tuple[int, float]]:
    try:
        hist = client.get_metric_history(run_id, metric)
    except Exception:
        return []
    return [(int(m.step), float(m.value)) for m in hist]


def _write_csv(path: Path, rows: List[Tuple[int, float | None, float | None]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "reward", "success_rate"])
        for step, reward, success in rows:
            writer.writerow([step, "" if reward is None else reward, "" if success is None else success])


def _fetch_both_metrics(run_id: str) -> Tuple[str, List[Tuple[int, float]], List[Tuple[int, float]]]:
    # Use a fresh client per thread to avoid any shared-state issues
    c = MlflowClient()
    reward_hist = _fetch_metric_history(c, run_id, "reward")
    success_hist = _fetch_metric_history(c, run_id, "success_rate")
    return run_id, reward_hist, success_hist


def _get_parent_run_name(parent_run_id: str) -> str:
    try:
        client = MlflowClient()
        r = client.get_run(parent_run_id)
        # Prefer explicit run_name if available, else fallback to tag or ID
        run_name = getattr(r.info, "run_name", None) or r.data.tags.get("mlflow.runName") or parent_run_id
        return _sanitize(str(run_name))
    except Exception:
        return _sanitize(parent_run_id)


def download_batch(parent_run_id: str, outdir: Path, experiment_id: Optional[str] = None, max_workers: int = 8, silent: bool = False) -> None:
    if not silent:
        print(f"Searching for child runs of parent {parent_run_id}...")
    children = _get_children_of_parent(parent_run_id, experiment_id=experiment_id, silent=silent)
    if not children:
        if not silent:
            print(f"No child runs found for parent {parent_run_id}.")
        return
    if not silent:
        print(f"Found {len(children)} child runs. Grouping by run_name...")

    by_name: Dict[str, List[dict]] = {}
    for row in children:
        rn = str(row.get("run_name") or row.get("tags.mlflow.runName") or "")
        if not rn:
            rn = str(row.get("run_id"))
        by_name.setdefault(rn, []).append(row)
    if not silent:
        print(f"Discovered {len(by_name)} run groups.")

    # Use the parent's run name as the top-level folder
    parent_name = _get_parent_run_name(parent_run_id)
    base = outdir / parent_name
    if not silent:
        print(f"Writing CSVs under: {base}")
    for run_name, rows in sorted(by_name.items(), key=lambda x: x[0]):
        group_dir = base / _sanitize(run_name)
        if not silent:
            print(f"Processing {run_name} -> {group_dir} ({len(rows)} runs)")
        # Parallelize metric downloads per group for speed
        run_ids = [str(r.get("run_id") or r.get("info.run_id")) for r in rows]
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_fetch_both_metrics, rid): rid for rid in run_ids}
            for i, fut in enumerate(tqdm(as_completed(futures), total=len(futures), desc=f"fetch {run_name}", unit="run", disable=silent)):
                run_id, reward_hist, success_hist = fut.result()
                # Merge by union of steps
                reward_map = {s: v for s, v in reward_hist}
                success_map = {s: v for s, v in success_hist}
                all_steps = sorted(set(reward_map) | set(success_map))
                merged: List[Tuple[int, float | None, float | None]] = [
                    (s, reward_map.get(s), success_map.get(s)) for s in all_steps
                ]
                out_csv = group_dir / f"{run_id}.csv"
                _write_csv(out_csv, merged)
        if not silent:
            print(f"  wrote {len(run_ids)} CSVs to {group_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download per-run reward and success_rate CSVs for a batch parent run.")
    parser.add_argument("--parent-run-id", required=True, help="MLflow parent (batch) run ID")
    parser.add_argument(
        "--outdir",
        default=None,
        help="Output base directory. If omitted, writes to 'data' next to this script (analysis/data).",
    )
    parser.add_argument("--tracking-uri", default=None, help="Optional MLflow tracking URI to override env/default")
    parser.add_argument("--experiment-id", default=None, help="Optional MLflow experiment ID to restrict the search")
    parser.add_argument("--max-workers", type=int, default=8, help="Max parallel downloads per group (default: 8)")
    parser.add_argument("--silent", action="store_true", help="Suppress console output and progress bars")
    args = parser.parse_args()

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)

    script_dir = Path(__file__).resolve().parent
    if args.outdir is None:
        outdir = script_dir / "data"
    else:
        outdir = Path(args.outdir)
        if not outdir.is_absolute():
            # Interpret relative paths relative to the script directory to avoid nested analysis/analysis when run from analysis/
            outdir = script_dir / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    download_batch(
        args.parent_run_id,
        outdir,
        experiment_id=args.experiment_id,
        max_workers=args.max_workers,
        silent=args.silent,
    )


if __name__ == "__main__":
    main()
