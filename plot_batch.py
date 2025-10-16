from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Optional

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative as qual

# Ensure tracking URI/experiment setup side effects are applied (URI from mlflow_setup)
try:
    import mlflow_setup  # noqa: F401
except Exception:
    pass


def _group_runs_by_mt1_and_name(df) -> Dict[str, Dict[str, List[str]]]:
    """Group run_ids by (mt1_name, run_name).

    Returns a mapping: mt1_name -> { run_name -> [run_id, ...] }
    """
    groups: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for _, row in df.iterrows():
        run_id = row["run_id"]
        run_name = row["run_name"] if "run_name" in row else row["tags.mlflow.runName"]
        # training.mt1_name may be logged as a param; try both flattened keys
        mt1 = (
            row.get("params.training.mt1_name")
            or row.get("params.mt1_name")
        )
        # Skip runs that don't have an MT1 param (e.g., top-level batch parent run)
        if not mt1:
            continue
        groups[str(mt1)][str(run_name)].append(str(run_id))
    return groups


def _fetch_metric_histories(client: MlflowClient, run_ids: Iterable[str], metric: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    series: List[Tuple[np.ndarray, np.ndarray]] = []
    for rid in run_ids:
        hist = client.get_metric_history(rid, metric)
        if not hist:
            continue
        steps = np.array([m.step for m in hist], dtype=np.int64)
        values = np.array([float(m.value) for m in hist], dtype=np.float64)
        series.append((steps, values))
    return series


def _aggregate_by_step(series: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align independently sampled step/value series and compute mean and 95% CI.

    Returns (steps, mean, ci95) with steps sorted ascending, where ci95 = 1.96*std/sqrt(n).
    """
    if not series:
        return np.array([]), np.array([]), np.array([])
    # Collect union of steps
    all_steps = sorted({int(s) for steps, _ in series for s in steps.tolist()})
    step_index = {s: i for i, s in enumerate(all_steps)}
    accum = [[] for _ in all_steps]
    for steps, values in series:
        m = {int(s): float(v) for s, v in zip(steps.tolist(), values.tolist())}
        for s, idx in step_index.items():
            if s in m:
                accum[idx].append(m[s])
    means = np.array([np.mean(vs) if vs else np.nan for vs in accum], dtype=np.float64)
    counts = np.array([len(vs) for vs in accum], dtype=np.int64)
    stds = np.array([np.std(vs, ddof=0) if vs else np.nan for vs in accum], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci95 = 1.96 * stds / np.sqrt(np.maximum(counts, 1))
    steps_arr = np.array(all_steps, dtype=np.int64)
    return steps_arr, means, ci95


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 6:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"
    # Fallback to black transparent
    return f"rgba(0,0,0,{alpha})"


def _plot_mt1(mt1_name: str, grouped: Dict[str, List[Tuple[np.ndarray, np.ndarray]]], with_ci: bool) -> go.Figure:
    fig = go.Figure()
    palette = qual.Plotly
    band_indices: List[int] = []
    for idx, (run_name, series) in enumerate(sorted(grouped.items(), key=lambda x: x[0])):
        steps, mean, ci95 = _aggregate_by_step(series)
        if steps.size == 0:
            continue
        color = palette[idx % len(palette)]
        rgba = _hex_to_rgba(color, 0.15)
        legend_group = run_name
        # Mean trace
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=mean,
                mode="lines",
                name=run_name,
                line=dict(width=2, color=color),
                legendgroup=legend_group,
            )
        )
        # CI band
        if with_ci and np.isfinite(ci95).any():
            upper = mean + ci95
            lower = mean - ci95
            band = go.Scatter(
                x=np.concatenate([steps, steps[::-1]]),
                y=np.concatenate([upper, lower[::-1]]),
                fill="toself",
                fillcolor=rgba,
                line=dict(color=rgba),
                hoverinfo="skip",
                name=f"{run_name} 95% CI",
                showlegend=False,
                legendgroup=legend_group,
            )
            fig.add_trace(band)
            band_indices.append(len(fig.data) - 1)
    # Add controls to toggle CI bands
    if band_indices:
        n_traces = len(fig.data)
        visible_all = [True] * n_traces
        visible_hide_bands = [i not in band_indices for i in range(n_traces)]
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    x=1.0,
                    xanchor="right",
                    y=1.2,
                    buttons=[
                        dict(
                            label="Hide CI",
                            method="update",
                            args=[{"visible": visible_hide_bands}],
                        ),
                        dict(
                            label="Show CI",
                            method="update",
                            args=[{"visible": visible_all}],
                        ),
                    ],
                )
            ]
        )
    fig.update_layout(
        title=f"MT1: {mt1_name}",
        xaxis_title="timesteps",
        yaxis_title="reward",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2, groupclick="togglegroup"),
        margin=dict(l=40, r=20, t=40, b=60),
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot aggregated reward vs timesteps for a batch MLflow experiment.")
    parser.add_argument("--experiment-id", required=True, help="MLflow experiment ID to query")
    parser.add_argument("--metric", default="reward", help="Metric name to aggregate (default: reward)")
    parser.add_argument("--mt1", default=None, help="Optional MT1 task name to filter (e.g., drawer-open-v3)")
    parser.add_argument("--with-ci", action="store_true", help="Include 95% confidence interval bands")
    parser.add_argument("--outdir", default="plots", help="Output directory for HTML files (default: plots)")
    parser.add_argument("--upload", action="store_true", help="Upload plots to MLflow")
    parser.add_argument(
        "--parent-run-id",
        default=None,
        help=(
            "Optional MLflow parent run ID to which plots will be uploaded as artifacts. "
            "If not provided, the script will attempt to infer a single parent from child runs."
        ),
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Query runs
    df = mlflow.search_runs(experiment_ids=[args.experiment_id])
    if df.empty:
        print(f"No runs found in experiment {args.experiment_id}")
        return

    # Normalize column names for convenience
    if "tags.mlflow.runName" in df.columns and "run_name" not in df.columns:
        df = df.rename(columns={"tags.mlflow.runName": "run_name"})

    # Only consider child runs that actually correspond to MT1 trainings
    groups = _group_runs_by_mt1_and_name(df)
    client = MlflowClient()

    # Filter MT1s
    mt1_keys = [args.mt1] if args.mt1 else sorted(groups.keys())
    if args.mt1 and args.mt1 not in groups:
        print(f"No runs for mt1={args.mt1} in experiment {args.experiment_id}")
        return

    written_files: List[Path] = []
    for mt1 in mt1_keys:
        # Map run_name -> list of (steps, values)
        series_map: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
        for run_name, run_ids in groups[mt1].items():
            series_map[run_name] = _fetch_metric_histories(client, run_ids, args.metric)
        fig = _plot_mt1(mt1, series_map, with_ci=args.with_ci)
        outfile = outdir / f"exp-{args.experiment_id}-{mt1}.html"
        fig.write_html(str(outfile), include_plotlyjs="cdn")
        print(f"Wrote {outfile}")
        written_files.append(outfile)

    # Determine parent run id for uploading artifacts
    parent_run_id: Optional[str] = args.parent_run_id
    if parent_run_id is None:
        parent_col = "tags.mlflow.parentRunId"
        if parent_col in df.columns and not df.empty:
            # Only consider parents of runs we actually plotted
            plotted_run_ids = {rid for runs in groups.values() for rns in runs.values() for rid in rns}
            df_plotted = df[df["run_id"].isin(list(plotted_run_ids))]
            unique_parents = sorted({str(x) for x in df_plotted[parent_col].dropna().unique().tolist() if x})
            if len(unique_parents) == 1:
                parent_run_id = unique_parents[0]
            elif len(unique_parents) == 0:
                print("No parent run detected for the selected runs; skipping MLflow artifact upload.")
            else:
                print(
                    f"Multiple parent runs detected ({len(unique_parents)}). "
                    f"Pass --parent-run-id to specify which one to upload to. Skipping upload."
                )

    # Upload generated plots to MLflow artifacts under the parent run
    if args.upload:
        if parent_run_id and written_files:
            for f in written_files:
                try:
                    client.log_artifact(parent_run_id, str(f), artifact_path="plots")
                    print(f"Uploaded to MLflow run {parent_run_id}: plots/{f.name}")
                except Exception as e:
                    print(f"Failed to upload {f.name} to MLflow run {parent_run_id}: {e}")


if __name__ == "__main__":
    main()
