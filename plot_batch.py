from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Optional, cast

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative as qual

# Ensure tracking URI/experiment setup side effects are applied (URI from mlflow_setup)
try:
    import train.mlflow_setup  # noqa: F401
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
        mt1 = row.get("params.training.mt1_name") or row.get("params.mt1_name")
        # Skip runs that don't have an MT1 param (e.g., top-level batch parent run)
        if not mt1:
            continue
        groups[str(mt1)][str(run_name)].append(str(run_id))
    return groups


FLOP_TIMESTEP_SCALE = {
    0: 17_503_460.0,
    1: 12_329_916.0,
    2: 12_329_916.0,
    4: 12_541_972.0,
    8: 12_966_084.0,
    12: 13_390_196.0,
}


# Todo: multiply steps by this
def _fetch_metric_histories(
    client: MlflowClient, run_ids: Iterable[str], metric: str
) -> List[Tuple[np.ndarray, np.ndarray]]:
    series: List[Tuple[np.ndarray, np.ndarray]] = []
    for rid in run_ids:
        hist = client.get_metric_history(rid, metric)
        if not hist:
            continue
        lora_rank = 0
        use_lora = client.get_run(rid).data.params["use_lora"] == "True"
        if use_lora:
            lora_rank = int(client.get_run(rid).data.params["lora.lora_rank"])

        steps = (
            np.array([m.step for m in hist], dtype=np.int64)
            * FLOP_TIMESTEP_SCALE[lora_rank]
        )
        values = np.array([float(m.value) for m in hist], dtype=np.float64)
        series.append((steps, values))
    return series


def _aggregate_by_step(
    series: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    stds = np.array(
        [np.std(vs, ddof=0) if vs else np.nan for vs in accum], dtype=np.float64
    )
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


def _plot_mt1(
    mt1_name: str,
    grouped: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    with_ci: bool,
    with_lines: bool,
    smoothing_factor: float = 0.0,
    smooth_window: int = 1,
) -> go.Figure:
    smoothing = float(np.clip(smoothing_factor, 0.0, 1.3))
    use_spline = smoothing > 0.0
    window = int(max(smooth_window, 1))
    kernel = np.ones(window, dtype=np.float64) if window > 1 else None

    def _smooth(values: np.ndarray) -> np.ndarray:
        if kernel is None or values.size == 0:
            return values
        arr = np.asarray(values, dtype=np.float64)
        mask = np.isfinite(arr)
        if not mask.any():
            return arr
        weighted = np.convolve(np.where(mask, arr, 0.0), kernel, mode="same")
        counts = np.convolve(mask.astype(np.float64), kernel, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            smoothed = weighted / counts
        smoothed[counts == 0.0] = np.nan
        return smoothed

    def _make_line(color: str, width: float) -> Dict[str, object]:
        line = {"width": width, "color": color}
        if use_spline:
            line["shape"] = "spline"
            line["smoothing"] = smoothing
        return line

    fig = go.Figure()
    palette = qual.Plotly
    band_indices: List[int] = []
    data_indices: List[int] = []
    mean_indices: List[int] = []
    band_mean: List[int] = []
    data_mean: List[int] = []
    for idx, (run_name, series) in enumerate(
        sorted(grouped.items(), key=lambda x: x[0])
    ):
        excluded_runs = [
            # "full",
            # "lora_1",
            # "lora_2",
            # "lora_4",
            # "lora_8",
            # "lora_12",
        ]
        if run_name in excluded_runs:
            continue

        steps, mean, ci95 = _aggregate_by_step(series)
        if steps.size == 0:
            continue
        mean = _smooth(mean)
        ci95 = np.maximum(_smooth(ci95), 0.0)
        color = palette[idx % len(palette)]
        rgba = _hex_to_rgba(color, 0.15)
        rgba_line = _hex_to_rgba(color, 0.4)
        legend_group = run_name
        # Mean trace
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=mean,
                mode="lines",
                name=run_name,
                line=_make_line(color, 2),
                legendgroup=legend_group,
            )
        )
        mean_idx = len(fig.data) - 1
        mean_indices.append(mean_idx)
        # Individual data lines
        if with_lines and series:
            for s_steps, s_values in series:
                s_values = _smooth(s_values)
                fig.add_trace(
                    go.Scatter(
                        x=s_steps,
                        y=s_values,
                        mode="lines",
                        name=f"{run_name} (run)",
                        line=_make_line(rgba_line, 1),
                        legendgroup=legend_group,
                        showlegend=False,
                    )
                )
                tr_idx = len(fig.data) - 1
                data_indices.append(tr_idx)
                data_mean.append(mean_idx)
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
            tr_idx = len(fig.data) - 1
            band_indices.append(tr_idx)
            band_mean.append(mean_idx)
    # Store mapping in layout meta for client-side filtering
    fig.update_layout(
        meta=dict(
            band_indices=band_indices,
            data_indices=data_indices,
            mean_indices=mean_indices,
            band_mean=band_mean,
            data_mean=data_mean,
            action=None,
        )
    )
    # Add controls to toggle via relayout signals; client JS will apply filtered restyles
    updatemenus = []
    if band_indices:
        updatemenus.append(
            dict(
                type="buttons",
                direction="left",
                x=1.0,
                xanchor="right",
                y=1.2,
                buttons=[
                    dict(
                        label="Hide CI",
                        method="relayout",
                        args=[{"meta.action": "hide_ci"}],
                    ),
                    dict(
                        label="Show CI",
                        method="relayout",
                        args=[{"meta.action": "show_ci"}],
                    ),
                ],
            )
        )
    if data_indices:
        updatemenus.append(
            dict(
                type="buttons",
                direction="left",
                x=1.0,
                xanchor="right",
                y=1.08,
                buttons=[
                    dict(
                        label="Hide data lines",
                        method="relayout",
                        args=[{"meta.action": "hide_data"}],
                    ),
                    dict(
                        label="Show data lines",
                        method="relayout",
                        args=[{"meta.action": "show_data"}],
                    ),
                ],
            )
        )
    if updatemenus:
        fig.update_layout(updatemenus=updatemenus)
    fig.update_layout(
        title=f"MT1: {mt1_name}",
        xaxis_title="FLOPs",
        yaxis_title="success rate",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2, groupclick="togglegroup"),
        margin=dict(l=40, r=20, t=40, b=60),
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot aggregated reward vs timesteps for child runs of a parent MLflow run."
    )
    parser.add_argument(
        "--parent-run-id",
        required=True,
        help="MLflow parent run ID to query and upload artifacts to",
    )
    parser.add_argument(
        "--metric", default="reward", help="Metric name to aggregate (default: reward)"
    )
    parser.add_argument(
        "--mt1",
        default=None,
        help="Optional MT1 task name to filter (e.g., drawer-open-v3)",
    )
    parser.add_argument(
        "--with-ci", action="store_true", help="Include 95% confidence interval bands"
    )
    parser.add_argument(
        "--with-lines",
        action="store_true",
        help="Include individual run data lines and a toggle",
    )
    parser.add_argument(
        "--smoothing-factor",
        type=float,
        default=0.0,
        help="Spline smoothing factor for plotted lines (0 disables smoothing).",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Moving average window (in points) applied to plotted lines (1 disables smoothing).",
    )
    parser.add_argument(
        "--outdir",
        default="plots",
        help="Output directory for HTML files (default: plots)",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload plots to MLflow (to the provided parent run)",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = MlflowClient()

    # Resolve the experiment that the parent run belongs to, then query its child runs
    try:
        parent_run = client.get_run(args.parent_run_id)
    except Exception as e:
        print(f"Failed to fetch parent run {args.parent_run_id}: {e}")
        return
    experiment_id = parent_run.info.experiment_id
    parent_run_name = parent_run.info.run_name

    # Query only child runs directly under the specified parent
    df = cast(
        pd.DataFrame,
        mlflow.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{args.parent_run_id}'",
        ),
    )
    if df.empty:
        print(
            f"No child runs found under parent {args.parent_run_id} (experiment {experiment_id})"
        )
        return

    # Normalize column names for convenience
    if "tags.mlflow.runName" in df.columns and "run_name" not in df.columns:
        df = df.rename(columns={"tags.mlflow.runName": "run_name"})

    # Only consider child runs that actually correspond to MT1 trainings
    groups = _group_runs_by_mt1_and_name(df)

    # Filter MT1s
    mt1_keys = [args.mt1] if args.mt1 else sorted(groups.keys())
    if args.mt1 and args.mt1 not in groups:
        print(f"No runs for mt1={args.mt1} under parent {args.parent_run_id}")
        return

    written_files: List[Path] = []
    for mt1 in mt1_keys:
        # Map run_name -> list of (steps, values)
        series_map: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
        for run_name, run_ids in groups[mt1].items():
            series_map[run_name] = _fetch_metric_histories(client, run_ids, args.metric)
        fig = _plot_mt1(
            mt1,
            series_map,
            with_ci=args.with_ci,
            with_lines=args.with_lines,
            smoothing_factor=args.smoothing_factor,
            smooth_window=args.smooth_window,
        )
        outfile = outdir / f"{parent_run_name}-{mt1}.html"
        # Build HTML with custom JS to filter toggles based on current mean visibility
        safe_id = re.sub(r"[^A-Za-z0-9_\-]", "-", f"fig-{mt1}")
        html = fig.to_html(full_html=True, include_plotlyjs="cdn", div_id=safe_id)
        script = f"""
<script>
(function(){{
    var div = document.getElementById('{safe_id}');
    if(!div) return;
    function filterByMeanVisible(indices, meanIdxList){{
        var out = [];
        for(var i=0;i<indices.length;i++){{
            var tr = indices[i];
            var mi = meanIdxList[i];
            var m = div.data[mi];
            var vis = (m.visible === true || m.visible === undefined);
            if(vis) out.push(tr);
        }}
        return out;
    }}
    div.on('plotly_relayout', function(e){{
        var meta = (div.layout && div.layout.meta) || {{}};
        var action = meta && meta.action;
        if(!action) return;
        var bandIdx = meta.band_indices || [];
        var dataIdx = meta.data_indices || [];
        var bandMean = meta.band_mean || [];
        var dataMean = meta.data_mean || [];
        if(action === 'hide_ci'){{
            var t = filterByMeanVisible(bandIdx, bandMean);
            if(t.length) Plotly.restyle(div, {{visible: false}}, t);
        }} else if(action === 'show_ci'){{
            var t = filterByMeanVisible(bandIdx, bandMean);
            if(t.length) Plotly.restyle(div, {{visible: true}}, t);
        }} else if(action === 'hide_data'){{
            var t = filterByMeanVisible(dataIdx, dataMean);
            if(t.length) Plotly.restyle(div, {{visible: false}}, t);
        }} else if(action === 'show_data'){{
            var t = filterByMeanVisible(dataIdx, dataMean);
            if(t.length) Plotly.restyle(div, {{visible: true}}, t);
        }}
    }});
}})();
</script>
"""
        with open(outfile, "w") as f:
            f.write(html)
            f.write(script)
        print(f"Wrote {outfile}")
        written_files.append(outfile)

    # Upload generated plots to MLflow artifacts under the parent run
    if args.upload:
        if args.parent_run_id and written_files:
            for f in written_files:
                try:
                    client.log_artifact(
                        args.parent_run_id, str(f), artifact_path="plots"
                    )
                    print(
                        f"Uploaded to MLflow run {args.parent_run_id}: plots/{f.name}"
                    )
                except Exception as e:
                    print(
                        f"Failed to upload {f.name} to MLflow run {args.parent_run_id}: {e}"
                    )


if __name__ == "__main__":
    main()
