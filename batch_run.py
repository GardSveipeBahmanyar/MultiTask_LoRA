from __future__ import annotations

import argparse
import io
import heapq
import multiprocessing as mp
import sys
from collections import deque
from pathlib import Path
from queue import Empty
from typing import Iterable, Optional

import os
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import mlflow
from mlflow.tracking import MlflowClient

import yaml
from tqdm import tqdm

from configs.config import TrainingInfo
from train.train import train
import logging

logging.getLogger().disabled = True  # setLevel(logging.CRITICAL)


BATCH_DIR = Path(__file__).resolve().parent / "configs" / "batch"
_JOIN_TIMEOUT_SECONDS = 5.0


@contextmanager
def _suppress_non_batch_output():
    """Capture stdout/stderr emitted by child processes so only batch_run output shows."""
    buffer = io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(buffer):
        yield buffer



def _iter_config_paths(directory: Path) -> Iterable[Path]:
    yaml_patterns = ("*.yaml", "*.yml")
    for pattern in yaml_patterns:
        for path in sorted(directory.glob(pattern)):
            if path.is_file():
                yield path


def _load_training_info(config_path: Path) -> TrainingInfo:
    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_data, dict):
        msg = f"Config '{config_path}' must define a mapping at the top level."
        raise ValueError(msg)
    training_block = raw_data.get("training")
    if isinstance(training_block, dict):
        data = {k: v for k, v in raw_data.items() if k != "training"}
        data.update(training_block)
    else:
        data = raw_data
    return TrainingInfo(**data)


def _distribute_child_runs(batch_run_id: str) -> list[tuple[str, str]]:
    client = MlflowClient()
    try:
        parent = client.get_run(batch_run_id)
    except Exception as exc:  # pragma: no cover - defensive logging
        msg = f"Failed to load batch run '{batch_run_id}': {exc}"
        raise ValueError(msg) from exc

    experiment_id = parent.info.experiment_id
    child_runs = client.search_runs(
        [experiment_id],
        filter_string=f'tags.mlflow.parentRunId = "{batch_run_id}"',
        order_by=["attributes.start_time ASC"],
        max_results=10000,
    )
    if not child_runs:
        msg = f"No child runs found for batch run '{batch_run_id}'."
        raise ValueError(msg)

    unfinished_runs: list[str] = []
    finished_runs: list[tuple[str, str]] = []
    for run in child_runs:
        status = getattr(run.info, "status", "")
        if status not in {"FINISHED"}:
            unfinished_runs.append(run.info.run_id)
            continue
        run_name = run.info.run_name or run.data.tags.get("mlflow.runName")  # type: ignore[arg-type]
        if not run_name:
            run_name = "unknown"
        finished_runs.append((run.info.run_id, run_name))

    if unfinished_runs:
        print(
            f"Skipping {len(unfinished_runs)} unfinished child run(s): "
            + ", ".join(unfinished_runs),
            file=sys.stderr,
        )

    if not finished_runs:
        msg = (
            f"Batch run '{batch_run_id}' has no finished child runs available for "
            "resume."
        )
        raise ValueError(msg)

    return finished_runs


def _update_config_run_id(config_path: Path, run_id: str) -> None:
    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_data, dict):
        return
    training_data = raw_data.get("training")
    if isinstance(training_data, dict):
        training_data["run_id"] = run_id
    else:
        raw_data.setdefault("training", {})
        if isinstance(raw_data["training"], dict):
            raw_data["training"]["run_id"] = run_id
    config_path.write_text(yaml.safe_dump(raw_data, sort_keys=False), encoding="utf-8")


def _ensure_process_stopped(
    process: Optional[mp.Process], timeout: float = _JOIN_TIMEOUT_SECONDS
) -> None:
    """Join `process` with a timeout and terminate if it lingers."""
    if process is None:
        return
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join()


def _worker_entry(
    config_path_str: str,
    overrides: dict[str, object],
    progress_id: str,
    queue: mp.Queue,
) -> None:
    config_path = Path(config_path_str)
    try:
        training_info = _load_training_info(config_path)
        for field, value in overrides.items():
            if hasattr(training_info, field):
                setattr(training_info, field, value)
    except Exception as exc:  # pragma: no cover - defensive logging
        queue.put((progress_id, "error", str(exc)))
        return

    queue.put((progress_id, "start", int(training_info.timesteps)))

    captured_output: io.StringIO | None = None
    try:
        with _suppress_non_batch_output() as buffer:
            captured_output = buffer
            run_id = train(
                training_info,
                progress_queue=queue,
                progress_id=progress_id,
            )
    except Exception as exc:  # pragma: no cover - defensive logging
        extra = ""
        if captured_output is not None:
            extra = captured_output.getvalue().strip()
        message = str(exc)
        if extra:
            message = f"{message}\n{extra}"
        queue.put((progress_id, "error", message))
    else:
        queue.put((progress_id, "done", run_id))


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch training runs in parallel for configs in configs/batch."
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=32,
        help="Maximum number of parallel runs (defaults to number of configs).",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=1,
        help="Repeat each training configuration N times.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="batch_run",
        help="Custom mlflow run name for this batch execution.",
    )
    parser.add_argument(
        "--resume-batch-id",
        type=str,
        help=(
            "Existing batch run ID whose child runs should seed the run_id for "
            "each config."
        ),
    )
    parser.add_argument(
        "--update-config-run-id",
        action="store_true",
        help="Persist the latest run_id back into each config after successful runs.",
    )
    
    parser.add_argument(
        "--config-dir",
        "--config_dir",
        dest="config_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "configs" / "batch"),
        help="Directory containing YAML configs (default: configs/batch).",
    )
    return parser



def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = _build_argument_parser().parse_args()

    # Determine config directory from CLI, defaulting to configs/batch
    config_dir = Path(getattr(args, "config_dir", str(BATCH_DIR))).expanduser().resolve()

    if not config_dir.exists():
        msg = f"Batch config directory not found: {config_dir}"
        raise FileNotFoundError(msg)

    config_paths = list(_iter_config_paths(config_dir))
    if not config_paths:
        print(f"No YAML configs found in {config_dir}; nothing to do.")
        return

    valid_items: list[tuple[Path, TrainingInfo]] = []
    for config_path in config_paths:
        try:
            info = _load_training_info(config_path)
        except Exception as exc:
            print(f"Failed to load config '{config_path}': {exc}", file=sys.stderr)
        else:
            valid_items.append((config_path, info))

    if not valid_items:
        return

    if args.n_runs <= 0:
        print("--n-runs must be positive if provided.", file=sys.stderr)
        return

    max_workers = args.max_parallel or len(valid_items)
    if max_workers <= 0:
        print("--max-parallel must be positive if provided.", file=sys.stderr)
        return

    try:
        resume_runs = (
            _distribute_child_runs(args.resume_batch_id) if args.resume_batch_id else []
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return

    repeat_count = args.n_runs

    config_states: list[dict[str, object]] = []
    for config_path, info in valid_items:
        seeds: list[tuple[str | None, str]]
        if resume_runs:
            seeds = list(resume_runs)
        elif info.run_id:
            seeds = [(info.run_id, info.mt1_name)]
        else:
            seeds = [(None, info.mt1_name)]

        seed_count = len(seeds)
        for seed_idx, (seed_run_id, seed_name) in enumerate(seeds):
            for repeat_idx in range(repeat_count):
                config_states.append(
                    {
                        "path": config_path,
                        "mt1_name": info.mt1_name,
                        "run_name": info.run_name,
                        "source_run_name": seed_name,
                        "remaining": 1,
                        "executed": 0,
                        "run_id_override": seed_run_id,
                        "seed_run_id": seed_run_id,
                        "seed_index": seed_idx,
                        "seed_count": seed_count,
                        "repeat_index": repeat_idx + 1,
                        "repeat_total": repeat_count,
                        "timesteps": int(info.timesteps),
                    }
                )

    if not config_states:
        print("No runs scheduled; nothing to do.")
        return

    total_runs = sum(int(state["remaining"]) for state in config_states)
    print(
        f"Starting {total_runs} training runs with up to {max_workers} in parallel..."
    )

    pending_configs: deque[int] = deque(
        idx for idx, state in enumerate(config_states) if state["remaining"] > 0
    )

    ctx = mp.get_context("spawn")
    event_queue: mp.Queue[tuple[str, str, object | None]] = ctx.Queue()

    active: dict[str, tuple[mp.Process, int, int]] = {}
    bars: dict[str, tqdm] = {}

    slots = list(range(min(max_workers, total_runs))) or [0]
    heapq.heapify(slots)

    try:
        while pending_configs or active:
            while pending_configs and slots and len(active) < max_workers:
                position = heapq.heappop(slots)
                config_idx = pending_configs.popleft()
                state = config_states[config_idx]
                if state["remaining"] == 0:
                    heapq.heappush(slots, position)
                    continue

                config_path = state["path"]
                label_source = state.get("seed_run_id") or state.get("run_id_override")
                seed_suffix = (
                    label_source[-6:]
                    if isinstance(label_source, str) and label_source
                    else (
                        f"s{int(state.get('seed_index', 0)) + 1}"
                        if int(state.get("seed_count", 1)) > 1
                        else ""
                    )
                )
                repeat_total = int(state.get("repeat_total", args.n_runs))
                current_run_number = int(
                    state.get("repeat_index", state["executed"] + 1)
                )
                progress_parts: list[str] = [config_path.name]
                if seed_suffix:
                    progress_parts.append(seed_suffix)
                if repeat_total > 1:
                    progress_parts.append(f"r{current_run_number}")
                progress_id = "#".join(progress_parts)
                # Prefer explicit run_name in the progress bar when it differs from mt1_name
                chosen_name = state.get("run_name") or state.get("mt1_name")
                if (
                    isinstance(chosen_name, str)
                    and isinstance(state.get("mt1_name"), str)
                    and chosen_name.strip() == state.get("mt1_name")
                ):
                    # run_name not explicitly specified; fall back to mt1_name for display
                    desc_base = str(state.get("mt1_name"))
                else:
                    desc_base = str(chosen_name)
                desc_parts = [desc_base]
                if seed_suffix:
                    desc_parts.append(f"[{seed_suffix}]")
                if repeat_total > 1:
                    desc_parts.append(f"(run {current_run_number}/{repeat_total})")
                desc = " ".join(desc_parts)
                bar = tqdm(
                    total=int(state.get("timesteps") or 0),
                    position=position,
                    leave=True,
                    desc=desc,
                    dynamic_ncols=True,
                )
                bars[progress_id] = bar

                overrides: dict[str, object] = {}
                if state.get("run_id_override"):
                    overrides["run_id"] = state["run_id_override"]  # type: ignore

                process = ctx.Process(
                    target=_worker_entry,
                    args=(str(config_path), overrides, progress_id, event_queue),
                    daemon=True,
                )
                process.start()
                active[progress_id] = (process, position, config_idx)
                state["remaining"] = int(state["remaining"]) - 1
                state["executed"] = int(state["executed"]) + 1

            try:
                config_name, event, payload = event_queue.get(timeout=0.1)
            except Empty:
                pass
            else:
                bar = bars.get(config_name)
                if event == "start" and bar is not None and payload is not None:
                    bar.total = int(payload)
                    active_entry = active.get(config_name)
                    if active_entry is not None:
                        _, _, idx = active_entry
                        config_states[idx]["timesteps"] = int(payload)
                elif event == "update" and bar is not None and payload is not None:
                    current = int(payload)
                    bar.update(max(0, current - bar.n))
                elif event == "warning":
                    message = str(payload) if payload is not None else ""
                    target_bar = bar or next(iter(bars.values()), None)
                    if target_bar is not None and message:
                        target_bar.write(f"Warning for {config_name}: {message}")
                    elif message:
                        print(f"Warning for {config_name}: {message}")
                elif event in {"done", "error"}:
                    proc, pos, idx = active.pop(config_name, (None, None, None))
                    _ensure_process_stopped(proc)
                    if event == "error":
                        message = payload or "unknown error"
                        if bar is not None:
                            bar.write(
                                f"Run failed for config '{config_name}': {message}"
                            )
                        if pos is not None:
                            heapq.heappush(slots, pos)
                    else:
                        run_id_value = payload if isinstance(payload, str) else None
                        state = config_states[idx] if idx is not None else None
                        if state is not None and run_id_value:
                            state["run_id_override"] = run_id_value
                            if args.update_config_run_id:
                                _update_config_run_id(state["path"], run_id_value)
                        if pos is not None:
                            heapq.heappush(slots, pos)
                        if (
                            state is not None
                            and state["remaining"] > 0
                            and idx is not None
                        ):
                            pending_configs.append(idx)
                    if bar is not None:
                        if event == "done" and bar.n < bar.total:
                            bar.update(bar.total - bar.n)
                        bar.close()
                    bars.pop(config_name, None)

            finished = [
                name for name, (proc, _, _) in active.items() if not proc.is_alive()
            ]
            for name in finished:
                proc, pos, idx = active.pop(name)
                _ensure_process_stopped(proc)
                bar = bars.pop(name, None)
                if bar is not None:
                    bar.close()
                if pos is not None:
                    heapq.heappush(slots, pos)
                state = config_states[idx]
                if state["remaining"] > 0:
                    pending_configs.append(idx)
    except KeyboardInterrupt:
        print("Interrupted! Terminating active runs...", file=sys.stderr)
        for proc, _, _ in active.values():
            proc.terminate()
    finally:
        for proc, _, _ in active.values():
            _ensure_process_stopped(proc)
        for bar in bars.values():
            bar.close()


if __name__ == "__main__":
    cli_args = _build_argument_parser().parse_args()

    run_kwargs: dict[str, object] = {"run_name": cli_args.run_name}
    if mlflow.active_run() is not None:
        run_kwargs["nested"] = True
    with mlflow.start_run(**run_kwargs) as batch_run:
        os.environ["MLFLOW_BATCH_PARENT_RUN_ID"] = batch_run.info.run_id
        try:
            main(cli_args)
        finally:
            os.environ.pop("MLFLOW_BATCH_PARENT_RUN_ID", None)
