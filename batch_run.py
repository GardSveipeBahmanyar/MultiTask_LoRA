from __future__ import annotations

import argparse
import heapq
import multiprocessing as mp
import sys
from collections import deque
from pathlib import Path
from queue import Empty
from typing import Iterable, Any

import os
import mlflow

import yaml
from tqdm import tqdm

from configs.config import TrainingInfo
from train import train


BATCH_DIR = Path(__file__).resolve().parent / "configs" / "batch"
BATCH_RUN_VERSION = "2025-10-15-serial"


def _get_mp_context() -> Any:
    """Select multiprocessing start method.

    Defaults to 'spawn' (safe). Set BATCH_RUN_MP_CTX=fork to inherit code state on Linux
    so workers don't re-import modules from the filesystem after a branch switch.
    """
    method = os.environ.get("BATCH_RUN_MP_CTX")
    if method:
        try:
            return mp.get_context(method)
        except ValueError:
            pass
    # Prefer fork on Linux to inherit code state; else spawn
    if sys.platform.startswith("linux"):
        try:
            return mp.get_context("fork")
        except ValueError:
            return mp.get_context("spawn")
    return mp.get_context("spawn")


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


def _load_training_info_from_serialized(raw: dict[str, Any]) -> TrainingInfo:
    """Rebuild TrainingInfo from a dict structured like training_info.yaml."""
    if not isinstance(raw, dict):
        raise TypeError("Serialized training info must be a dict")
    training_block = raw.get("training")
    if isinstance(training_block, dict):
        data = {k: v for k, v in raw.items() if k != "training"}
        data.update(training_block)
    else:
        data = raw
    return TrainingInfo(**data)


def _serialize_training_info(info: TrainingInfo) -> dict[str, Any]:
    """Serialize TrainingInfo into the same sections we save to YAML."""
    d = info.model_dump(mode="python")
    training_section = {k: v for k, v in d.items() if k not in {"callback", "model", "lora"}}
    return {
        "callback": d.get("callback"),
        "lora": d.get("lora"),
        "model": d.get("model"),
        "training": training_section,
    }


def _worker_entry(config_payload: Any, progress_id: str, queue: mp.Queue) -> None:
    """Worker entry that accepts either a path string or a serialized dict.

    This makes pending runs robust across code updates and branch switches.
    """
    try:
        # Minimal debug to confirm version and payload type when troubleshooting
        if os.environ.get("BATCH_RUN_DEBUG") == "1":
            print(f"[worker] ver={BATCH_RUN_VERSION} type={type(config_payload).__name__} id={progress_id}")
        if isinstance(config_payload, (str, os.PathLike)):
            training_info = _load_training_info(Path(config_payload))
        elif isinstance(config_payload, dict):
            training_info = _load_training_info_from_serialized(config_payload)
        else:
            raise TypeError(
                f"Unsupported config payload type: {type(config_payload)!r}"
            )
    except Exception as exc:  # pragma: no cover - defensive logging
        queue.put((progress_id, "error", str(exc)))
        return

    queue.put((progress_id, "start", int(training_info.timesteps)))

    try:
        train(
            training_info,
            progress_queue=queue,
            progress_id=progress_id,
        )
    except Exception as exc:  # pragma: no cover - defensive logging
        queue.put((progress_id, "error", str(exc)))
    else:
        queue.put((progress_id, "done", None))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch training runs in parallel for configs in configs/batch."
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=10,
        help="Maximum number of parallel runs (defaults to number of configs).",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=1,
        help="Repeat each training configuration N times.",
    )
    parser.add_argument(
        "--batch-run-name",
        type=str,
        default="batch_run",
        help="MLflow run_name for the parent batch run (default: batch_run).",
    )
    args = parser.parse_args()

    with mlflow.start_run(
        run_name=args.batch_run_name,
        nested=mlflow.active_run() is not None,
    ) as batch_run:
        os.environ["MLFLOW_BATCH_PARENT_RUN_ID"] = batch_run.info.run_id
        try:
            if not BATCH_DIR.exists():
                msg = f"Batch config directory not found: {BATCH_DIR}"
                raise FileNotFoundError(msg)

            config_paths = list(_iter_config_paths(BATCH_DIR))
            if not config_paths:
                print("No YAML configs found in configs/batch; nothing to do.")
                return

            valid_items: list[tuple[Path, TrainingInfo]] = []
            for config_path in config_paths:
                try:
                    info = _load_training_info(config_path)
                except Exception as exc:
                    print(
                        f"Failed to load config '{config_path}': {exc}",
                        file=sys.stderr,
                    )
                else:
                    valid_items.append((config_path, info))

            if not valid_items:
                return

            if args.n_runs <= 0:
                print("--n-runs must be positive if provided.", file=sys.stderr)
                return

            max_workers = args.max_parallel or len(valid_items)
            if max_workers <= 0:
                print(
                    "--max-parallel must be positive if provided.",
                    file=sys.stderr,
                )
                return

            config_states = [
                {
                    "path": config_path,
                    "info": info,
                    "remaining": args.n_runs,
                    "next_run_idx": 1,
                }
                for config_path, info in valid_items
            ]

            pending_runs: list[tuple[Path, TrainingInfo, int]] = []
            while any(state["remaining"] > 0 for state in config_states):
                batch: list[tuple[Path, TrainingInfo, int]] = []
                for state in config_states:
                    if state["remaining"] == 0:
                        continue
                    while state["remaining"] > 0 and len(batch) < max_workers:
                        batch.append(
                            (state["path"], state["info"], state["next_run_idx"])
                        )
                        state["remaining"] -= 1
                        state["next_run_idx"] += 1
                    if len(batch) == max_workers:
                        break
                pending_runs.extend(batch)

            pending = deque(pending_runs)

            total_runs = len(pending)
            print(
                f"Starting {total_runs} training runs with up to {max_workers} in parallel..."
            )

            ctx = _get_mp_context()
            print(f"Using multiprocessing context: {ctx.get_start_method()}")
            event_queue: mp.Queue[tuple[str, str, int | None]] = ctx.Queue()

            # Use relaxed typing here because spawn context may return a SpawnProcess subtype.
            active: dict[str, tuple[Any, int]] = {}
            bars: dict[str, tqdm] = {}

            slots = list(range(min(max_workers, total_runs))) or [0]
            heapq.heapify(slots)

            # Capture the MLflow experiment name at the time of batch start
            try:
                exp_name = mlflow.get_experiment(batch_run.info.experiment_id).name  # type: ignore[union-attr]
            except Exception:
                exp_name = None

            # Propagate experiment name to workers at import time (mlflow_setup reads env)
            if exp_name:
                os.environ["MLFLOW_EXPERIMENT_NAME"] = exp_name

            # Ensure headless rendering default in workers on Linux
            if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
                os.environ["MUJOCO_GL"] = "osmesa"

            try:
                while pending or active:
                    while pending and slots and len(active) < max_workers:
                        position = heapq.heappop(slots)
                        config_path, info, run_idx = pending.popleft()
                        progress_id = (
                            config_path.name
                            if args.n_runs == 1
                            else f"{config_path.name}#run{run_idx}"
                        )
                        desc = (
                            config_path.stem
                            if args.n_runs == 1
                            else f"{config_path.stem} (run {run_idx}/{args.n_runs})"
                        )
                        bar = tqdm(
                            total=int(info.timesteps),
                            position=position,
                            leave=True,
                            desc=desc,
                            dynamic_ncols=True,
                        )
                        bars[progress_id] = bar

                        serialized = _serialize_training_info(info)
                        process = ctx.Process(
                            target=_worker_entry,
                            args=(serialized, progress_id, event_queue),
                            daemon=True,
                        )
                        process.start()
                        active[progress_id] = (process, position)

                    try:
                        config_name, event, payload = event_queue.get(timeout=0.1)
                    except Empty:
                        pass
                    else:
                        bar = bars.get(config_name)
                        if event == "start" and bar is not None and payload is not None:
                            bar.total = int(payload)
                        elif (
                            event == "update" and bar is not None and payload is not None
                        ):
                            current = int(payload)
                            bar.update(max(0, current - bar.n))
                        elif event in {"done", "error"}:
                            proc, pos = active.pop(config_name, (None, None))
                            if proc is not None:
                                proc.join()
                            if event == "error":
                                message = payload or "unknown error"
                                if bar is not None:
                                    bar.write(
                                        f"Run failed for config '{config_name}': {message}"
                                    )
                            if bar is not None:
                                if event == "done" and bar.n < bar.total:
                                    bar.update(bar.total - bar.n)
                                bar.close()
                            bars.pop(config_name, None)
                            if pos is not None:
                                heapq.heappush(slots, pos)

                    finished = [
                        name for name, (proc, _) in active.items() if not proc.is_alive()
                    ]
                    for name in finished:
                        proc, pos = active.pop(name)
                        proc.join()
                        bar = bars.pop(name, None)
                        if bar is not None:
                            bar.close()
                        heapq.heappush(slots, pos)
            except KeyboardInterrupt:
                print("Interrupted! Terminating active runs...", file=sys.stderr)
                for proc, _ in active.values():
                    proc.terminate()
            finally:
                for proc, _ in active.values():
                    proc.join()
                for bar in bars.values():
                    bar.close()
        finally:
            os.environ.pop("MLFLOW_BATCH_PARENT_RUN_ID", None)


if __name__ == "__main__":
    main()
