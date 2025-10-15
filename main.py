import argparse
from typing import Any

from configs.config import LoraInfo, TrainingInfo
from train.train import train


def _collect_overrides(args: argparse.Namespace, info_cls: type[Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for field_name in getattr(info_cls, "model_fields", {}):
        if hasattr(args, field_name):
            value = getattr(args, field_name)
            if value is not None:
                overrides[field_name] = value
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train MT1 policy with optional overrides."
    )
    parser.add_argument("--callback-freq", dest="calback_freq", type=int)
    parser.add_argument(
        "--render-end-only", dest="render_end_only", action="store_true", default=None
    )
    parser.add_argument("--n-eval-episodes", dest="n_eval_episodes", type=int)
    parser.add_argument("--lora-rank", dest="lora_rank", type=int)
    parser.add_argument("--lora-alpha", dest="lora_alpha", type=float)
    parser.add_argument("--n-threads", dest="n_threads", type=int)
    parser.add_argument("--n-steps", dest="n_steps", type=int)
    parser.add_argument("--batch-size", dest="batch_size", type=int)
    parser.add_argument("--repeat-steps", dest="repeat_steps", type=int)
    parser.add_argument("--use-sde", dest="use_sde", action="store_true", default=None)
    parser.add_argument("--ent-coef", dest="ent_coef", type=float)
    parser.add_argument("--mt1-name", dest="mt1_name", type=str)
    parser.add_argument("--run-name", dest="run_name", type=str)
    parser.add_argument("--model-folder", dest="model_folder", type=str)
    parser.add_argument("--timesteps", dest="timesteps", type=float)
    parser.add_argument("--run-id", dest="run_id", type=str)

    args = parser.parse_args()

    training_info = TrainingInfo(**_collect_overrides(args, TrainingInfo))

    callback_info = training_info.callback
    for field_name, value in _collect_overrides(args, type(callback_info)).items():
        setattr(callback_info, field_name, value)

    model_info = training_info.model
    for field_name, value in _collect_overrides(args, type(model_info)).items():
        setattr(model_info, field_name, value)

    lora_overrides = _collect_overrides(args, LoraInfo)
    if lora_overrides:
        training_info.lora = training_info.lora or LoraInfo()
        for field_name, value in lora_overrides.items():
            setattr(training_info.lora, field_name, value)

    train(training_info)


if __name__ == "__main__":
    main()
