import argparse
from typing import List

import gymnasium as gym
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from train.mlflow_setup import load_model, log_model
from train.supervisor_env import bind_policies_env


def make_metaworld_env(mt_name: str):
    """
    Create a Meta-World multi-task or meta-learning environment by name.
    Supported: MT10, MT50, ML10, ML45.
    """
    try:
        import metaworld
    except Exception as e:
        raise RuntimeError("metaworld must be installed to run supervisor training") from e

    mt_name = mt_name.upper()
    if mt_name == "MT10":
        ml = metaworld.MT10()
    elif mt_name == "MT50":
        ml = metaworld.MT50()
    elif mt_name == "ML10":
        ml = metaworld.ML10()
    elif mt_name == "ML45":
        ml = metaworld.ML45()
    else:
        raise ValueError(f"Unsupported Meta-World set: {mt_name}")

    env = ml.train_classes[ml.train_tasks[0]]()  # pick first task for simplicity
    env.reset()
    return env


def parse_args():
    ap = argparse.ArgumentParser(description="Train a supervisor policy to select among LoRA-adapted models")
    ap.add_argument("--mt-name", required=True, help="Meta-World set: MT10, MT50, ML10, ML45")
    ap.add_argument("--model-run-ids", required=True, help="Comma-separated MLflow run IDs for working policies")
    ap.add_argument("--use-best", action="store_true", help="Load best_model.zip for each run ID")
    ap.add_argument("--period", type=int, default=1, help="Selection period in timesteps")
    ap.add_argument("--timesteps", type=int, default=1_000_00, help="Supervisor training timesteps")
    ap.add_argument("--run-name", type=str, default="supervisor", help="MLflow run name")
    return ap.parse_args()


def main():
    args = parse_args()
    run_ids: List[str] = [s.strip() for s in args.model_run_ids.split(",") if s.strip()]
    assert len(run_ids) > 0, "Provide at least one run id"

    # Build base env
    base_env = make_metaworld_env(args.mt_name)

    # Load each working policy (PPO) from MLflow artifacts and bind to base env for action inference
    # We use separate model instances, each with the base_env attached for predict calls
    policies: List[PPO] = []
    for rid in run_ids:
        model, _ = load_model(run_id=rid, use_best=args.use_best, env=base_env)
        policies.append(model)

    # Wrap env with policy switching behavior
    sup_env = bind_policies_env(base_env, policies=policies, period=args.period)
    vec_env = DummyVecEnv([lambda: sup_env])

    # Supervisor algorithm: PPO with discrete action space (policy index)
    sup_model = PPO("MlpPolicy", vec_env, verbose=1)

    with mlflow.start_run(run_name=args.run_name):
        sup_model.learn(total_timesteps=int(args.timesteps))
        # Save artifacts: the supervisor model only
        run_folder = f"models/{args.run_name}"
        path = f"{run_folder}/supervisor_{args.mt_name}.zip"
        log_model(run_folder=run_folder, path=path, model=sup_model, mt1_name=args.mt_name, render=False)


if __name__ == "__main__":
    main()
