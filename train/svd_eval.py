import argparse
from pathlib import Path
from typing import Tuple

import gymnasium as gym
import metaworld  # noqa: F401 - ensure MT1 is registered
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

try:
    from .SVDPolicy import SVDCompressedActorCriticPolicy  # type: ignore
    from .mlflow_setup import load_model  # type: ignore
except Exception:
    try:
        from train.SVDPolicy import SVDCompressedActorCriticPolicy  # type: ignore
        from train.mlflow_setup import load_model  # type: ignore
    except Exception:  # pragma: no cover - fallback when executed as a script without package context
        from SVDPolicy import SVDCompressedActorCriticPolicy  # type: ignore
        from mlflow_setup import load_model  # type: ignore


def make_envs(mt1_name: str, seed: int | None, use_vec_normalize: bool) -> Tuple[VecEnv, VecEnv]:
    def make_single():
        return gym.make("Meta-World/MT1", env_name=mt1_name)

    venv = make_vec_env(make_single, n_envs=1, seed=seed)
    evalenv = make_vec_env(make_single, n_envs=1, seed=seed)

    if use_vec_normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
        evalenv = VecNormalize(evalenv, norm_obs=True, norm_reward=True, training=False)
        # If stats get loaded below, we'll overwrite obs/ret rms accordingly
    return venv, evalenv  # type: ignore


def maybe_load_vecnormalize(run_id: str, venv: VecEnv, evalenv: VecEnv) -> Tuple[VecEnv, VecEnv]:
    try:
        vec_path = Path("models") / run_id / "vecnormalize.pkl"
        if vec_path.exists():
            base_train = venv.venv if isinstance(venv, VecNormalize) else venv
            base_eval = evalenv.venv if isinstance(evalenv, VecNormalize) else evalenv
            venv = VecNormalize.load(str(vec_path), base_train)  # type: ignore
            venv.training = True  # type: ignore
            evalenv = VecNormalize.load(str(vec_path), base_eval)  # type: ignore
            evalenv.training = False  # type: ignore
            evalenv.norm_reward = True  # type: ignore
    except Exception:
        pass
    return venv, evalenv


def compute_success_rate(env: VecEnv, model: PPO, episodes: int) -> float:
    successes = []
    for _ in range(episodes):
        obs = env.reset()
        done = False
        ep_success = False
        while not done:
            action, _ = model.predict(np.asarray(obs), deterministic=True)
            obs, rewards, dones, infos = env.step(action)
            # VecEnv returns array-like for dones and list of infos
            done = bool(dones[0]) if hasattr(dones, "__len__") else bool(dones)
            if isinstance(infos, (list, tuple)) and len(infos) > 0:
                info = infos[0]
            else:
                info = infos
            if isinstance(info, dict) and info.get("success"):
                ep_success = True
        successes.append(1.0 if ep_success else 0.0)
    return float(np.mean(successes)) if successes else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an SVD-compressed PPO policy from an MLflow run.")
    parser.add_argument("--run-id", required=True, help="MLflow run_id to load artifacts from.")
    parser.add_argument("--svd-rank", type=int, default=8, help="Rank r for truncated SVD (default: 8).")
    parser.add_argument("--use-best", action="store_true", help="Load best_model.zip instead of <task>.zip.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes (default: 10).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for envs (default: 0).")
    parser.add_argument("--vec-normalize", action="store_true", help="Use VecNormalize with saved stats if available.")
    parser.add_argument("--save", action="store_true", help="Save the compressed model under models/<run_id>/svd_rank_<r>.zip.")
    args = parser.parse_args()

    # Quick pass to fetch task name and ensure artifacts are present locally
    _, mt1_name = load_model(args.run_id, use_best=args.use_best, env=None)

    # Build train/eval envs and load VecNormalize stats if present
    venv, evalenv = make_envs(mt1_name, seed=args.seed, use_vec_normalize=args.vec_normalize)
    if args.vec_normalize:
        venv, evalenv = maybe_load_vecnormalize(args.run_id, venv, evalenv)

    # Instantiate PPO with our SVD-compressed policy
    policy_kwargs = {
        "mlflow_run_id": args.run_id,
        "use_best": args.use_best,
        "svd_rank": args.svd_rank,
    }
    model = PPO(
        SVDCompressedActorCriticPolicy,
        venv,
        policy_kwargs=policy_kwargs,
        device="auto",
        verbose=1,
        n_steps=1024,
        batch_size=256,
    )

    # Evaluate mean reward using SB3 helper
    mean_reward, std_reward = evaluate_policy(model, evalenv, n_eval_episodes=args.episodes, deterministic=True, render=False)

    # Compute success rate if the env exposes it
    success_rate = compute_success_rate(evalenv, model, episodes=args.episodes)

    print(f"Task: {mt1_name}")
    print(f"SVD rank: {args.svd_rank}")
    print(f"Mean reward over {args.episodes} eps: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Success rate: {success_rate * 100:.1f}%")

    if args.save:
        out_path = Path("models") / args.run_id / f"svd_rank_{args.svd_rank}.zip"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(out_path))
        print(f"Saved compressed model to: {out_path}")


if __name__ == "__main__":
    main()
