from __future__ import annotations

import cloudpickle
import metaworld  # noqa: F401  # ensure Meta-World envs are registered
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.callbacks import ProgressBarCallback

from LoRA import LoRAActorCriticPolicy
from mlflow_setup import load_model


def make_env_factory(mt1_name: str):
    import gymnasium as gym

    def _make():
        return gym.make("Meta-World/MT1", env_name=mt1_name)

    return _make


def main() -> None:
    run_id = "4a0145230ede4f91a9fe20aa52b0044a"
    mt1_name = "drawer-open-v3"

    env_fns = [make_env_factory(mt1_name) for _ in range(4)]
    venv = SubprocVecEnv(env_fns)

    old_model, _ = load_model(run_id=run_id, use_best=False, env=venv)
    model = PPO(
        LoRAActorCriticPolicy,
        venv,
        policy_kwargs=dict(pretrained_model=old_model),
        device="cpu",
        n_steps=8192 // 4,
    )

    print("policy_kwargs keys after init:", list(model.policy_kwargs.keys()))
    for key, value in model.policy_kwargs.items():
        print(f"  {key}: {type(value)}")
    try:
        cloudpickle.dumps(model.policy_kwargs)
        print("policy_kwargs pickle check: OK")
    except Exception as err:  # noqa: BLE001
        print(f"policy_kwargs pickle check failed: {err}")
        pretrained = model.policy_kwargs.get("pretrained_model")
        if pretrained is not None:
            for attr, value in pretrained.__dict__.items():
                try:
                    cloudpickle.dumps(value)
                except Exception as attr_err:  # noqa: BLE001
                    print(
                        f"  pretrained_model attr '{attr}' not picklable: {type(value)} -> {attr_err}"
                    )

    eval_env = make_env_factory(mt1_name)()
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="/tmp",
        log_path="/tmp",
        eval_freq=128,
        n_eval_episodes=1,
        deterministic=True,
    )
    callbacks = CallbackList([ProgressBarCallback(), eval_callback])

    import types
    from stable_baselines3.common.save_util import save_to_zip_file

    original_save = model.save

    def debug_save(self, path, exclude=None, include=None):
        data = self.__dict__.copy()
        if exclude is None:
            exclude = []
        exclude_set = set(exclude).union(self._excluded_save_params())
        if include is not None:
            exclude_set = exclude_set.difference(include)

        state_dicts_names, torch_variable_names = self._get_torch_save_params()
        all_pytorch_variables = state_dicts_names + torch_variable_names
        for torch_var in all_pytorch_variables:
            var_name = torch_var.split(".")[0]
            exclude_set.add(var_name)

        for param_name in exclude_set:
            data.pop(param_name, None)

        for key, value in list(data.items()):
            try:
                cloudpickle.dumps(value)
            except Exception as err:  # noqa: BLE001
                print(f"DEBUG cannot pickle {key}: {type(value)} -> {err}")

        return original_save(path, exclude=list(exclude_set), include=include)

    model.save = types.MethodType(debug_save, model)

    model.learn(total_timesteps=512, callback=callbacks)


if __name__ == "__main__":
    main()
