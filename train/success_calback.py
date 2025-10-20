import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


from collections import deque
from typing import Deque, List, Sequence


class SuccessEntropyCallback(BaseCallback):
    """Log success rate and drop entropy to zero once success appears."""

    def __init__(
        self,
        eval_env,
        n_eval_episodes: int,
        eval_freq: int,
        success_threshold: float,
        deterministic: bool,
        stop_on_success: bool = True,
        use_rollout_success: bool = False,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.success_threshold = success_threshold
        self.deterministic = deterministic
        self.use_rollout_success = use_rollout_success
        self._base_ent_coef: float | None = None
        self._success_found = False
        self.early_stopping = stop_on_success
        # Rollout-based tracking
        self._ep_success_flags: List[bool] | None = None
        self._success_window: Deque[int] = deque(maxlen=max(1, n_eval_episodes))

    def _init_callback(self) -> None:
        super()._init_callback()
        ent_coef = getattr(self.model, "ent_coef", None)
        if ent_coef is None:
            return
        if not isinstance(ent_coef, (int, float)):
            self._base_ent_coef = None
            return
        self._base_ent_coef = float(ent_coef)
        self._success_found = self._base_ent_coef == 0.0

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq and self.n_calls != 1:
            return True

        success_rate = (
            self._evaluate_from_rollouts()
            if self.use_rollout_success
            else self._evaluate_success_rate()
        )
        self.logger.record("eval/success_rate", success_rate)
        mlflow.log_metric("success_rate", success_rate, step=self.num_timesteps)
        self._maybe_disable_entropy(success_rate)
        if isinstance(self.model, PPO):
            mlflow.log_metric("ent_coef", self.model.ent_coef, step=self.num_timesteps)
        if self.verbose:
            print(f"[Eval] success_rate={success_rate:.3f}")

        if (
            self.success_threshold is not None
            and self.early_stopping
            and success_rate >= self.success_threshold
        ):
            if self.verbose:
                print(
                    f"Stopping early: success_rate {success_rate:.3f} >= {self.success_threshold}"
                )
            return False
        return True

    def _evaluate_success_rate(self) -> float:
        total = 0.0
        for _ in range(self.n_eval_episodes):
            reset_out = self.eval_env.reset()
            obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            success = 0.0
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=self.deterministic)
                step_out = self.eval_env.step(action)
                if len(step_out) != 4:
                    raise RuntimeError(
                        "Unexpected step output from evaluation environment"
                    )
                obs, _, dones, infos = step_out
                info = infos[0] if isinstance(infos, (list, tuple)) else infos
                if "success" in info:
                    success = float(info["success"])
                if isinstance(dones, (list, tuple)):
                    done = bool(dones[0])
                elif hasattr(dones, "__len__"):
                    done = bool(dones[0])
                else:
                    done = bool(dones)
            total += success
        return total / max(1, self.n_eval_episodes)

    def _evaluate_from_rollouts(self) -> float:
        infos: Sequence[dict] | None = None
        dones: Sequence[bool] | None = None
        if isinstance(self.locals, dict):
            infos = self.locals.get("infos")  # type: ignore[assignment]
            dones = self.locals.get("dones")  # type: ignore[assignment]
        if infos is None or dones is None:
            return (sum(self._success_window) / len(self._success_window)) if self._success_window else 0.0
        n_envs = len(infos)
        if self._ep_success_flags is None or len(self._ep_success_flags) != n_envs:
            self._ep_success_flags = [False] * n_envs
        for i in range(n_envs):
            info_i = infos[i] or {}
            if "success" in info_i:
                try:
                    self._ep_success_flags[i] = self._ep_success_flags[i] or bool(info_i["success"])  # type: ignore[index]
                except Exception:
                    pass
            if dones[i]:
                self._success_window.append(1 if self._ep_success_flags[i] else 0)
                self._ep_success_flags[i] = False
        return (sum(self._success_window) / len(self._success_window)) if self._success_window else 0.0

    def _maybe_disable_entropy(self, success_rate: float) -> None:
        if (
            self._base_ent_coef is None
            or success_rate <= 0.0
            and not self._success_found
        ):
            return
        self._success_found = self._success_found or success_rate > 0.0
        current = getattr(self.model, "ent_coef", None)
        if current is None:
            return
        if not isinstance(current, (int, float)):
            return
        current_val = float(current)
        if current_val == 0.0:
            return
        self.model.ent_coef = 0.0  # type: ignore
