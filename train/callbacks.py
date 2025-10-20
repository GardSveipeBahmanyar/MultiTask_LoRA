import os
from stable_baselines3.common.vec_env import VecEnv
from typing import Any, List
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    EvalCallback,
)
import queue as queue_lib
from train.live_plot import LiveRewardPlotCallback
from train.mlflow_setup import MLflowCallback, SaveBestModelCallback
import mlflow
from train.render_gif import RenderGifCallback
from train.success_calback import SuccessEntropyCallback


class _ProgressCallback(BaseCallback):
    def __init__(
        self,
        queue: Any,
        run_id: str,
        total_timesteps: int,
    ) -> None:
        super().__init__()
        self._queue = queue
        self._run_id = run_id
        self._total_timesteps = total_timesteps
        self._last_emitted = 0
        self._interval = max(1, total_timesteps // 200)

    def _notify(self, kind: str, value: int | None = None) -> None:
        try:
            self._queue.put((self._run_id, kind, value), block=False)
        except queue_lib.Full:  # pragma: no cover - safety net
            pass

    def _on_training_start(self) -> None:
        self._notify("start", self._total_timesteps)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_emitted >= self._interval:
            self._notify("update", self.num_timesteps)
            self._last_emitted = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self._notify("update", self.num_timesteps)


def get_callbacks(
    training_info: Any,
    callback_info: Any,
    evalenv: VecEnv,
    progress_queue,
    progress_id: str | None,
) -> BaseCallback:
    class _RolloutRewardLogger(BaseCallback):
        """Logs rollout-based episodic rewards to MLflow as 'reward'.

        Tracks per-env episode returns from training rollouts and logs the
        mean over a small window of recently completed episodes using
        the current num_timesteps as the metric step.
        """

        def __init__(self, n_envs: int, window: int = 5, hook=None) -> None:
            super().__init__()
            self._returns = [0.0 for _ in range(max(1, int(n_envs)))]
            self._recent: list[float] = []
            self._window = max(1, int(window))
            self._hook = hook

        def _on_step(self) -> bool:
            rewards = self.locals.get("rewards")
            dones = self.locals.get("dones")
            if rewards is None or dones is None:
                return True
            try:
                n_envs = len(rewards)
            except Exception:
                return True
            if n_envs != len(self._returns):
                if n_envs > len(self._returns):
                    self._returns.extend([0.0] * (n_envs - len(self._returns)))
                else:
                    self._returns = self._returns[:n_envs]
            for i in range(n_envs):
                self._returns[i] += float(rewards[i])
                if bool(dones[i]):
                    self._recent.append(self._returns[i])
                    if len(self._recent) > self._window:
                        self._recent = self._recent[-self._window :]
                    self._returns[i] = 0.0
            if self._recent:
                mean_return = sum(self._recent) / len(self._recent)
                mlflow.log_metric("reward", mean_return, step=self.num_timesteps)
                if self._hook is not None:
                    try:
                        self._hook(self.num_timesteps, mean_return)
                    except Exception:
                        pass
            return True
    callbacks: List[BaseCallback] = [
        RenderGifCallback(
            mt1_name=training_info.mt1_name,
            save_path=os.path.join(training_info.run_folder, training_info.mt1_name)  # type: ignore
            + ".gif",
            n_steps=callback_info.success_multiplier * callback_info.callback_freq,
            enabled=(not callback_info.render_end_only) and training_info.render,
        ),
    ]

    live_plot_callback = (
        LiveRewardPlotCallback() if callback_info.live_reward_plot else None
    )

    # Choose reward source based on config: rollout vs eval
    use_rollout_reward = getattr(callback_info, "reward_from_rollout", True)
    mlflow_callback = MLflowCallback(
        log_every=max(1, callback_info.mlflow_multiplier),
        run_path=training_info.run_folder,
        eval_env=None if use_rollout_reward else evalenv,
        n_eval_episodes=callback_info.n_eval_episodes,
        reward_hook=live_plot_callback.push_reward if live_plot_callback else None,
    )

    after_eval_callbacks: List[BaseCallback] = [mlflow_callback]
    if live_plot_callback is not None:
        after_eval_callbacks.append(live_plot_callback)

    callback_after_eval = CallbackList(after_eval_callbacks)

    eval_callback = EvalCallback(
        evalenv,
        best_model_save_path=training_info.run_folder,
        log_path=training_info.run_folder,
        eval_freq=callback_info.callback_freq,
        n_eval_episodes=callback_info.n_eval_episodes,
        deterministic=True,
        render=False,
        callback_after_eval=callback_after_eval,
        callback_on_new_best=SaveBestModelCallback(training_info.run_folder),  # type: ignore
        verbose=0,
    )
    # Attach eval rewards only if not using rollout rewards
    if not use_rollout_reward:
        mlflow_callback.attach_eval_callback(eval_callback)
    callbacks.append(eval_callback)

    # Add rollout reward logging only when configured
    if use_rollout_reward:
        callbacks.append(
            _RolloutRewardLogger(
                n_envs=getattr(evalenv, "num_envs", 1),
                window=callback_info.n_eval_episodes,
                hook=live_plot_callback.push_reward if live_plot_callback else None,
            )
        )

    success_callback = SuccessEntropyCallback(
        eval_env=evalenv,
        n_eval_episodes=callback_info.success_eval_episodes,
        eval_freq=callback_info.callback_freq * callback_info.success_multiplier,
        success_threshold=callback_info.success_threshold,
        stop_on_success=callback_info.stop_on_success,
        deterministic=True,
    )
    callbacks.append(success_callback)

    progress_identifier = (
        progress_id or training_info.run_name or training_info.mt1_name
    )
    if progress_queue is not None and progress_identifier is not None:
        callbacks.append(
            _ProgressCallback(
                progress_queue,
                progress_identifier,
                total_timesteps=training_info.timesteps,  # type: ignore
            )
        )

    callback = CallbackList(callbacks)

    return callback
