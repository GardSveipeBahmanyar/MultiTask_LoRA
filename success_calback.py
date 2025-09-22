import mlflow
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EvalSuccessRateCallback(BaseCallback):
    """
    Periodically evaluate the policy and record average success rate.

    For Meta-World tasks that expose `info["success"]` as 0/1, this computes the
    per-episode success as the last seen success flag and averages over
    `n_eval_episodes`. Optionally supports early stopping when a threshold is met.
    """

    def __init__(
        self,
        eval_env,
        n_eval_episodes=10,
        eval_freq=5000,
        success_threshold=None,
        verbose=1,
        deterministic=True,
    ):
        """
        Parameters
        ----------
        eval_env : gym.Env
            Environment used strictly for evaluation rollouts.
        n_eval_episodes : int, default 10
            Number of episodes per evaluation.
        eval_freq : int, default 5000
            Number of training steps between evaluations.
        success_threshold : float | None, default None
            If set, stop training early once the average success rate reaches this value.
        verbose : int, default 0
            Print evaluation summaries when > 0.
        deterministic : bool, default True
            Use deterministic policy actions during evaluation.
        """
        super().__init__(verbose)
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.success_threshold = success_threshold
        self.deterministic = deterministic

    def _on_step(self) -> bool:
        """
        Run an evaluation when `eval_freq` steps have elapsed and log the success rate.

        Returns
        -------
        bool
            False only when `success_threshold` is set and achieved; True otherwise.
        """
        if self.n_calls % self.eval_freq == 0:
            print("Calculating successrate...")
            episode_successes = []
            for _ in range(self.n_eval_episodes):
                obs, _ = self.eval_env.reset()
                done = False
                trunc = False
                last_success = 0.0
                while not (done or trunc):
                    action, _ = self.model.predict(
                        obs, deterministic=self.deterministic
                    )
                    obs, _, done, trunc, info = self.eval_env.step(action)
                    # Meta-World v3 sets info["success"] as 0/1; record the latest
                    if "success" in info:
                        last_success = float(info["success"])
                episode_successes.append(last_success)

            success_rate = float(np.mean(episode_successes))
            self.logger.record("eval/success_rate", success_rate)
            mlflow.log_metric("success_rate", success_rate, step=self.num_timesteps)

            if self.verbose:
                print(
                    f"[Eval] success_rate={success_rate:.3f} over {self.n_eval_episodes} eps"
                )

            # Optional early stop
            if (
                self.success_threshold is not None
                and success_rate >= self.success_threshold
            ):
                if self.verbose:
                    print(
                        f"Stopping: success_rate {success_rate:.3f} ≥ {self.success_threshold}"
                    )
                return False
        return True
