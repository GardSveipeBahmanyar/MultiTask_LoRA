import random
from typing import List, Optional, Tuple

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


class PolicySwitchingEnv(gym.Wrapper):
    """
    A wrapper that turns a Meta-World environment into a supervisor-training environment.

    - Observation space: identical to the wrapped env's observation space.
    - Action space: Discrete(N), where N = number of available working policies.
    - Step logic: On selection timesteps (controlled by `period`), the supervisor's
      discrete action chooses which pre-trained policy will act. The chosen policy then
      produces the low-level action for the underlying env. On intermediate timesteps,
      the previously selected policy continues to act.

    Reward is the underlying env's reward; termination and info are passed through.
    """

    def __init__(
        self,
        env: gym.Env,
        policies: List[PPO],
        period: int = 1,
    ) -> None:
        super().__init__(env)
        assert len(policies) > 0, "At least one working policy is required"
        self.policies = policies
        self.period = max(1, int(period))
        self.action_space = gym.spaces.Discrete(len(policies))
        self.observation_space = env.observation_space
        self._selected_idx: int = 0
        self._t_since_select: int = 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._selected_idx = 0
        self._t_since_select = 0
        return obs, info

    def _maybe_update_selection(self, supervisor_action: int) -> None:
        if self._t_since_select % self.period == 0:
            # Clamp and set the new selection
            self._selected_idx = int(np.clip(supervisor_action, 0, len(self.policies) - 1))
            self._t_since_select = 0

    def step(self, action: int):
        # Supervisor provides an index; update selection on schedule
        self._maybe_update_selection(action)

        # Get current observation to compute low-level action
        # NOTE: gym.Wrapper.step receives an action; we need the wrapped env's
        # observation to produce the low-level action. We peek via last observation
        # by storing it from reset/previous step. If not stored, we step with a dummy
        # then overwrite action by the selected policy. Simpler: call env.step with
        # the selected policy's action computed from last observation cached.
        # We keep an internal cache of last observation.
        if not hasattr(self, "_last_obs"):
            # Fallback: get observation by performing a zero-action if continuous
            # but since this may not be valid, assume we always have _last_obs set
            pass

        # Compute low-level action using the selected policy
        policy = self.policies[self._selected_idx]
        low_action, _ = policy.predict(self._last_obs, deterministic=True)

        obs, reward, terminated, truncated, info = self.env.step(low_action)
        self._last_obs = obs
        self._t_since_select += 1
        return obs, reward, terminated, truncated, info


def bind_policies_env(env: gym.Env, policies: List[PPO], period: int = 1) -> PolicySwitchingEnv:
    """Helper to wrap an env with policy switching."""
    wrapped = PolicySwitchingEnv(env, policies=policies, period=period)
    # Seed selection randomness if needed
    wrapped._selected_idx = 0
    wrapped._t_since_select = 0
    # Initialize last observation cache
    obs, _ = wrapped.reset()
    wrapped._last_obs = obs
    return wrapped
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Discrete
from typing import List, Optional, Tuple


class PolicySwitchEnv(gym.Env):
    """
    Gym environment that trains a supervisor policy to select among a library
    of pre-trained working policies. The observation space mirrors the underlying
    MetaWorld task's observation. The action space is Discrete(K) where K is the
    number of working policies. At each step, the selected working policy produces
    the control action applied to the underlying env.

    Period parameter controls how often the supervisor can change the working policy.
    period=1: every timestep; period=5: only every 5th step, otherwise reuse previous.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        base_env: gym.Env,
        working_policies: List,
        period: int = 1,
    ):
        super().__init__()
        assert period >= 1, "period must be >= 1"
        assert len(working_policies) >= 1, "Need at least one working policy"
        self.base_env = base_env
        self.working_policies = working_policies
        self.period = int(period)
        self.action_space = Discrete(len(working_policies))
        self.observation_space = base_env.observation_space
        self._current_policy_idx = 0
        self._step_count = 0
        self._last_obs = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.base_env.reset(seed=seed, options=options)
        self._step_count = 0
        self._last_obs = obs
        # Initialize to first policy by default
        self._current_policy_idx = 0
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        # Update selected working policy according to period
        if (self._step_count % self.period) == 0:
            if isinstance(action, (np.integer, int)):
                self._current_policy_idx = int(action) % len(self.working_policies)
            else:
                self._current_policy_idx = int(np.asarray(action).item()) % len(self.working_policies)

        # Let selected working policy produce control given current observation
        policy = self.working_policies[self._current_policy_idx]
        # SB3 predict returns (action, state) with `deterministic` option
        act, _ = policy.predict(self._last_obs, deterministic=True)
        obs, reward, terminated, truncated, info = self.base_env.step(act)
        self._last_obs = obs
        self._step_count += 1
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        return self.base_env.render()

    def close(self):
        self.base_env.close()
