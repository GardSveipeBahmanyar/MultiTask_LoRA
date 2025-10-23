import sys
import numpy as np
from stable_baselines3 import PPO
import gymnasium as gym
import imageio.v2 as iio

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import os

if sys.platform.startswith("linux"):
    # Headless Linux servers often need osmesa or egl
    os.environ.setdefault("MUJOCO_GL", "osmesa")
else:
    os.environ.pop("MUJOCO_GL", None)


def render_gif(
    mt1_name: str,
    model: PPO,
    path: str,
    seed: int | None = None,
    vecnormalize_path: str | None = None,
):
    """
    Roll out the current policy and save an animated GIF of the episode.

    Parameters
    ----------
    mt1_name : str
        MT1 task name to render (e.g., "lever-pull-v3").
    model : PPO
        Trained or training PPO model used to generate actions.
    path : str
        Output file path for the GIF.
    """
    # Build a single-env VecEnv so we can apply VecNormalize stats if provided
    def make_single():
        return gym.make(
            "Meta-World/MT1",
            env_name=mt1_name,
            render_mode="rgb_array",
            camera_name="corner",
        )

    vec_env = DummyVecEnv([make_single])
    # Load VecNormalize statistics if available for consistent observation scaling
    if vecnormalize_path and os.path.exists(vecnormalize_path):
        try:
            vec_env = VecNormalize.load(vecnormalize_path, vec_env)
            vec_env.training = False  # evaluation mode
            vec_env.norm_reward = True
        except Exception:
            pass

    # Seed the underlying env deterministically if provided
    if seed is not None:
        try:
            vec_env.env_method("reset", seed=seed, indices=0)
        except Exception:
            pass
    obs = vec_env.reset()

    frames = []
    # Access the base environment for rendering frames
    try:
        base_env = vec_env.venv.envs[0]  # type: ignore[attr-defined]
    except Exception:
        base_env = None

    for _ in range(150):
        # Deterministic policy actions; obs is already normalized by VecNormalize when present
        # If obs is vectorized (1, obs_dim), pass obs[0] to predict
        obs_single = obs[0] if isinstance(obs, np.ndarray) and obs.ndim >= 2 else obs
        obs_arr = np.asarray(obs_single)
        action, _ = model.predict(obs_arr, deterministic=True)
        # Step through the vec env, expanding action to batch dimension if needed
        action_vec = action if isinstance(action, np.ndarray) and action.ndim > 1 else np.array([action])
        obs, reward, done, info = vec_env.step(action_vec)
        # Render from the base gym env for visuals
        if base_env is not None:
            try:
                frame = base_env.render()
                frames.append(np.rot90(frame, 2))  # type: ignore[arg-type]
            except Exception:
                pass
        # Handle termination
        if isinstance(done, np.ndarray):
            if done[0]:
                break
        elif done:
            break

    vec_env.close()
    if frames:
        iio.mimsave(path, frames, fps=20, loop=0)


class RenderGifCallback(BaseCallback):
    """
    Stable-Baselines3 callback that periodically renders a GIF of the agent.

    A GIF is written every `n_steps` environment steps by calling `render_gif`.
    """

    def __init__(
        self,
        mt1_name: str,
        save_path: str,
        n_steps: int = 10000,
        verbose: int = 0,
        enabled: bool = True,
    ):
        """
        Parameters
        ----------
        mt1_name : str
            MT1 task name to render.
        save_path : str
            Destination path for the generated GIF.
        n_steps : int, default 10000
            Interval, in environment steps, between GIF renders.
        verbose : int, default 0
            Verbosity level for the base callback.
        """
        super().__init__(verbose)
        self.mt1_name = mt1_name
        self.save_path = save_path
        self.n_steps = n_steps
        self.enabled = enabled

    def _on_step(self) -> bool:
        """
        If the current step count is a multiple of `n_steps`, render and save a GIF.

        Returns
        -------
        bool
            Always returns True to continue training.
        """
        if self.num_timesteps % self.n_steps == 0 and self.enabled:
            render_gif(self.mt1_name, self.model, self.save_path)  # type: ignore
        return True
