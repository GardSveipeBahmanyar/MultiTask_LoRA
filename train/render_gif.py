import sys
import numpy as np
from stable_baselines3 import PPO
import gymnasium as gym
import imageio.v2 as iio

from stable_baselines3.common.callbacks import BaseCallback
import os

if sys.platform.startswith("linux"):
    # Headless Linux servers often need osmesa or egl
    os.environ.setdefault("MUJOCO_GL", "osmesa")
else:
    os.environ.pop("MUJOCO_GL", None)


def render_gif(mt1_name: str, model: PPO, path: str, seed: int | None = None):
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
    env = gym.make(
        "Meta-World/MT1",
        env_name=mt1_name,
        render_mode="rgb_array",
        camera_name="corner",
    )  # single environment
    frames = []
    if seed is not None:
        obs, info = env.reset(seed=seed)  # reset with a specific seed
    else:
        obs, info = env.reset()  # reset with random seed

    for _ in range(150):
        # Use deterministic actions for rendering while keeping the env seed random
        a, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(a)
        frames.append(np.rot90(env.render(), 2))  # type: ignore

    env.close()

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
