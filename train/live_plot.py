from __future__ import annotations

import time
from stable_baselines3.common.callbacks import BaseCallback


class LiveRewardPlotCallback(BaseCallback):
    """
    Display a live matplotlib plot of evaluation rewards during training.

    The plot is updated whenever the associated hook receives a new reward
    value. This callback is purely visual and does not influence learning.
    """

    def __init__(self, refresh_seconds: float = 0.5) -> None:
        super().__init__()
        self.refresh_seconds = refresh_seconds

        self._enabled = True
        self._plt = None
        self._fig = None
        self._ax = None
        self._line = None
        self._last_redraw = 0.0
        self._points: list[tuple[int, float]] = []
        self._warning_emitted = False

    def _emit_warning(self, message: str) -> None:
        if not self._warning_emitted:
            print(f"[LiveRewardPlot] {message}")
            self._warning_emitted = True

    def _setup_plot(self) -> None:
        if not self._enabled:
            return
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover - best effort guard rail
            self._enabled = False
            self._emit_warning(
                "Disabled live plotting (matplotlib unavailable or failed to init). "
                f"Details: {exc}"
            )
            return

        try:
            plt.ion()
            fig, ax = plt.subplots()
        except Exception as exc:  # pragma: no cover - best effort guard rail
            self._enabled = False
            self._emit_warning(
                "Disabled live plotting (could not open interactive figure). "
                f"Details: {exc}"
            )
            return

        self._plt = plt
        self._fig = fig
        self._ax = ax
        (self._line,) = ax.plot([], [], label="Mean reward")
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Reward")
        ax.set_title("Evaluation reward (live)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        self._last_redraw = time.monotonic()

    def _on_training_start(self) -> None:
        self._setup_plot()

    def push_reward(self, timestep: int, reward: float) -> None:
        """
        Receive a new (timestep, reward) pair and schedule a redraw.

        This method is intended to be passed as a hook to the MLflow callback.
        """
        if not self._enabled:
            return
        if self._line is None:
            self._setup_plot()
        if self._line is None:
            return
        self._points.append((timestep, reward))
        now = time.monotonic()
        if now - self._last_redraw >= self.refresh_seconds:
            self._redraw()
            self._last_redraw = now

    def _redraw(self) -> None:
        if not self._enabled or self._line is None or self._fig is None:
            return
        timesteps, rewards = zip(*self._points) if self._points else ([], [])
        self._line.set_data(timesteps, rewards)
        assert self._ax is not None  # for mypy
        self._ax.relim()
        self._ax.autoscale_view()
        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()

    def _on_step(self) -> bool:
        if self._enabled and self._fig is not None:
            self._fig.canvas.flush_events()
        return True

    def _on_training_end(self) -> None:
        if not self._enabled or self._plt is None:
            return
        if self._points:
            self._redraw()
        self._plt.ioff()
        # Keep the window open after training; non-blocking so the script can exit.
        self._plt.show(block=False)
