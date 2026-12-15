"""Animations of simulations and GIF export."""

from __future__ import annotations

import os
from pathlib import Path

from matplotlib.animation import Animation, FuncAnimation
from matplotlib.axes import Axes

from ..core.base import Simulation
from ..core.validation import validate_non_negative_int, validate_positive_number
from .plots import _as_image, _check_simulation, _get_axes, _title, plot_state

__all__ = ["animate", "save_gif"]


def animate(
    sim: Simulation,
    steps: int,
    interval: float = 100,
    ax: Axes | None = None,
) -> FuncAnimation:
    """Animate a simulation for a number of steps.

    The current state is drawn with :func:`~cellsim.viz.plots.plot_state`
    (so colours and legends are the same), then the simulation is advanced by
    ``steps`` steps and every state is stored, which makes the animation
    repeatable and safe to save after it has been displayed. The simulation
    is therefore **advanced by** ``steps`` **steps** when this function
    returns. The animation has ``steps + 1`` frames: the starting state and
    one frame per step.

    Parameters
    ----------
    sim : Simulation
        The simulation to animate.
    steps : int
        Number of steps to run; a non-negative integer.
    interval : float, optional
        Delay between frames in milliseconds; positive.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        The animation. Keep a reference to it, otherwise matplotlib may
        garbage-collect it before it is shown or saved.

    Raises
    ------
    TypeError
        If ``sim`` is not a ``Simulation``, ``steps`` is not an integer,
        ``interval`` is not a number or ``ax`` is not an ``Axes``.
    ValueError
        If ``steps`` is negative or ``interval`` is not positive.

    Examples
    --------
    >>> from cellsim import GameOfLife
    >>> sim = GameOfLife.from_pattern("glider", (12, 12))
    >>> anim = animate(sim, steps=8, interval=50)
    >>> type(anim).__name__
    'FuncAnimation'
    >>> sim.step_count
    8
    >>> import matplotlib.pyplot as plt
    >>> plt.close("all")
    """
    _check_simulation(sim)
    steps = validate_non_negative_int(steps, "steps")
    interval = validate_positive_number(interval, "interval")
    ax = _get_axes(ax)

    start = sim.step_count
    plot_state(sim, ax)
    picture = ax.images[-1]
    states = [sim.state]
    states.extend(sim.run(steps))

    def update(frame: int) -> tuple:
        """Show the stored state of one frame."""
        picture.set_data(_as_image(states[frame]))
        ax.set_title(_title(sim, start + frame))
        return (picture,)

    return FuncAnimation(
        ax.figure,
        update,
        frames=len(states),
        interval=interval,
        blit=False,
        repeat=True,
    )


def save_gif(anim: Animation, path: str | os.PathLike[str]) -> Path:
    """Save an animation as a GIF file using the Pillow writer.

    The frame rate follows the ``interval`` of the animation.

    Parameters
    ----------
    anim : matplotlib.animation.Animation
        An animation such as the one returned by :func:`animate`.
    path : str or os.PathLike
        Target file name; it must end with ``.gif`` and its directory must
        exist. An existing file is overwritten.

    Returns
    -------
    pathlib.Path
        The path of the written file.

    Raises
    ------
    TypeError
        If ``anim`` is not an ``Animation`` or ``path`` is not a path.
    ValueError
        If ``path`` does not end with ``.gif``.
    FileNotFoundError
        If the directory of ``path`` does not exist.

    Examples
    --------
    >>> import tempfile
    >>> from cellsim import GameOfLife
    >>> sim = GameOfLife.from_pattern("glider", (10, 10))
    >>> anim = animate(sim, steps=3)
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     saved = save_gif(anim, Path(folder) / "glider.gif")
    ...     print(saved.name, saved.exists())
    glider.gif True
    >>> import matplotlib.pyplot as plt
    >>> plt.close("all")
    """
    if not isinstance(anim, Animation):
        raise TypeError(
            f"anim must be a matplotlib Animation, got {type(anim).__name__}"
        )
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or path-like, got {type(path).__name__}")
    target = Path(path)
    if target.suffix.lower() != ".gif":
        raise ValueError(f"path must end with '.gif', got {str(path)!r}")
    if not target.resolve().parent.is_dir():
        raise FileNotFoundError(
            f"directory does not exist: {target.resolve().parent}"
        )
    anim.save(str(target), writer="pillow")
    return target
