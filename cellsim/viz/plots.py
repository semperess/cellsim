"""Static plots for simulations and their metric histories.

All functions use the matplotlib object-oriented API, accept an optional
``ax`` to draw on, return the ``Axes`` they drew on and never call
``plt.show()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from ..core.base import Simulation
from ..models import ElementaryCA, GameOfLife, Schelling, SIRGrid

__all__ = ["plot_state", "plot_history", "plot_elementary", "SIR_COLORS"]

#: Colour-blind-friendly colours of the SIR compartments (Okabe-Ito palette).
SIR_COLORS = {"S": "#0072B2", "I": "#D55E00", "R": "#009E73"}

# (model class, colours indexed by cell value, legend labels or None)
_STYLES: tuple[tuple[type, tuple[str, ...], tuple[str, ...] | None], ...] = (
    (
        SIRGrid,
        (SIR_COLORS["S"], SIR_COLORS["I"], SIR_COLORS["R"]),
        ("Susceptible (S)", "Infected (I)", "Recovered (R)"),
    ),
    (Schelling, ("#F2F2F2", "#0072B2", "#E69F00"), ("Empty", "Type A", "Type B")),
    (GameOfLife, ("#FFFFFF", "#222222"), None),
    (ElementaryCA, ("#FFFFFF", "#222222"), None),
)


def _get_axes(ax: Axes | None) -> Axes:
    """Return ``ax`` after checking its type, or a new Axes if it is None."""
    if ax is None:
        _, ax = plt.subplots()
        return ax
    if not isinstance(ax, Axes):
        raise TypeError(
            f"ax must be a matplotlib Axes or None, got {type(ax).__name__}"
        )
    return ax


def _check_simulation(sim: Any) -> None:
    """Raise TypeError unless ``sim`` is a Simulation."""
    if not isinstance(sim, Simulation):
        raise TypeError(f"sim must be a Simulation, got {type(sim).__name__}")


def _title(sim: Simulation, step: int | None = None) -> str:
    """Return the plot title: model name and step number."""
    step = sim.step_count if step is None else step
    return f"{type(sim).__name__}, step {step}"


def _as_image(state: np.ndarray) -> np.ndarray:
    """Return a 2D array for imshow; a 1D state becomes a one-row strip."""
    if state.ndim == 1:
        return state[np.newaxis, :]
    return state


def plot_state(sim: Simulation, ax: Axes | None = None) -> Axes:
    """Draw the current grid of a simulation.

    Colours depend on the model. ``SIRGrid`` uses blue (susceptible), orange
    (infected) and green (recovered); ``Schelling`` uses light grey (empty),
    blue (type A) and yellow (type B); both get a legend that explains the
    colours. ``GameOfLife`` and ``ElementaryCA`` are black on white. Other
    simulations are drawn with the ``viridis`` colormap and a colour bar. A
    one-dimensional state is drawn as a single-row strip (use
    :func:`plot_elementary` for the whole history of an elementary automaton).

    Parameters
    ----------
    sim : Simulation
        The simulation to draw. It is not modified.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the drawing.

    Raises
    ------
    TypeError
        If ``sim`` is not a ``Simulation`` or ``ax`` is not an ``Axes``.
    ValueError
        If the state of ``sim`` is not one- or two-dimensional.

    Examples
    --------
    >>> from cellsim import SIRGrid
    >>> sim = SIRGrid((20, 20), beta=0.3, gamma=0.1, seed=1)
    >>> ax = plot_state(sim)
    >>> ax.get_title()
    'SIRGrid, step 0'
    >>> [text.get_text() for text in ax.get_legend().get_texts()]
    ['Susceptible (S)', 'Infected (I)', 'Recovered (R)']
    >>> plt.close(ax.figure)
    """
    _check_simulation(sim)
    state = sim.state
    if state.ndim not in (1, 2):
        raise ValueError(
            f"sim.state must be 1D or 2D to be plotted, got {state.ndim}D"
        )
    image = _as_image(state)
    ax = _get_axes(ax)
    style = next((s for s in _STYLES if isinstance(sim, s[0])), None)
    aspect = "equal" if image.shape[0] > 1 else "auto"
    if style is None:
        picture = ax.imshow(
            image, cmap="viridis", interpolation="nearest", aspect=aspect
        )
        ax.figure.colorbar(picture, ax=ax)
    else:
        _, colors, labels = style
        norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors))
        ax.imshow(
            image,
            cmap=ListedColormap(colors),
            norm=norm,
            interpolation="nearest",
            aspect=aspect,
        )
        if labels is not None:
            handles = [
                Patch(facecolor=color, edgecolor="0.4", label=label)
                for color, label in zip(colors, labels)
            ]
            ax.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                borderaxespad=0.0,
            )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(_title(sim))
    return ax


def plot_history(
    df: pd.DataFrame,
    columns: Sequence[str] | str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot metric time series from a history frame.

    The columns named ``S``, ``I`` and ``R`` use the same colours as
    :func:`plot_state`, so epidemic curves and grids match.

    Parameters
    ----------
    df : pandas.DataFrame
        A frame such as the one from
        :func:`cellsim.analysis.stats.history_to_frame`; the index is the
        horizontal axis.
    columns : sequence of str or str, optional
        Columns to draw; all columns by default.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with one line per column. A legend is added when more than
        one column is drawn.

    Raises
    ------
    TypeError
        If ``df`` is not a DataFrame, ``columns`` is not a sequence of column
        names, a chosen column is not numeric, or ``ax`` is not an ``Axes``.
    ValueError
        If ``df`` is empty, ``columns`` is empty or names a missing column.

    Examples
    --------
    >>> from cellsim import SIRGrid, history_to_frame
    >>> sim = SIRGrid((20, 20), beta=0.3, gamma=0.1, seed=1)
    >>> sim.step(10)
    >>> ax = plot_history(history_to_frame(sim), columns=["S", "I"])
    >>> len(ax.lines)
    2
    >>> ax.get_xlabel()
    'step'
    >>> plt.close(ax.figure)
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df).__name__}")
    if df.empty:
        raise ValueError("df must not be empty")
    if columns is None:
        columns = list(df.columns)
    elif isinstance(columns, str):
        columns = [columns]
    elif isinstance(columns, (list, tuple, pd.Index, np.ndarray)):
        columns = list(columns)
    else:
        raise TypeError(
            f"columns must be a sequence of column names, got {type(columns).__name__}"
        )
    if not columns:
        raise ValueError("columns must not be empty")
    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise ValueError(f"columns not found in df: {missing}")
    if not all(pd.api.types.is_numeric_dtype(df[name]) for name in columns):
        raise TypeError("the plotted columns must be numeric")

    ax = _get_axes(ax)
    for name in columns:
        ax.plot(df.index, df[name], label=str(name), color=SIR_COLORS.get(name))
    ax.set_xlabel(df.index.name or "step")
    ax.grid(alpha=0.3)
    if len(columns) > 1:
        ax.set_ylabel("value")
        ax.legend()
    else:
        ax.set_ylabel(str(columns[0]))
    return ax


def plot_elementary(ca: ElementaryCA, ax: Axes | None = None) -> Axes:
    """Draw the space-time diagram of an elementary cellular automaton.

    Every row of the image is one generation (time runs downwards); live
    cells are black.

    Parameters
    ----------
    ca : ElementaryCA
        The automaton; all rows computed so far are drawn.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the diagram.

    Raises
    ------
    TypeError
        If ``ca`` is not an ``ElementaryCA`` or ``ax`` is not an ``Axes``.

    Examples
    --------
    >>> from cellsim import ElementaryCA
    >>> ca = ElementaryCA(41, rule=90, steps=20)
    >>> ax = plot_elementary(ca)
    >>> ax.get_title()
    'ElementaryCA, rule 90'
    >>> ax.images[0].get_array().shape
    (21, 41)
    >>> plt.close(ax.figure)
    """
    if not isinstance(ca, ElementaryCA):
        raise TypeError(f"ca must be an ElementaryCA, got {type(ca).__name__}")
    ax = _get_axes(ax)
    ax.imshow(
        ca.rows,
        cmap="Greys",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xlabel("cell")
    ax.set_ylabel("step")
    ax.set_title(f"ElementaryCA, rule {ca.rule}")
    return ax
