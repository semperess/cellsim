"""Organic smoothing of cell grids with metaballs and marching squares.

Instead of drawing one square per cell, :func:`plot_organic` treats every
selected cell as a soft *metaball*: the grid is convolved with a Gaussian
kernel and the iso-contour of the resulting scalar field is drawn with
matplotlib's marching-squares implementation. Cells that touch or are close
to each other therefore fuse into smooth, biological-looking shapes, similar
to cells under a microscope or droplets of mercury.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, is_color_like
from scipy.ndimage import gaussian_filter

from ..core.base import Simulation
from ..core.validation import (
    validate_choice,
    validate_non_negative_number,
    validate_positive_number,
    validate_probability,
)
from ..models import GameOfLife, Schelling, SIRGrid
from .plots import SIR_COLORS, _check_simulation, _get_axes, _title

__all__ = ["metaball_field", "plot_organic"]

_BOUNDARIES = ("wrap", "constant")


def _is_number(value: object) -> bool:
    """Return True for real numbers, excluding booleans."""
    return isinstance(value, Real) and not isinstance(value, bool)


def _value_set(value: object) -> set[float] | None:
    """Normalise the ``value`` argument to a set of numbers or ``None``."""
    if value is None:
        return None
    if _is_number(value):
        return {float(value)}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        items = list(value)
        if not items:
            raise ValueError("value must not be empty")
        if not all(_is_number(item) for item in items):
            raise TypeError("value must contain only numbers")
        return {float(item) for item in items}
    raise TypeError(
        "value must be a number, a sequence of numbers or None, "
        f"got {type(value).__name__}"
    )


def _selection_mask(state: np.ndarray, value: object) -> np.ndarray:
    """Return the boolean mask of the selected cell values."""
    values = _value_set(value)
    return state != 0 if values is None else np.isin(state, list(values))


def _get_cmap(cmap: str | Colormap) -> Colormap:
    """Return a matplotlib colormap from a name or a Colormap object."""
    if isinstance(cmap, Colormap):
        return cmap
    if not isinstance(cmap, str):
        raise TypeError(f"cmap must be a str or Colormap, got {type(cmap).__name__}")
    try:
        return matplotlib.colormaps[cmap]
    except KeyError:
        raise ValueError(
            f"cmap must be a known matplotlib colormap, got {cmap!r}"
        ) from None


def _validate_age(age: object, shape: tuple[int, int]) -> np.ndarray:
    """Check a 2D age grid and return it as a private float array."""
    array = np.asarray(age)
    if array.ndim != 2:
        raise ValueError(f"age must be 2D, got {array.ndim}D")
    if array.shape != shape:
        raise ValueError(f"age must have shape {shape}, got {array.shape}")
    if array.dtype.kind not in "biuf":
        raise TypeError(
            "age must contain numeric values, "
            f"got elements of dtype {array.dtype}"
        )
    if not np.isfinite(array).all():
        raise ValueError("age must contain only finite values")
    if (array < 0).any():
        raise ValueError("age must contain only non-negative values")
    return array.astype(float)


def metaball_field(
    state: np.ndarray | Sequence[Sequence[float]],
    sigma: float = 1.0,
    value: float | Sequence[float] | None = None,
    boundary: str = "wrap",
) -> np.ndarray:
    """Return the normalised metaball field of a two-dimensional cell grid.

    Every selected cell contributes a Gaussian metaball to the field. The
    field is divided by the peak value of a single isolated cell, so one
    isolated cell reaches ``1.0`` at its centre and the same ``level`` works
    for every grid size and ``sigma``.

    Parameters
    ----------
    state : numpy.ndarray or sequence of sequence of numbers
        Two-dimensional grid of cell values, for example ``sim.state``.
    sigma : float, optional
        Standard deviation of the Gaussian kernel in cells; positive.
        Larger values give larger, smoother and more strongly merged shapes.
    value : float, sequence of float or None, optional
        Cell value or values that act as metaballs. ``None`` (the default)
        selects every non-zero cell, which is the natural choice for binary
        grids such as the Game of Life.
    boundary : {"wrap", "constant"}, optional
        How the field is continued outside the grid. ``"wrap"`` treats the
        grid as a torus, so cells on opposite edges merge; ``"constant"``
        treats everything outside the grid as empty.

    Returns
    -------
    numpy.ndarray
        A float array with the same shape as ``state``. A cell in the middle
        of a large grid has a peak of ``1.0``; touching cells add up and can
        exceed ``1.0``.

    Raises
    ------
    TypeError
        If ``state`` is not numeric or boolean, or ``value`` is not a number,
        a sequence of numbers or ``None``.
    ValueError
        If ``state`` is not two-dimensional, ``sigma`` is not positive,
        ``value`` is an empty sequence, or ``boundary`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> grid = np.zeros((9, 9), dtype=int)
    >>> grid[4, 4] = 1
    >>> field = metaball_field(grid)
    >>> field.shape
    (9, 9)
    >>> round(float(field[4, 4]), 6)
    1.0
    >>> bool(field[0, 0] < 0.01)
    True

    Two touching cells add up, which is what makes their contours merge:

    >>> grid[4, 5] = 1
    >>> bool(metaball_field(grid)[4, 4] > 1.0)
    True
    """
    try:
        grid = np.asarray(state)
    except ValueError as error:  # ragged nested list
        raise ValueError(f"state must be a rectangular 2D grid: {error}") from None
    if grid.ndim != 2:
        raise ValueError(f"state must be 2D, got {grid.ndim}D")
    if grid.dtype.kind not in "biuf":
        raise TypeError(
            "state must contain numeric or boolean values, "
            f"got elements of dtype {grid.dtype}"
        )
    sigma = validate_positive_number(sigma, "sigma")
    boundary = validate_choice(boundary, "boundary", _BOUNDARIES)
    mask = _selection_mask(grid, value)
    field = gaussian_filter(mask.astype(float), sigma=sigma, mode=boundary)
    delta = np.zeros(grid.shape)
    delta[grid.shape[0] // 2, grid.shape[1] // 2] = 1.0
    peak = float(gaussian_filter(delta, sigma=sigma, mode=boundary).max())
    return field / peak


def _default_value(sim: Simulation) -> float | None:
    """Return the cell value that represents the living cells of a model."""
    if isinstance(sim, (GameOfLife, SIRGrid)):
        return 1.0
    return None


def _default_color(sim: Simulation) -> str:
    """Return a readable fill colour for the living cells of a model."""
    if isinstance(sim, SIRGrid):
        return SIR_COLORS["I"]
    if isinstance(sim, Schelling):
        return "#0072B2"
    if isinstance(sim, GameOfLife):
        return "#222222"
    return "#0072B2"


def plot_organic(
    sim: Simulation,
    ax: Axes | None = None,
    sigma: float = 1.0,
    level: float = 0.7,
    value: float | Sequence[float] | None = None,
    color: str | None = None,
    boundary: str = "wrap",
    age: np.ndarray | Sequence[Sequence[float]] | None = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool = True,
) -> Axes:
    """Draw the living cells of a simulation as smooth metaball shapes.

    The cell grid is converted to a metaball field with
    :func:`metaball_field` and the field is drawn with filled contours and a
    thin outline (marching squares), so touching cells merge into continuous
    organic shapes instead of a pixel grid.

    By default the living cells are value ``1`` for :class:`GameOfLife` and
    :class:`SIRGrid` (alive and infected cells respectively) and every
    non-zero cell for other models such as :class:`Schelling`. The fill colour
    follows the model palette: dark grey for the Game of Life, the infected
    orange for SIR and blue for Schelling.

    Three colour modes are available:

    * ``age=None`` and ``cmap=None`` (the default): a solid fill in ``color``;
    * ``age=None`` and ``cmap`` given: a gradient coloured by the local cell
      density of the metaball field;
    * ``age`` given: a gradient coloured by the smoothed age of the cells,
      which is useful for showing when cells appeared or how long they have
      been alive. ``cmap`` defaults to ``"plasma"`` in this mode.

    Parameters
    ----------
    sim : Simulation
        The simulation to draw. It is not modified.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.
    sigma : float, optional
        Standard deviation of the Gaussian metaball kernel in cells;
        positive. Larger values make the shapes larger and more strongly
        merged.
    level : float, optional
        Iso-contour level as a fraction of the peak of one isolated cell,
        strictly between 0 and 1. Lower values make the shapes larger and
        merge cells that are farther apart; higher values make them tighter.
    value : float, sequence of float or None, optional
        Cell value or values to draw. ``None`` uses the model default
        described above.
    color : str or None, optional
        Any matplotlib colour. In solid mode it fills the shapes; in gradient
        mode it is used for the outline. ``None`` uses the model colour for a
        solid fill and black for a gradient outline.
    boundary : {"wrap", "constant"}, optional
        How the field is continued outside the grid; see
        :func:`metaball_field`.
    age : numpy.ndarray or sequence of sequence of float, optional
        Two-dimensional array with the same shape as ``sim.state`` and
        non-negative finite values for every cell. Only the values of the
        selected cells are used. A typical value is the current step minus the
        step at which the cell appeared (its age); the function smooths it
        over the metaballs so the colour changes gradually inside each shape.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for a gradient. ``None`` gives a solid fill unless ``age``
        is given, in which case ``"plasma"`` is used.
    vmin, vmax : float, optional
        Lower and upper colour limits of a gradient; non-negative and
        ``vmin < vmax`` when both are given. They default to the range of the
        drawn scalar field.
    colorbar : bool, optional
        Whether to add a colour bar in gradient mode. Set it to ``False`` when
        drawing many frames of an animation and add one colour bar yourself.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the organic drawing.

    Raises
    ------
    TypeError
        If ``sim`` is not a ``Simulation``, ``ax`` is not an ``Axes``,
        ``color`` is not a string, ``age`` is not numeric, ``cmap`` is not a
        string or a ``Colormap``, ``colorbar`` is not a bool or ``value`` has
        the wrong type.
    ValueError
        If ``sigma`` is not positive, ``level`` is not strictly between 0
        and 1, ``color`` or ``cmap`` is unknown, ``age`` has the wrong shape
        or contains negative or non-finite values, ``vmin`` or ``vmax`` is
        invalid, ``value`` is an empty sequence, ``boundary`` is unknown or
        the state of ``sim`` is not two-dimensional.

    Examples
    --------
    >>> from cellsim import GameOfLife
    >>> sim = GameOfLife.from_pattern("glider", (12, 12))
    >>> ax = plot_organic(sim)
    >>> ax.get_title()
    'GameOfLife, step 0'
    >>> len(ax.collections)
    2
    >>> import matplotlib.pyplot as plt
    >>> plt.close(ax.figure)

    A density gradient and an age gradient:

    >>> ax = plot_organic(sim, cmap="viridis")
    >>> len(ax.figure.axes)  # plot and colour bar
    2
    >>> plt.close(ax.figure)
    >>> import numpy as np
    >>> ages = np.zeros(sim.shape)
    >>> ages[sim.state == 1] = np.arange(1, 6)
    >>> ax = plot_organic(sim, age=ages, cmap="turbo")
    >>> len(ax.figure.axes)
    2
    >>> plt.close(ax.figure)
    """
    _check_simulation(sim)
    sigma = validate_positive_number(sigma, "sigma")
    level = validate_probability(level, "level")
    if not 0 < level < 1:
        raise ValueError(f"level must be strictly between 0 and 1, got {level}")
    boundary = validate_choice(boundary, "boundary", _BOUNDARIES)
    if not isinstance(colorbar, bool):
        raise TypeError(f"colorbar must be a bool, got {type(colorbar).__name__}")
    color_given = color is not None
    if value is None:
        value = _default_value(sim)
    if color is None:
        color = _default_color(sim)
    elif not isinstance(color, str):
        raise TypeError(f"color must be a str or None, got {type(color).__name__}")
    if not is_color_like(color):
        raise ValueError(f"color must be a valid matplotlib colour, got {color!r}")
    state = sim.state
    if age is not None:
        age = _validate_age(age, state.shape)
    if cmap is None:
        cmap_object = _get_cmap("plasma") if age is not None else None
    else:
        cmap_object = _get_cmap(cmap)
    vmin = None if vmin is None else validate_non_negative_number(vmin, "vmin")
    vmax = None if vmax is None else validate_non_negative_number(vmax, "vmax")
    if vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError(f"vmin must be less than vmax, got {vmin} and {vmax}")
    ax = _get_axes(ax)

    field = metaball_field(state, sigma=sigma, value=value, boundary=boundary)
    rows, cols = field.shape
    padded = np.pad(field, 1)
    y = np.arange(-1, rows + 1)
    x = np.arange(-1, cols + 1)
    top = float(padded.max())
    outline = color if color_given else "black"

    if top > level:
        if age is not None:
            mask = _selection_mask(state, value)
            raw = gaussian_filter(mask.astype(float), sigma=sigma, mode=boundary)
            weighted = gaussian_filter(mask * age, sigma=sigma, mode=boundary)
            age_field = weighted / np.maximum(raw, np.finfo(float).eps)
            age_field[field < level] = np.nan
            padded_age = np.pad(age_field, 1, constant_values=np.nan)
            valid = padded_age[np.isfinite(padded_age)]
            if valid.size:
                lo = float(valid.min()) if vmin is None else vmin
                hi = float(valid.max()) if vmax is None else vmax
                if hi <= lo:
                    ax.contourf(
                        x, y, padded, levels=[level, top], colors=[cmap_object(0.5)]
                    )
                    ax.contour(
                        x, y, padded, levels=[level],
                        colors=[outline], linewidths=0.8,
                    )
                else:
                    levels = np.linspace(lo, hi, 13)
                    artist = ax.contourf(
                        x, y, padded_age, levels=levels,
                        cmap=cmap_object, extend="both",
                    )
                    ax.contour(
                        x, y, padded, levels=[level],
                        colors=[outline], linewidths=0.8,
                    )
                    if colorbar:
                        ax.figure.colorbar(artist, ax=ax, label="age")
        elif cmap_object is not None:
            lo = level if vmin is None else vmin
            hi = top if vmax is None else vmax
            if hi <= lo:
                hi = lo + 1e-9
            levels = np.linspace(lo, hi, 20)
            artist = ax.contourf(
                x, y, padded, levels=levels, cmap=cmap_object, extend="both"
            )
            ax.contour(x, y, padded, levels=[level], colors=[outline], linewidths=0.8)
            if colorbar:
                ax.figure.colorbar(artist, ax=ax, label="cell density")
        else:
            ax.contourf(x, y, padded, levels=[level, top], colors=[color])
            ax.contour(x, y, padded, levels=[level], colors=[color], linewidths=0.8)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(_title(sim))
    return ax
