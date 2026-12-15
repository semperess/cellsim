"""Conway's Game of Life with configurable birth/survival rules."""

from __future__ import annotations

import re

import numpy as np

from ..core.base import Simulation
from ..core.validation import validate_choice, validate_probability, validate_shape
from ._grid import count_neighbours

__all__ = ["GameOfLife", "PATTERNS"]

_BOUNDARIES = ("wrap", "fixed")
_RULE_RE = re.compile(r"B([0-8]*)/S([0-8]*)")


def _from_text(rows: tuple[str, ...]) -> np.ndarray:
    """Convert rows of '#' (alive) and '.' (dead) into a read-only array."""
    grid = np.array([[ch == "#" for ch in row] for row in rows], dtype=np.uint8)
    grid.setflags(write=False)
    return grid


#: Built-in patterns: name -> small 2D array (1 = alive).
PATTERNS: dict[str, np.ndarray] = {
    "glider": _from_text((".#.", "..#", "###")),
    "blinker": _from_text(("###",)),
    "pulsar": _from_text(
        (
            "..###...###..",
            ".............",
            "#....#.#....#",
            "#....#.#....#",
            "#....#.#....#",
            "..###...###..",
            ".............",
            "..###...###..",
            "#....#.#....#",
            "#....#.#....#",
            "#....#.#....#",
            ".............",
            "..###...###..",
        )
    ),
}


def _parse_rule(rule: object) -> tuple[np.ndarray, np.ndarray]:
    """Parse a 'B3/S23' string into birth and survival lookup tables."""
    if not isinstance(rule, str):
        raise TypeError(f"rule must be a str, got {type(rule).__name__}")
    match = _RULE_RE.fullmatch(rule.strip().upper())
    if match is None:
        raise ValueError(
            f"rule must look like 'B3/S23' (digits 0-8 after B and S), got {rule!r}"
        )
    tables = []
    for digits in match.groups():
        table = np.zeros(9, dtype=bool)
        table[[int(digit) for digit in digits]] = True
        tables.append(table)
    return tables[0], tables[1]


def _validate_initial_state(
    value: object, name: str, shape: tuple[int, ...]
) -> np.ndarray:
    """Check a 0/1 grid of the given shape and return a private uint8 copy."""
    if not isinstance(value, (np.ndarray, list)):
        raise TypeError(
            f"{name} must be a 2D numpy array or nested list of 0/1, "
            f"got {type(value).__name__}"
        )
    try:
        grid = np.asarray(value)
    except ValueError as error:  # ragged nested list
        raise ValueError(f"{name} must be a rectangular 2D grid: {error}") from None
    if grid.dtype.kind not in "biuf":
        raise TypeError(
            f"{name} must contain only the numbers 0 and 1, "
            f"got elements of dtype {grid.dtype}"
        )
    if grid.shape != shape:
        raise ValueError(
            f"{name} must have shape {shape} to match shape, got {grid.shape}"
        )
    if not np.isin(grid, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1 values")
    return grid.astype(np.uint8)


class GameOfLife(Simulation):
    """Conway's Game of Life on a 2D grid, with a configurable B/S rule.

    Cells are ``1`` (alive) or ``0`` (dead). A dead cell becomes alive if its
    number of live neighbours (Moore neighbourhood, 8 cells) is in the *birth*
    set; a live cell stays alive if that number is in the *survival* set.
    Neighbours are counted with vectorised numpy operations.

    Parameters
    ----------
    shape : tuple of int
        Grid shape ``(rows, columns)``; two positive integers.
    density : float, optional
        Probability that a cell is alive in the random initial state. Ignored
        when ``initial_state`` is given.
    rule : str, optional
        Rule in ``"B<digits>/S<digits>"`` notation, digits 0-8
        (case-insensitive). The default ``"B3/S23"`` is Conway's rule.
    boundary : {"wrap", "fixed"}, optional
        ``"wrap"`` makes the grid a torus; ``"fixed"`` treats everything
        outside the grid as dead.
    seed : int, optional
        Seed of the random generator.
    initial_state : numpy.ndarray or list of list of int, optional
        Explicit starting grid of 0 (dead) and 1 (alive) with exactly the
        given ``shape``. When given, ``density`` and random initialisation
        are ignored, and :meth:`reset` restores this grid. The grid is
        copied, so later changes to the argument have no effect.

    Raises
    ------
    TypeError
        If an argument has the wrong type (``rule`` not a string, ``density``
        not a number, ``shape`` not a tuple of integers, ``initial_state``
        not an array or list of numbers, ...).
    ValueError
        If ``shape`` is not two-dimensional, ``density`` is outside [0, 1],
        ``rule`` is malformed, ``boundary`` is unknown, or ``initial_state``
        has a different shape or contains values other than 0 and 1.

    Examples
    --------
    >>> sim = GameOfLife((10, 10), density=0.4, seed=1)
    >>> sim.step(5)
    >>> sim.step_count
    5
    >>> sorted(sim.metrics())
    ['alive', 'density']
    >>> GameOfLife((10, 10), rule="B3S23")
    Traceback (most recent call last):
        ...
    ValueError: rule must look like 'B3/S23' (digits 0-8 after B and S), got 'B3S23'

    A hand-drawn 5x5 starting pattern (a blinker) instead of a random grid:

    >>> drawn = [
    ...     [0, 0, 0, 0, 0],
    ...     [0, 0, 0, 0, 0],
    ...     [0, 1, 1, 1, 0],
    ...     [0, 0, 0, 0, 0],
    ...     [0, 0, 0, 0, 0],
    ... ]
    >>> sim = GameOfLife((5, 5), initial_state=drawn)
    >>> sim.step()
    >>> sim.state[:, 2].tolist()
    [0, 1, 1, 1, 0]
    >>> sim.reset()
    >>> sim.state[2].tolist()
    [0, 1, 1, 1, 0]
    >>> GameOfLife((5, 5), initial_state=[[0, 1], [1, 0]])
    Traceback (most recent call last):
        ...
    ValueError: initial_state must have shape (5, 5) to match shape, got (2, 2)
    """

    _pattern: np.ndarray | None = None

    def __init__(
        self,
        shape: tuple[int, int],
        density: float = 0.3,
        rule: str = "B3/S23",
        boundary: str = "wrap",
        seed: int | None = None,
        initial_state: np.ndarray | list[list[int]] | None = None,
    ) -> None:
        shape = validate_shape(shape, "shape", ndim=2)
        self._density = validate_probability(density, "density")
        if initial_state is not None:
            self._pattern = _validate_initial_state(
                initial_state, "initial_state", shape
            )
        self._birth, self._survive = _parse_rule(rule)
        self._rule = (
            "B" + "".join(str(i) for i in np.flatnonzero(self._birth))
            + "/S" + "".join(str(i) for i in np.flatnonzero(self._survive))
        )
        self._boundary = validate_choice(boundary, "boundary", _BOUNDARIES)
        super().__init__(shape, seed)

    @classmethod
    def from_pattern(
        cls,
        name: str,
        shape: tuple[int, int],
        rule: str = "B3/S23",
        boundary: str = "wrap",
        seed: int | None = None,
    ) -> GameOfLife:
        """Create a simulation whose initial state is a built-in pattern.

        The pattern is placed in the middle of an otherwise empty grid.
        :meth:`reset` returns to this same starting grid.

        Parameters
        ----------
        name : {"glider", "blinker", "pulsar"}
            Pattern name.
        shape : tuple of int
            Grid shape ``(rows, columns)``; it must be able to hold the
            pattern.
        rule, boundary, seed
            Same meaning as in the constructor.

        Returns
        -------
        GameOfLife
            A new simulation at step 0.

        Raises
        ------
        TypeError
            If ``name`` is not a string or ``shape`` is not a tuple of ints.
        ValueError
            If ``name`` is unknown, or ``shape`` is smaller than the pattern.

        Examples
        --------
        >>> sim = GameOfLife.from_pattern("blinker", (5, 5))
        >>> sim.state[2].tolist()
        [0, 1, 1, 1, 0]
        >>> sim.step()
        >>> sim.state[:, 2].tolist()
        [0, 1, 1, 1, 0]
        >>> GameOfLife.from_pattern("spaceship", (5, 5))
        Traceback (most recent call last):
            ...
        ValueError: name must be one of 'glider', 'blinker', 'pulsar', got 'spaceship'
        """
        name = validate_choice(name, "name", tuple(PATTERNS))
        shape = validate_shape(shape, "shape", ndim=2)
        pattern = PATTERNS[name]
        rows, cols = pattern.shape
        if rows > shape[0] or cols > shape[1]:
            raise ValueError(
                f"shape {shape} is too small for pattern {name!r} "
                f"of size {(rows, cols)}"
            )
        grid = np.zeros(shape, dtype=np.uint8)
        top, left = (shape[0] - rows) // 2, (shape[1] - cols) // 2
        grid[top : top + rows, left : left + cols] = pattern
        sim = cls(shape, density=0.0, rule=rule, boundary=boundary, seed=seed)
        sim._pattern = grid
        sim.reset()
        return sim

    def _initial_state(self) -> np.ndarray:
        """Return the stored initial grid or a random grid of the given density."""
        if self._pattern is not None:
            return self._pattern.copy()
        return (self._rng.random(self._shape) < self._density).astype(np.uint8)

    def _step(self) -> None:
        """Apply the birth/survival rule to every cell at once."""
        counts = count_neighbours(self._state, self._boundary)
        alive = self._state.astype(bool)
        self._state = np.where(
            alive, self._survive[counts], self._birth[counts]
        ).astype(np.uint8)

    def metrics(self) -> dict[str, float]:
        """Return statistics of the current grid.

        Returns
        -------
        dict of str to float
            ``alive``: number of live cells; ``density``: fraction of live
            cells.

        Examples
        --------
        >>> sim = GameOfLife.from_pattern("glider", (10, 10))
        >>> sim.metrics()
        {'alive': 5.0, 'density': 0.05}
        """
        alive = float(self._state.sum())
        return {"alive": alive, "density": alive / self._state.size}

    @property
    def rule(self) -> str:
        """str: the rule in normalised ``"B.../S..."`` notation.

        Examples
        --------
        >>> GameOfLife((5, 5), rule="b23/s3").rule
        'B23/S3'
        """
        return self._rule

    @property
    def boundary(self) -> str:
        """str: the boundary mode, ``"wrap"`` or ``"fixed"``.

        Examples
        --------
        >>> GameOfLife((5, 5), boundary="fixed").boundary
        'fixed'
        """
        return self._boundary