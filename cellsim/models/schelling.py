"""Schelling segregation model."""

from __future__ import annotations

import numpy as np

from ..core.base import Simulation
from ..core.validation import validate_probability, validate_shape
from ._grid import count_neighbours

__all__ = ["Schelling"]

EMPTY, TYPE_A, TYPE_B = 0, 1, 2


class Schelling(Simulation):
    """Schelling's segregation model on a 2D grid.

    Cells are ``0`` (empty), ``1`` (agent of type A) or ``2`` (agent of
    type B). An agent looks at its occupied Moore neighbours (8 cells,
    outside of the grid counts as no neighbour). It is *unhappy* if the share
    of neighbours of its own type is strictly below ``similarity``. An agent
    with no neighbours at all is happy.

    In every step all unhappy agents move simultaneously, each to a different
    random empty cell. If there are fewer empty cells than unhappy agents,
    a random subset moves. The number of agents of each type never changes.

    Parameters
    ----------
    shape : tuple of int
        Grid shape ``(rows, columns)``; two positive integers.
    empty : float, optional
        Fraction of empty cells, in [0, 1] (rounded to a whole number of
        cells).
    similarity : float, optional
        Minimum share of similar neighbours an agent wants, in [0, 1].
    ratio : float, optional
        Fraction of agents that are of type A, in [0, 1].
    seed : int, optional
        Seed of the random generator.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``shape`` is not two-dimensional or a fraction is outside [0, 1].

    Examples
    --------
    >>> sim = Schelling((20, 20), empty=0.1, similarity=0.4, seed=2)
    >>> before = int((sim.state != 0).sum())
    >>> sim.step(10)
    >>> int((sim.state != 0).sum()) == before
    True
    >>> sorted(sim.metrics())
    ['segregation_index', 'unhappy']
    >>> Schelling((20, 20), similarity=2)
    Traceback (most recent call last):
        ...
    ValueError: similarity must be in [0, 1], got 2
    """

    def __init__(
        self,
        shape: tuple[int, int],
        empty: float = 0.1,
        similarity: float = 0.3,
        ratio: float = 0.5,
        seed: int | None = None,
    ) -> None:
        shape = validate_shape(shape, "shape", ndim=2)
        self._empty = validate_probability(empty, "empty")
        self._similarity = validate_probability(similarity, "similarity")
        self._ratio = validate_probability(ratio, "ratio")
        super().__init__(shape, seed)

    def _initial_state(self) -> np.ndarray:
        """Return a randomly shuffled grid with exact agent counts."""
        total = int(np.prod(self._shape))
        n_agents = total - int(round(self._empty * total))
        n_a = int(round(self._ratio * n_agents))
        flat = np.full(total, EMPTY, dtype=np.uint8)
        flat[:n_a] = TYPE_A
        flat[n_a:n_agents] = TYPE_B
        return self._rng.permutation(flat).reshape(self._shape)

    def _shares(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return agent mask, share of similar neighbours and neighbour count."""
        same_a = count_neighbours(self._state == TYPE_A, "fixed")
        same_b = count_neighbours(self._state == TYPE_B, "fixed")
        occupied = same_a + same_b
        similar = np.where(
            self._state == TYPE_A, same_a, np.where(self._state == TYPE_B, same_b, 0)
        )
        share = np.ones(self._shape, dtype=float)
        np.divide(similar, occupied, out=share, where=occupied > 0)
        return self._state != EMPTY, share, occupied

    def _step(self) -> None:
        """Move unhappy agents to random distinct empty cells."""
        agents, share, _ = self._shares()
        unhappy = np.flatnonzero(agents & (share < self._similarity))
        empty = np.flatnonzero(self._state == EMPTY)
        moving = min(unhappy.size, empty.size)
        movers = self._rng.permutation(unhappy)[:moving]
        targets = self._rng.permutation(empty)[:moving]
        flat = self._state.ravel().copy()
        flat[targets] = flat[movers]
        flat[movers] = EMPTY
        self._state = flat.reshape(self._shape)

    def metrics(self) -> dict[str, float]:
        """Return the number of unhappy agents and the segregation index.

        Returns
        -------
        dict of str to float
            ``unhappy``: number of agents whose share of similar neighbours
            is below ``similarity``. ``segregation_index``: mean share of
            similar neighbours over all agents that have at least one
            neighbour (``0.0`` if there are none). A well-mixed 50/50 grid
            gives about 0.5; a fully segregated grid approaches 1.

        Examples
        --------
        >>> sim = Schelling((10, 10), seed=0)
        >>> sim.metrics()["unhappy"] >= 0
        True
        """
        agents, share, occupied = self._shares()
        unhappy = agents & (share < self._similarity)
        with_neighbours = agents & (occupied > 0)
        index = float(share[with_neighbours].mean()) if with_neighbours.any() else 0.0
        return {
            "unhappy": float(np.count_nonzero(unhappy)),
            "segregation_index": index,
        }

    @property
    def similarity(self) -> float:
        """float: the minimum share of similar neighbours agents want.

        Examples
        --------
        >>> Schelling((5, 5), similarity=0.5).similarity
        0.5
        """
        return self._similarity
