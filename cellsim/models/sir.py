"""Stochastic SIR epidemic model on a 2D grid."""

from __future__ import annotations

import numpy as np

from ..core.base import Simulation
from ..core.validation import validate_probability, validate_shape
from ._grid import count_neighbours

__all__ = ["SIRGrid"]

SUSCEPTIBLE, INFECTED, RECOVERED = 0, 1, 2


class SIRGrid(Simulation):
    """Stochastic SIR epidemic on a 2D grid with a Moore neighbourhood.

    Cell states are ``0`` (susceptible, S), ``1`` (infected, I) and ``2``
    (recovered, R). All cells are updated simultaneously from the previous
    state:

    * a susceptible cell with ``k`` infected neighbours becomes infected with
      probability ``1 - (1 - beta) ** k``;
    * an infected cell recovers with probability ``gamma``;
    * recovered cells stay recovered.

    Cells outside the grid are treated as not infected (fixed boundary).

    Parameters
    ----------
    shape : tuple of int
        Grid shape ``(rows, columns)``; two positive integers.
    beta : float
        Probability that one infected neighbour infects a susceptible cell
        in one step, in [0, 1].
    gamma : float
        Probability that an infected cell recovers in one step, in [0, 1].
    initial_infected : float, optional
        Probability that a cell starts infected, in [0, 1]. If it is
        positive but the random draw infects nobody, one random cell is
        infected so that the epidemic can start.
    seed : int, optional
        Seed of the random generator.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``shape`` is not two-dimensional or a probability is outside
        [0, 1].

    Examples
    --------
    >>> sim = SIRGrid((20, 20), beta=0.3, gamma=0.1, seed=1)
    >>> sim.step(10)
    >>> m = sim.metrics()
    >>> sorted(m)
    ['I', 'R', 'S']
    >>> m["S"] + m["I"] + m["R"]
    400.0
    >>> SIRGrid((20, 20), beta=1.5, gamma=0.1)
    Traceback (most recent call last):
        ...
    ValueError: beta must be in [0, 1], got 1.5
    """

    def __init__(
        self,
        shape: tuple[int, int],
        beta: float,
        gamma: float,
        initial_infected: float = 0.01,
        seed: int | None = None,
    ) -> None:
        shape = validate_shape(shape, "shape", ndim=2)
        self._beta = validate_probability(beta, "beta")
        self._gamma = validate_probability(gamma, "gamma")
        self._initial_infected = validate_probability(
            initial_infected, "initial_infected"
        )
        super().__init__(shape, seed)

    def _initial_state(self) -> np.ndarray:
        """Return an all-susceptible grid with randomly infected cells."""
        infected = self._rng.random(self._shape) < self._initial_infected
        if self._initial_infected > 0 and not infected.any():
            infected.flat[self._rng.integers(infected.size)] = True
        state = np.full(self._shape, SUSCEPTIBLE, dtype=np.uint8)
        state[infected] = INFECTED
        return state

    def _step(self) -> None:
        """Infect and recover all cells simultaneously."""
        infected_neighbours = count_neighbours(self._state == INFECTED, "fixed")
        infection_prob = 1.0 - (1.0 - self._beta) ** infected_neighbours
        infect_draw = self._rng.random(self._shape)
        recover_draw = self._rng.random(self._shape)
        new_infections = (self._state == SUSCEPTIBLE) & (infect_draw < infection_prob)
        recoveries = (self._state == INFECTED) & (recover_draw < self._gamma)
        self._state[new_infections] = INFECTED
        self._state[recoveries] = RECOVERED

    def metrics(self) -> dict[str, float]:
        """Return the number of cells in each state.

        Returns
        -------
        dict of str to float
            ``S``, ``I`` and ``R``: counts of susceptible, infected and
            recovered cells. They always add up to the number of cells.

        Examples
        --------
        >>> sim = SIRGrid((10, 10), beta=0.2, gamma=0.1, seed=3)
        >>> sim.metrics()["R"]
        0.0
        """
        return {
            "S": float(np.count_nonzero(self._state == SUSCEPTIBLE)),
            "I": float(np.count_nonzero(self._state == INFECTED)),
            "R": float(np.count_nonzero(self._state == RECOVERED)),
        }

    @property
    def beta(self) -> float:
        """float: infection probability per infected neighbour.

        Examples
        --------
        >>> SIRGrid((5, 5), beta=0.25, gamma=0.1).beta
        0.25
        """
        return self._beta

    @property
    def gamma(self) -> float:
        """float: recovery probability per step.

        Examples
        --------
        >>> SIRGrid((5, 5), beta=0.25, gamma=0.1).gamma
        0.1
        """
        return self._gamma
