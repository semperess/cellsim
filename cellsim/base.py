"""Abstract base class shared by all ``cellsim`` models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

import numpy as np

from .validation import validate_non_negative_int, validate_shape

__all__ = ["Simulation"]


class Simulation(ABC):
    """Abstract base class for all discrete simulations.

    A concrete model implements three methods: :meth:`_initial_state`,
    :meth:`_step` and :meth:`metrics`. The base class owns the shape, the
    random generator, the step counter and the history of metrics.

    Contract for subclasses:

    * Set every model parameter that :meth:`_initial_state` needs **before**
      calling ``super().__init__()``, because the initial state is built
      inside the base constructor.
    * Draw all randomness from ``self._rng`` so that runs are reproducible.
    * Keep the current grid in ``self._state`` and update it in
      :meth:`_step`. Never expose it directly; use the :attr:`state` property.
    * A model that keeps extra data (for example all rows of an elementary
      automaton) should override :meth:`reset` and call ``super().reset()``.

    Parameters
    ----------
    shape : tuple of int
        Grid shape; a non-empty tuple of positive integers.
    seed : int, optional
        Non-negative seed for the random generator. ``None`` draws fresh
        entropy; the run is then still repeatable through :meth:`reset`.

    Raises
    ------
    TypeError
        If ``shape`` is not a tuple of integers or ``seed`` is not an
        integer or ``None``.
    ValueError
        If ``shape`` is empty or has non-positive items, or ``seed`` is
        negative.

    Examples
    --------
    >>> sim = _DemoSimulation((3, 3), seed=42)
    >>> sim.shape, sim.step_count
    ((3, 3), 0)
    >>> sim.step(2)
    >>> sim.step_count
    2
    >>> _DemoSimulation((3, 0))
    Traceback (most recent call last):
        ...
    ValueError: shape must contain only positive integers, got (3, 0)
    """

    def __init__(self, shape: tuple[int, ...], seed: int | None = None) -> None:
        self._shape: tuple[int, ...] = validate_shape(shape, "shape")
        if seed is not None:
            seed = validate_non_negative_int(seed, "seed")
        self._seed: int | None = seed
        # Keep the entropy so that reset() reproduces the run even if seed=None.
        self._entropy = np.random.SeedSequence(seed).entropy
        self._restart()

    # ------------------------------------------------------------------
    # Hooks implemented by concrete models
    # ------------------------------------------------------------------
    @abstractmethod
    def _initial_state(self) -> np.ndarray:
        """Build and return the starting grid using ``self._rng``."""

    @abstractmethod
    def _step(self) -> None:
        """Advance ``self._state`` by exactly one time step, in place."""

    @abstractmethod
    def metrics(self) -> dict[str, float]:
        """Return statistics describing the current state.

        Returns
        -------
        dict of str to float
            Metric name -> value, for example ``{"alive": 12.0}``.

        Examples
        --------
        >>> sim = _DemoSimulation((2, 2), seed=0)
        >>> sorted(sim.metrics())
        ['ones']
        """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def step(self, n: int = 1) -> None:
        """Advance the simulation by ``n`` steps.

        After every step the current :meth:`metrics` are appended to
        :attr:`history`.

        Parameters
        ----------
        n : int, optional
            Number of steps; a non-negative integer (``0`` does nothing).

        Raises
        ------
        TypeError
            If ``n`` is not an integer.
        ValueError
            If ``n`` is negative.

        Examples
        --------
        >>> sim = _DemoSimulation((3, 3), seed=1)
        >>> sim.step(3)
        >>> sim.step_count, len(sim.history)
        (3, 3)
        >>> sim.step(-1)
        Traceback (most recent call last):
            ...
        ValueError: n must be a non-negative integer, got -1
        """
        n = validate_non_negative_int(n, "n")
        for _ in range(n):
            self._step()
            self._step_count += 1
            self._history.append(dict(self.metrics()))

    def run(self, steps: int) -> Iterator[np.ndarray]:
        """Run ``steps`` steps lazily, yielding the state after each one.

        The argument is validated immediately, but no step is computed until
        the returned generator is consumed. The run continues from the
        current state; it does not reset the simulation.

        Parameters
        ----------
        steps : int
            Number of steps; a non-negative integer.

        Returns
        -------
        Iterator of numpy.ndarray
            A generator yielding a copy of the state after every step.

        Raises
        ------
        TypeError
            If ``steps`` is not an integer.
        ValueError
            If ``steps`` is negative.

        Examples
        --------
        >>> sim = _DemoSimulation((3, 3), seed=1)
        >>> frames = sim.run(3)
        >>> sim.step_count  # nothing has been computed yet
        0
        >>> [frame.shape for frame in frames]
        [(3, 3), (3, 3), (3, 3)]
        >>> sim.step_count
        3
        """
        steps = validate_non_negative_int(steps, "steps")
        return self._run(steps)

    def _run(self, steps: int) -> Iterator[np.ndarray]:
        """Generate the state copies for :meth:`run`."""
        for _ in range(steps):
            self.step()
            yield self.state

    def reset(self) -> None:
        """Restore the initial state and the random generator.

        The step counter and the history are cleared. After a reset the
        simulation repeats exactly the same trajectory as before.

        Examples
        --------
        >>> sim = _DemoSimulation((3, 3), seed=0)
        >>> first = sim.state
        >>> sim.step(3)
        >>> bool((sim.state == first).all())
        False
        >>> sim.reset()
        >>> bool((sim.state == first).all()), sim.step_count, sim.history
        (True, 0, [])
        """
        self._restart()

    def _restart(self) -> None:
        """Recreate the generator, initial state, counter and history."""
        self._rng = np.random.default_rng(self._entropy)
        state = self._initial_state()
        if not isinstance(state, np.ndarray):
            raise TypeError(
                "_initial_state() must return a numpy.ndarray, "
                f"got {type(state).__name__}"
            )
        self._state = state
        self._step_count = 0
        self._history: list[dict[str, float]] = []

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------
    @property
    def state(self) -> np.ndarray:
        """numpy.ndarray: a copy of the current state (read-only).

        Changing the returned array does not affect the simulation.

        Examples
        --------
        >>> sim = _DemoSimulation((2, 2), seed=0)
        >>> snapshot = sim.state
        >>> snapshot[:] = 9
        >>> int(sim.state.max())
        1
        """
        return self._state.copy()

    @property
    def history(self) -> list[dict[str, float]]:
        """list of dict: metrics recorded after each step (a copy).

        ``history[k]`` holds the metrics after step ``k + 1``; the initial
        state is not included. Use :meth:`metrics` for the current values.

        Examples
        --------
        >>> sim = _DemoSimulation((2, 2), seed=0)
        >>> sim.history
        []
        >>> sim.step(2)
        >>> len(sim.history), sorted(sim.history[0])
        (2, ['ones'])
        """
        return [dict(entry) for entry in self._history]

    @property
    def step_count(self) -> int:
        """int: number of steps performed since creation or the last reset.

        Examples
        --------
        >>> sim = _DemoSimulation((2, 2), seed=0)
        >>> sim.step(4)
        >>> sim.step_count
        4
        """
        return self._step_count

    @property
    def shape(self) -> tuple[int, ...]:
        """tuple of int: the grid shape given at construction.

        Examples
        --------
        >>> _DemoSimulation((4, 5)).shape
        (4, 5)
        """
        return self._shape

    @property
    def seed(self) -> int | None:
        """int or None: the seed given at construction.

        Examples
        --------
        >>> _DemoSimulation((2, 2), seed=7).seed
        7
        """
        return self._seed

    def __repr__(self) -> str:
        """Return a short description of the simulation."""
        return (
            f"{type(self).__name__}(shape={self._shape}, seed={self._seed}, "
            f"step_count={self._step_count})"
        )


class _DemoSimulation(Simulation):
    """Tiny concrete model used only by the doctest examples."""

    def _initial_state(self) -> np.ndarray:
        """Return a random 0/1 grid."""
        return self._rng.integers(0, 2, size=self._shape)

    def _step(self) -> None:
        """Flip every cell."""
        self._state = 1 - self._state

    def metrics(self) -> dict[str, float]:
        """Return the number of ones."""
        return {"ones": float(self._state.sum())}
