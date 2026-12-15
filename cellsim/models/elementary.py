"""One-dimensional elementary cellular automata (Wolfram rules 0-255)."""

from __future__ import annotations

import numpy as np

from ..core.base import Simulation
from ..core.validation import (
    validate_int_in_range,
    validate_non_negative_int,
    validate_positive_int,
)

__all__ = ["ElementaryCA"]


class ElementaryCA(Simulation):
    """Elementary cellular automaton on a ring of ``width`` cells.

    The automaton starts from a single live cell in the middle of the row.
    Every step each cell looks at ``(left, itself, right)``, reads these
    three bits as a number 0-7 and takes the output from the corresponding
    bit of the rule number (Wolfram's convention, so rule 30 and rule 90 are
    the usual ones). Edges wrap around. All rows are stored, so the whole
    space-time evolution is available in :attr:`rows`.

    The model is deterministic; ``seed`` is accepted only so that all models
    share one constructor interface.

    Parameters
    ----------
    width : int
        Number of cells in a row; a positive integer.
    rule : int, optional
        Rule number in the range 0-255.
    steps : int, optional
        If given, this many steps are computed right away, so that
        :attr:`rows` holds ``steps + 1`` rows after construction. Note that
        :meth:`reset` always returns to the first row only.
    seed : int, optional
        Seed of the (unused) random generator.

    Raises
    ------
    TypeError
        If ``width``, ``rule``, ``steps`` or ``seed`` has the wrong type
        (``bool`` is rejected).
    ValueError
        If ``width`` is not positive, ``rule`` is outside 0-255 or
        ``steps`` is negative.

    Examples
    --------
    >>> ca = ElementaryCA(9, rule=90, steps=3)
    >>> print(ca.rows)
    [[0 0 0 0 1 0 0 0 0]
     [0 0 0 1 0 1 0 0 0]
     [0 0 1 0 0 0 1 0 0]
     [0 1 0 1 0 1 0 1 0]]
    >>> ca.metrics()
    {'alive': 4.0}
    >>> ElementaryCA(9, rule=256)
    Traceback (most recent call last):
        ...
    ValueError: rule must be in the range [0, 255], got 256
    """

    def __init__(
        self,
        width: int,
        rule: int = 30,
        steps: int | None = None,
        seed: int | None = None,
    ) -> None:
        width = validate_positive_int(width, "width")
        self._rule = validate_int_in_range(rule, "rule", 0, 255)
        if steps is not None:
            steps = validate_non_negative_int(steps, "steps")
        # Bit k of the rule number is the output for neighbourhood value k.
        self._table = ((self._rule >> np.arange(8)) & 1).astype(np.uint8)
        super().__init__((width,), seed)
        self._rows: list[np.ndarray] = [self._state.copy()]
        if steps:
            self.step(steps)

    def _initial_state(self) -> np.ndarray:
        """Return a row with one live cell in the middle."""
        row = np.zeros(self._shape, dtype=np.uint8)
        row[self._shape[0] // 2] = 1
        return row

    def _step(self) -> None:
        """Compute the next row from the rule table and store it."""
        left = np.roll(self._state, 1)
        right = np.roll(self._state, -1)
        index = (left << 2) | (self._state << 1) | right
        self._state = self._table[index]
        self._rows.append(self._state.copy())

    def reset(self) -> None:
        """Return to the first row and forget all later rows.

        Examples
        --------
        >>> ca = ElementaryCA(7, rule=90, steps=2)
        >>> ca.reset()
        >>> ca.rows.shape, ca.step_count
        ((1, 7), 0)
        """
        super().reset()
        self._rows = [self._state.copy()]

    def metrics(self) -> dict[str, float]:
        """Return statistics of the current row.

        Returns
        -------
        dict of str to float
            ``alive``: number of live cells in the current row.

        Examples
        --------
        >>> ElementaryCA(11).metrics()
        {'alive': 1.0}
        """
        return {"alive": float(self._state.sum())}

    @property
    def rows(self) -> np.ndarray:
        """numpy.ndarray: all rows so far as a 2D array (a copy).

        The array has shape ``(step_count + 1, width)``; row 0 is the
        initial row.

        Examples
        --------
        >>> ca = ElementaryCA(5, rule=30)
        >>> ca.step(2)
        >>> ca.rows.shape
        (3, 5)
        """
        return np.vstack(self._rows)

    @property
    def rule(self) -> int:
        """int: the rule number (0-255).

        Examples
        --------
        >>> ElementaryCA(5, rule=110).rule
        110
        """
        return self._rule