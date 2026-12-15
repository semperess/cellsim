"""Grid helpers shared by the 2D models."""

from __future__ import annotations

import numpy as np

_OFFSETS = tuple(
    (dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
)


def count_neighbours(grid: np.ndarray, boundary: str = "fixed") -> np.ndarray:
    """Count the Moore neighbours that are 1/True for every cell, vectorised.

    ``boundary`` is ``"wrap"`` (torus) or ``"fixed"`` (outside counts as 0).
    The result is a ``uint8`` array with values 0-8.
    """
    cells = np.asarray(grid, dtype=np.uint8)
    height, width = cells.shape
    counts = np.zeros(cells.shape, dtype=np.uint8)
    if boundary == "wrap":
        for dy, dx in _OFFSETS:
            counts += np.roll(cells, (-dy, -dx), axis=(0, 1))
    else:
        padded = np.pad(cells, 1)
        for dy, dx in _OFFSETS:
            counts += padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
    return counts
