"""Simulation models: Game of Life, elementary CA, SIR grid and Schelling."""

from .elementary import ElementaryCA
from .life import PATTERNS, GameOfLife
from .schelling import Schelling
from .sir import SIRGrid

__all__ = [
    "PATTERNS",
    "ElementaryCA",
    "GameOfLife",
    "SIRGrid",
    "Schelling",
]