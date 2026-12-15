"""Visualisation: static plots, animations and GIF export."""

from .animate import animate, save_gif
from .plots import SIR_COLORS, plot_elementary, plot_history, plot_state

__all__ = [
    "SIR_COLORS",
    "animate",
    "plot_elementary",
    "plot_history",
    "plot_state",
    "save_gif",
]
