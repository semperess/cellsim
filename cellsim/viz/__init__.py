"""Visualisation: static plots, organic smoothing, animations and GIF export."""

from .animate import animate, save_gif
from .organic import metaball_field, plot_organic
from .plots import SIR_COLORS, plot_elementary, plot_history, plot_state

__all__ = [
    "SIR_COLORS",
    "animate",
    "metaball_field",
    "plot_elementary",
    "plot_history",
    "plot_organic",
    "plot_state",
    "save_gif",
]
