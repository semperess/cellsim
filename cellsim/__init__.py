"""cellsim - cellular automata and simulation toolkit for data analysis."""

from .analysis import fit_sir, history_to_frame, run_ensemble, sir_ode, summarize
from .core import Simulation
from .models import ElementaryCA, GameOfLife, Schelling, SIRGrid
from .viz import (
    animate,
    metaball_field,
    plot_elementary,
    plot_history,
    plot_organic,
    plot_state,
    save_gif,
)

__version__ = "0.1.0"

__all__ = [
    "ElementaryCA",
    "GameOfLife",
    "SIRGrid",
    "Schelling",
    "Simulation",
    "__version__",
    "animate",
    "fit_sir",
    "history_to_frame",
    "metaball_field",
    "plot_elementary",
    "plot_history",
    "plot_organic",
    "plot_state",
    "run_ensemble",
    "save_gif",
    "sir_ode",
    "summarize",
]
