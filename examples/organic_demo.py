"""Organic smoothing demo with animated age-based colour gradients.

Run the script from the project root::

    python examples/organic_demo.py

By default the demo opens four windows and also saves them next to the
script:

* ``organic_comparison.png`` - pixel grid, solid organic fill and an
  age-coloured gradient for Game of Life and SIR;
* ``organic_colormaps.png`` - the same age field drawn with six colormaps;
* ``organic_animation.gif`` - Game of Life animated with a solid fill and an
  age-coloured fill side by side;
* ``organic_sir_animation.gif`` - SIRGrid infected cells animated with a solid
  fill and an infection-age gradient side by side.

Use ``--no-show`` to save the files without opening any windows, which is
useful on a headless machine.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

# Choose the backend before importing pyplot so that --no-show works anywhere.
_NO_SHOW = "--no-show" in sys.argv
if _NO_SHOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

# Prefer the package in this repository over an older editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cellsim import (  # noqa: E402
    GameOfLife,
    SIRGrid,
    Simulation,
    plot_organic,
    plot_state,
)

OUTPUT_DIR = Path(__file__).resolve().parent
CMAPS = ("plasma", "turbo", "viridis", "magma", "cividis", "spring")


def run_life(
    shape: tuple[int, int],
    density: float,
    seed: int,
    steps: int,
) -> tuple[GameOfLife, np.ndarray]:
    """Run a Game of Life and return it with the age of every live cell."""
    sim = GameOfLife(shape, density=density, seed=seed)
    birth = np.full(shape, -1, dtype=int)
    birth[sim.state == 1] = 0
    for step in range(1, steps + 1):
        previous = sim.state
        sim.step()
        current = sim.state
        birth[(previous == 0) & (current == 1)] = step
        birth[current == 0] = -1
    age = np.where(birth >= 0, steps - birth, 0).astype(float)
    return sim, age


def run_sir(
    shape: tuple[int, int],
    beta: float,
    gamma: float,
    initial_infected: float,
    seed: int,
    steps: int,
) -> tuple[SIRGrid, np.ndarray]:
    """Run an SIR grid and return it with the age of every infection."""
    sim = SIRGrid(shape, beta, gamma, initial_infected, seed)
    infection_time = np.full(shape, -1, dtype=int)
    infection_time[sim.state == 1] = 0
    for step in range(1, steps + 1):
        previous = sim.state
        sim.step()
        current = sim.state
        infection_time[(previous != 1) & (current == 1)] = step
    age = np.where(
        (sim.state == 1) & (infection_time >= 0),
        steps - infection_time,
        0,
    ).astype(float)
    return sim, age


def life_frames(
    shape: tuple[int, int],
    density: float,
    seed: int,
    warmup: int,
    steps: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(state, age)`` pairs for an animation after a warm-up."""
    sim = GameOfLife(shape, density=density, seed=seed)
    birth = np.full(shape, -1, dtype=int)
    birth[sim.state == 1] = 0
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    if warmup == 0:
        frames.append((sim.state, np.zeros(shape)))
    for step in range(1, warmup + steps + 1):
        previous = sim.state
        sim.step()
        current = sim.state
        birth[(previous == 0) & (current == 1)] = step
        birth[current == 0] = -1
        if step >= warmup:
            age = np.where(birth >= 0, step - birth, 0).astype(float)
            frames.append((current, age))
    return frames


def sir_frames(
    shape: tuple[int, int],
    beta: float,
    gamma: float,
    initial_infected: float,
    seed: int,
    warmup: int,
    steps: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(state, age)`` pairs for an SIR animation after a warm-up."""
    sim = SIRGrid(shape, beta, gamma, initial_infected, seed)
    infection_time = np.full(shape, -1, dtype=int)
    infection_time[sim.state == 1] = 0
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    if warmup == 0:
        frames.append((sim.state, np.zeros(shape)))
    for step in range(1, warmup + steps + 1):
        previous = sim.state
        sim.step()
        current = sim.state
        infection_time[(previous != 1) & (current == 1)] = step
        if step >= warmup:
            age = np.where(
                (current == 1) & (infection_time >= 0),
                step - infection_time,
                0,
            ).astype(float)
            frames.append((current, age))
    return frames


def life_snapshot(state: np.ndarray, step: int) -> GameOfLife:
    """Return a Game of Life object showing a stored state."""
    return GameOfLife(state.shape, initial_state=state)


def sir_snapshot(state: np.ndarray, step: int) -> SIRGrid:
    """Return an SIRGrid object showing a stored state."""
    sim = SIRGrid(
        state.shape,
        beta=0.0,
        gamma=1.0,
        initial_infected=0.0,
        seed=0,
    )
    # SIRGrid has no public ``initial_state`` argument, so set the stored
    # state directly for this plotting-only snapshot.
    sim._state = state.copy()
    sim._step_count = step
    return sim


def draw_comparison(path: Path) -> plt.Figure:
    """Draw pixel, solid and age-coloured views and save the figure."""
    life, life_age = run_life((40, 40), density=0.25, seed=7, steps=40)
    sir, sir_age = run_sir(
        (40, 40), beta=0.35, gamma=0.08, initial_infected=0.02, seed=4, steps=30
    )
    life_vmax = max(1.0, float(life_age.max()))
    sir_vmax = max(1.0, float(sir_age.max()))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)

    plot_state(life, ax=axes[0, 0])
    axes[0, 0].set_title(f"Game of Life, step {life.step_count}\npixel grid")
    plot_organic(life, ax=axes[0, 1], sigma=1.0, level=0.7)
    axes[0, 1].set_title(f"Game of Life, step {life.step_count}\nsolid organic")
    plot_organic(
        life,
        ax=axes[0, 2],
        sigma=1.0,
        level=0.7,
        age=life_age,
        cmap="plasma",
        vmin=0,
        vmax=life_vmax,
    )
    axes[0, 2].set_title(
        f"Game of Life, step {life.step_count}\ncoloured by cell age"
    )

    plot_state(sir, ax=axes[1, 0])
    axes[1, 0].set_title(f"SIRGrid, step {sir.step_count}\npixel grid")
    legend = axes[1, 0].get_legend()
    if legend is not None:
        handles = getattr(legend, "legend_handles", None)
        if handles is None:  # matplotlib < 3.7
            handles = legend.legendHandles
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        axes[1, 0].legend(
            handles, labels, loc="lower left", fontsize=7, framealpha=0.9
        )
    plot_organic(sir, ax=axes[1, 1], sigma=1.0, level=0.7)
    axes[1, 1].set_title(
        f"SIRGrid, step {sir.step_count}\nsolid organic (infected)"
    )
    plot_organic(
        sir,
        ax=axes[1, 2],
        sigma=1.0,
        level=0.7,
        age=sir_age,
        cmap="turbo",
        vmin=0,
        vmax=sir_vmax,
    )
    axes[1, 2].set_title(
        f"SIRGrid, step {sir.step_count}\ncoloured by infection age"
    )

    fig.suptitle(
        "Organic smoothing: pixel grid, solid fill and age gradients",
        fontsize=14,
    )
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def draw_colormaps(path: Path) -> plt.Figure:
    """Draw the same age field with several colormaps and save the figure."""
    life, life_age = run_life((40, 40), density=0.25, seed=7, steps=40)
    vmax = max(1.0, float(life_age.max()))

    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    for ax, cmap in zip(axes.flat, CMAPS):
        plot_organic(
            life,
            ax=ax,
            sigma=1.0,
            level=0.7,
            age=life_age,
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            colorbar=False,
        )
        ax.set_title(f"cmap={cmap}", fontsize=10)

    fig.suptitle("Same cell ages, different colormaps", fontsize=14)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def make_animation(
    frames: list[tuple[np.ndarray, np.ndarray]],
    path: Path,
    start_step: int,
    snapshot_factory: Callable[[np.ndarray, int], Simulation],
    title: str,
    cmap: str = "plasma",
    age_label: str = "age (steps)",
) -> tuple[plt.Figure, FuncAnimation]:
    """Create, save and return a two-panel organic animation."""
    fig, (ax_solid, ax_age) = plt.subplots(
        1, 2, figsize=(10, 5), constrained_layout=True
    )
    fig.suptitle(f"{title} - organic smoothing", fontsize=14)
    max_age = max(float(age.max()) for _, age in frames) or 1.0

    def update(frame: int) -> None:
        """Redraw both panels for one stored state."""
        state, age = frames[frame]
        step = start_step + frame
        snapshot = snapshot_factory(state, step)
        ax_solid.clear()
        ax_age.clear()
        plot_organic(snapshot, ax=ax_solid, sigma=1.0, level=0.7)
        ax_solid.set_title(f"solid fill, step {step}")
        plot_organic(
            snapshot,
            ax=ax_age,
            sigma=1.0,
            level=0.7,
            age=age,
            cmap=cmap,
            vmin=0,
            vmax=max_age,
            colorbar=False,
        )
        ax_age.set_title(f"coloured by age, step {step}")

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=120,
        blit=False,
        repeat=True,
    )
    mappable = ScalarMappable(norm=Normalize(vmin=0, vmax=max_age), cmap=cmap)
    fig.colorbar(mappable, ax=ax_age, label=age_label)
    animation.save(str(path), writer=PillowWriter(fps=1000 / 120))
    return fig, animation


def main() -> None:
    """Generate and show the demonstration figures."""
    comparison = OUTPUT_DIR / "organic_comparison.png"
    colormaps = OUTPUT_DIR / "organic_colormaps.png"
    life_animation_path = OUTPUT_DIR / "organic_animation.gif"
    sir_animation_path = OUTPUT_DIR / "organic_sir_animation.gif"

    figures = [draw_comparison(comparison), draw_colormaps(colormaps)]

    life_data = life_frames(
        (40, 40), density=0.25, seed=7, warmup=20, steps=30
    )
    life_figure, life_animation = make_animation(
        life_data,
        life_animation_path,
        start_step=20,
        snapshot_factory=life_snapshot,
        title="Game of Life",
        cmap="plasma",
        age_label="cell age (steps)",
    )
    figures.append(life_figure)

    sir_data = sir_frames(
        (40, 40),
        beta=0.35,
        gamma=0.08,
        initial_infected=0.02,
        seed=4,
        warmup=0,
        steps=30,
    )
    sir_figure, sir_animation = make_animation(
        sir_data,
        sir_animation_path,
        start_step=0,
        snapshot_factory=sir_snapshot,
        title="SIRGrid infected cells",
        cmap="turbo",
        age_label="infection age (steps)",
    )
    figures.append(sir_figure)

    for path in (
        comparison,
        colormaps,
        life_animation_path,
        sir_animation_path,
    ):
        print(f"wrote {path}")

    # The animation objects must stay alive until plt.show() returns,
    # otherwise the windows stop playing and the animations are
    # garbage-collected.
    if _NO_SHOW:
        plt.close("all")
    else:
        plt.show()
    del life_animation, sir_animation, figures


if __name__ == "__main__":
    main()
