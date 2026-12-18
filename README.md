**Предмет:** Спеціальні мови програмування

**Тема роботи:** Клітинні автомати

**Учасники команди:** Берла Ярослава, Прокопало Марія

---

# cellsim

Cellular automata and simulation toolkit for data analysis.

## Description and purpose

`cellsim` is a Python package for running discrete simulations (cellular
automata and grid-based epidemic and social models), collecting per-step
statistics as `pandas` data, calibrating model parameters against real data,
and visualizing the results with static plots and animations.

All four models share one interface (`Simulation`), so the analysis and
visualization functions work with any of them. Models are written in an
object-oriented style (inheritance from `Simulation`); analysis and
visualization are plain functions that take data and return data or figures.
Neighbour counting is vectorized with numpy, with no per-cell Python loops.

> **Note:** the code of this project was generated with an AI agent from the
> specification in [`SPEC.md`](SPEC.md). The prompts and the agent interaction
> history are kept in [`docs/prompts.md`](docs/prompts.md).

## Installation

Requires Python 3.10 or newer. From the project root:

```bash
pip install .
```

To also install the test dependencies (`pytest`) and work on the code in
editable mode:

```bash
pip install -e ".[dev]"
```

Runtime dependencies (`numpy`, `scipy`, `pandas`, `matplotlib`) are installed
automatically.

## Quick start

```python
import matplotlib.pyplot as plt

from cellsim import SIRGrid, history_to_frame, plot_history, plot_state, summarize

sim = SIRGrid((40, 40), beta=0.3, gamma=0.1, initial_infected=0.02, seed=42)
sim.step(50)                      # advance the simulation by 50 steps

print(sim.metrics())              # {'S': 0.0, 'I': 16.0, 'R': 1584.0}

df = history_to_frame(sim)        # one row per step, one column per metric
print(summarize(df))              # min, max, mean, final value, step of peak

plot_state(sim)                   # the grid at the current step
plot_history(df)                  # S, I and R over time
plt.show()                        # cellsim never calls plt.show() itself
```

## Features

- **Four models with one interface**: `GameOfLife`, `ElementaryCA`, `SIRGrid`
  and `Schelling`, all subclasses of the abstract `Simulation`.
- **Common API**: `step(n)`, `run(steps)` (a generator yielding the state
  after each step), `reset()`, `state`, `history`, `step_count`, `metrics()`.
- **Reproducible**: the same `seed` gives an identical history, and `reset()`
  replays the same trajectory.
- **Configurable**: B/S rule and `"wrap"` or `"fixed"` boundary for the Game
  of Life, any rule 0-255 for elementary automata, custom or built-in
  starting patterns.
- **Statistics as data**: per-step metrics as a `pandas.DataFrame`, summaries
  and multi-run ensembles (mean and standard deviation per step).
- **Calibration**: well-mixed SIR model (`scipy.integrate.solve_ivp`) and a
  least-squares fit of `beta` and `gamma` to an observed infection curve
  (`scipy.optimize.least_squares`).
- **Visualization**: grid snapshots, metric time series, space-time diagrams,
  animations and GIF export with `matplotlib`.
- **Organic smoothing**: `plot_organic` turns the cell grid into a metaball
  field and draws it with marching-squares contours, so touching cells merge
  into smooth, microscope-like shapes instead of squares. It can also colour
  the shapes by a per-cell age grid (for example, when each cell appeared) or
  by the local cell density, using any matplotlib colormap.
- **Strict validation**: every public function checks its arguments and
  raises `TypeError` or `ValueError` with a message that names the parameter.
- **Vectorized numpy** neighbour counting; type hints on all public
  signatures; docstrings with doctest examples that are run by the test suite.

## Models

All examples below assume `import numpy as np` where `np` is used, and import
names directly from the top-level `cellsim` package.

### GameOfLife

Conway's Game of Life with a configurable birth/survival rule
(default `B3/S23`) and `"wrap"` (torus) or `"fixed"` boundary.
Metrics: `alive`, `density`.

```python
from cellsim import GameOfLife

# Random start: each cell is alive with probability `density`.
sim = GameOfLife((50, 50), density=0.25, rule="B36/S23", boundary="fixed", seed=1)
sim.step(10)
print(sim.metrics())                  # {'alive': 514.0, 'density': 0.2056}

# Built-in pattern ("glider", "blinker" or "pulsar") in the middle of the grid.
glider = GameOfLife.from_pattern("glider", (10, 10))
glider.step(4)                        # a glider moves one cell diagonally in 4 steps

# Hand-drawn start: a 2D numpy array or nested list of 0/1 with the same shape.
# `density` and random initialization are ignored; reset() restores this grid.
drawn = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
]
blinker = GameOfLife((5, 5), initial_state=drawn)
blinker.step()
print(blinker.state[:, 2].tolist())   # [0, 1, 1, 1, 0]  (now vertical)
blinker.reset()
print(blinker.state[2].tolist())      # [0, 1, 1, 1, 0]  (back to the drawn start)
```

### ElementaryCA

A one-dimensional automaton with a Wolfram rule number 0-255 (for example
30, 90 or 110). It starts from a single live cell and stores every row, so
the whole space-time evolution is available as `rows`. Metric: `alive`.

```python
from cellsim import ElementaryCA, plot_elementary

ca = ElementaryCA(101, rule=90, steps=50)   # 50 steps are computed immediately
print(ca.rows.shape)                        # (51, 101): initial row + 50 steps
plot_elementary(ca)                         # rule 90 draws a Sierpinski triangle
```

### SIRGrid

A stochastic SIR epidemic on a 2D grid. Cell states: `0` = susceptible,
`1` = infected, `2` = recovered. In each step a susceptible cell becomes
infected with probability `1 - (1 - beta) ** infected_neighbours`, and an
infected cell recovers with probability `gamma`. Metrics: `S`, `I`, `R`.

```python
from cellsim import SIRGrid

sim = SIRGrid((40, 40), beta=0.3, gamma=0.1, initial_infected=0.02, seed=42)
sim.step(50)
print(sim.metrics())                  # {'S': 0.0, 'I': 16.0, 'R': 1584.0}
```

### Schelling

The Schelling segregation model: two agent types and empty cells. Unhappy
agents (too few neighbours of their own type) move to a random empty cell.
Metrics: `unhappy`, `segregation_index` (mean share of similar neighbours).

```python
from cellsim import Schelling

sim = Schelling((30, 30), empty=0.1, similarity=0.4, ratio=0.5, seed=3)
print(sim.metrics()["unhappy"])       # 241.0 unhappy agents at the start
sim.step(30)
print(sim.metrics())                  # unhappy: 0.0, segregation_index: ~0.81
```

## Analysis and calibration

```python
from cellsim import (
    SIRGrid, fit_sir, history_to_frame, run_ensemble, sir_ode, summarize,
)

# 1. History of one run -> DataFrame (index = step) and a summary table.
sim = SIRGrid((30, 30), beta=0.3, gamma=0.1, seed=0)
sim.step(40)
df = history_to_frame(sim)
print(summarize(df))                  # min, max, mean, final, peak_step per metric

# 2. Ensemble: repeat a stochastic model with different seeds.
def make(seed):
    return SIRGrid((30, 30), beta=0.3, gamma=0.1, seed=seed)

ens = run_ensemble(make, steps=40, n_runs=5, seed=0)
print(ens.columns.tolist())           # S_mean, S_std, I_mean, I_std, R_mean, R_std

# 3. Calibration: recover beta and gamma from an infected-people curve.
curve = sir_ode(0.4, 0.1, s0=9990, i0=10, r0=0, days=60)   # columns: S, I, R
fit = fit_sir(curve[:, 1], population=10_000)
print(fit)                            # {'beta': 0.4, 'gamma': 0.1, 'rmse': ~0.0}
```

With real data, pass the observed daily number of infected people (a list,
array or `pandas.Series`) to `fit_sir`, then use the fitted `beta` and
`gamma` in `SIRGrid` and compare the ensemble curve with the observed one.

## Visualization

All plotting functions return the `Axes` or animation object and never call
`plt.show()`.

```python
import matplotlib.pyplot as plt

from cellsim import (
    GameOfLife, SIRGrid, animate, history_to_frame, plot_history, plot_state,
    save_gif,
)

# Static plots.
sim = SIRGrid((40, 40), beta=0.3, gamma=0.1, seed=1)
sim.step(20)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
plot_state(sim, ax=left)                        # colour-coded grid
plot_history(history_to_frame(sim), ax=right)   # metric time series
fig.savefig("sir.png")

# Animation and GIF export (needs Pillow, which matplotlib already installs).
life = GameOfLife.from_pattern("glider", (20, 20))
anim = animate(life, steps=40, interval=100)    # advances `life` by 40 steps
save_gif(anim, "glider.gif")
```

Keep a reference to the object returned by `animate`; otherwise matplotlib may
discard it before it is shown or saved.

### Example outputs

| Game of Life | SIR |
| --- | --- |
| ![Game of Life animation](examples/life_demo.gif) | ![SIR animation](examples/sir.gif) |

### Organic smoothing (metaballs / marching squares)

`plot_organic` replaces the pixel grid with continuous contours. Every
selected cell is treated as a soft metaball; the grid is blurred with a
Gaussian kernel and the iso-contour of the resulting field is drawn with
marching squares. Cells that touch or are close to each other merge into
smooth, biological-looking shapes. Lower `level` values make the blobs larger
and merge cells that are farther apart; larger `sigma` values soften and
enlarge the shapes.

```python
import matplotlib.pyplot as plt

from cellsim import GameOfLife, SIRGrid, metaball_field, plot_organic

# Game of Life: alive cells become dark, merged blobs.
life = GameOfLife((40, 40), density=0.25, seed=7)
life.step(20)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5))
plot_organic(life, ax=left, sigma=1.0, level=0.7)

# SIRGrid: infected cells are drawn in the infected-orange palette colour.
sir = SIRGrid((40, 40), beta=0.35, gamma=0.08, initial_infected=0.02, seed=4)
sir.step(30)
plot_organic(sir, ax=right, sigma=1.0, level=0.7)
fig.savefig("organic.png")

# The underlying scalar field is available for custom rendering.
field = metaball_field(life.state, sigma=1.0)
print(field.shape, round(float(field.max()), 3))
```

By default `plot_organic` draws value `1` for `GameOfLife` (alive) and
`SIRGrid` (infected) and every non-zero cell for other models. Pass `value=`
to choose another state, for example `value=2` for recovered cells in `SIRGrid`
or `value=[1, 2]` for both agent types in `Schelling`.

#### Colour gradients by age or density

Pass `age=` with a 2D array of non-negative per-cell values (for example, how
many steps each cell has been alive) and a matplotlib colormap. The values are
smoothed over the metaballs, so the colour changes gradually inside each
shape. `vmin` and `vmax` fix the colour range, and `colorbar=False` suppresses
the colour bar when drawing animation frames.

```python
import numpy as np

life = GameOfLife((40, 40), density=0.25, seed=7)
birth = np.full(life.shape, -1, dtype=int)
birth[life.state == 1] = 0
for step in range(1, 41):
    previous = life.state
    life.step()
    current = life.state
    birth[(previous == 0) & (current == 1)] = step
    birth[current == 0] = -1
ages = np.where(birth >= 0, 40 - birth, 0)

fig, ax = plt.subplots(figsize=(6, 6))
plot_organic(life, ax=ax, age=ages, cmap="plasma", vmin=0, vmax=40)
fig.savefig("organic_age.png")
```

Passing `cmap=` without `age=` colours the blobs by their local cell density
instead, which gives a soft gradient even for a static grid. The solid fill
remains the default, so existing code is unchanged.

A complete runnable demo is in `examples/organic_demo.py`. It opens four
windows and also saves them next to the script: a pixel-grid versus organic
comparison for Game of Life and SIR (including age-coloured versions), a
gallery of six colormaps, and two animated GIFs (Game of Life and SIRGrid)
with a solid fill beside an age-coloured gradient:

```bash
python examples/organic_demo.py
```

On a headless machine use `--no-show` to save the files without opening
windows:

```bash
python examples/organic_demo.py --no-show
```

The demo produces these images:

![Pixel grid, solid organic fill and age-coloured gradient](examples/organic_comparison.png)

*Game of Life and SIR: pixel grid, solid organic fill and an age-coloured
gradient. Newly appeared cells are dark and long-lived cells are bright.*

![The same age field drawn with six colormaps](examples/organic_colormaps.png)

*The same cell ages drawn with six matplotlib colormaps.*

![Solid organic fill beside an age-coloured gradient](examples/organic_animation.gif)

*Game of Life animation: solid organic fill beside the age-coloured gradient.*

![SIR infected cells beside an infection-age gradient](examples/organic_sir_animation.gif)

*SIRGrid animation: infected cells with a solid fill beside the
infection-age gradient.*

## Project structure

```
cellsim_project/
    LICENSE                  MIT license
    README.md
    SPEC.md                  specification the code was generated from
    pyproject.toml
    cellsim/
        __init__.py          public API re-exports, __version__, __all__
        core/
            base.py          abstract class Simulation
            validation.py    reusable validators (TypeError / ValueError)
            decorators.py    @timed and @validate_args
        models/
            life.py          GameOfLife
            elementary.py    ElementaryCA
            sir.py           SIRGrid
            schelling.py     Schelling
            _grid.py         shared vectorized neighbour counting
        analysis/
            stats.py         history_to_frame, summarize, run_ensemble
            calibration.py   sir_ode, fit_sir
        viz/
            plots.py         plot_state, plot_history, plot_elementary
            organic.py       metaball_field, plot_organic
            animate.py       animate, save_gif
    tests/
        conftest.py
        test_core.py
        test_models.py
        test_analysis.py
        test_viz.py
    examples/
        demo.ipynb           real-data example
        organic_demo.py      runnable organic-smoothing demo
        data/                real epidemic data (CSV)
    docs/
        prompts.md           prompts and agent interaction history
```

## Running tests

Install the development dependencies first (see [Installation](#installation)),
then run from the project root:

```bash
pytest
```

The configuration in `pyproject.toml` also runs the doctest examples that are
embedded in the docstrings of the package.

## License

Released under the [MIT License](LICENSE).