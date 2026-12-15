"""Statistics of simulation histories: tables, summaries and ensembles."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from ..core.base import Simulation
from ..core.validation import validate_non_negative_int, validate_positive_int

__all__ = ["history_to_frame", "summarize", "run_ensemble"]


def history_to_frame(sim: Simulation) -> pd.DataFrame:
    """Convert the metric history of a simulation into a DataFrame.

    Parameters
    ----------
    sim : Simulation
        A simulation; its :attr:`~cellsim.core.base.Simulation.history` is
        used.

    Returns
    -------
    pandas.DataFrame
        One row per performed step and one column per metric. The index is
        named ``"step"`` and runs from 1 (the state after the first step) to
        ``sim.step_count``. The frame is empty if no step has been made.

    Raises
    ------
    TypeError
        If ``sim`` is not a :class:`~cellsim.core.base.Simulation`.

    Examples
    --------
    >>> from cellsim import ElementaryCA
    >>> ca = ElementaryCA(9, rule=90, steps=3)
    >>> frame = history_to_frame(ca)
    >>> frame.index.tolist()
    [1, 2, 3]
    >>> frame["alive"].tolist()
    [2.0, 2.0, 4.0]
    """
    if not isinstance(sim, Simulation):
        raise TypeError(f"sim must be a Simulation, got {type(sim).__name__}")
    frame = pd.DataFrame(sim.history)
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="step")
    return frame


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise every metric column of a history frame.

    Parameters
    ----------
    df : pandas.DataFrame
        A frame such as the one from :func:`history_to_frame`: one row per
        step, numeric metric columns.

    Returns
    -------
    pandas.DataFrame
        One row per metric with the columns ``min``, ``max``, ``mean``,
        ``final`` (value in the last row) and ``peak_step`` (index label of
        the first row holding the maximum).

    Raises
    ------
    TypeError
        If ``df`` is not a DataFrame or has non-numeric columns.
    ValueError
        If ``df`` has no rows or no columns.

    Examples
    --------
    >>> frame = pd.DataFrame(
    ...     {"I": [1.0, 5.0, 3.0]}, index=pd.RangeIndex(1, 4, name="step")
    ... )
    >>> summarize(frame).to_dict("records")
    [{'min': 1.0, 'max': 5.0, 'mean': 3.0, 'final': 3.0, 'peak_step': 2}]
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df).__name__}")
    if df.empty:
        raise ValueError("df must not be empty")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in df.dtypes):
        raise TypeError("df must contain only numeric columns")
    result = pd.DataFrame(
        {
            "min": df.min(),
            "max": df.max(),
            "mean": df.mean(),
            "final": df.iloc[-1],
            "peak_step": df.idxmax(),
        }
    )
    result.index.name = "metric"
    return result


def run_ensemble(
    factory: Callable[[int], Simulation],
    steps: int,
    n_runs: int,
    seed: int | None = None,
) -> pd.DataFrame:
    """Repeat a stochastic simulation and average its metrics per step.

    ``n_runs`` independent simulations are created with
    ``factory(run_seed)``, advanced by ``steps`` steps, and their metric
    histories are combined. The run seeds are derived deterministically from
    ``seed``, so the same arguments give the same result.

    Parameters
    ----------
    factory : callable
        Function that takes an integer seed and returns a **new**
        simulation (with ``step_count == 0``).
    steps : int
        Number of steps per run; a positive integer.
    n_runs : int
        Number of repetitions; a positive integer.
    seed : int, optional
        Master seed from which the per-run seeds are derived.

    Returns
    -------
    pandas.DataFrame
        Index ``"step"`` (1..``steps``). For every metric ``m`` there are two
        columns, ``m_mean`` and ``m_std``: the mean and the population
        standard deviation (``ddof=0``) across runs.

    Raises
    ------
    TypeError
        If ``factory`` is not callable, an integer argument has the wrong
        type, or ``factory`` does not return a ``Simulation``.
    ValueError
        If ``steps`` or ``n_runs`` is not positive, ``seed`` is negative,
        the factory returns an already advanced simulation, or runs report
        different metrics.

    Examples
    --------
    >>> from cellsim import SIRGrid
    >>> def make(seed):
    ...     return SIRGrid((15, 15), beta=0.3, gamma=0.1, seed=seed)
    >>> table = run_ensemble(make, steps=5, n_runs=4, seed=0)
    >>> list(table.columns)
    ['S_mean', 'S_std', 'I_mean', 'I_std', 'R_mean', 'R_std']
    >>> table.shape
    (5, 6)
    """
    if not callable(factory):
        raise TypeError(f"factory must be callable, got {type(factory).__name__}")
    steps = validate_positive_int(steps, "steps")
    n_runs = validate_positive_int(n_runs, "n_runs")
    if seed is not None:
        seed = validate_non_negative_int(seed, "seed")

    run_seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(n_runs)]
    frames = []
    for run_seed in run_seeds:
        sim = factory(run_seed)
        if not isinstance(sim, Simulation):
            raise TypeError(
                f"factory must return a Simulation, got {type(sim).__name__}"
            )
        if sim.step_count != 0:
            raise ValueError("factory must return a new simulation (step_count 0)")
        sim.step(steps)
        frames.append(history_to_frame(sim))

    columns = list(frames[0].columns)
    if any(list(frame.columns) != columns for frame in frames):
        raise ValueError("all runs must report the same metrics")
    data = np.stack([frame.to_numpy(dtype=float) for frame in frames])
    result = {}
    for position, name in enumerate(columns):
        result[f"{name}_mean"] = data[:, :, position].mean(axis=0)
        result[f"{name}_std"] = data[:, :, position].std(axis=0)
    return pd.DataFrame(result, index=frames[0].index)
