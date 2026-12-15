"""Well-mixed SIR model and fitting of its parameters to observed data."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from ..core.validation import (
    validate_non_negative_number,
    validate_positive_int,
    validate_positive_number,
)

__all__ = ["sir_ode", "fit_sir", "BETA_BOUNDS", "GAMMA_BOUNDS"]

#: Allowed range of the fitted transmission rate (per day, strictly positive).
BETA_BOUNDS = (1e-4, 5.0)
#: Allowed range of the fitted recovery rate (per day, strictly positive).
GAMMA_BOUNDS = (1e-4, 2.0)

# Several starting points make the fit robust against local minima.
_STARTS = ((0.3, 0.1), (1.0, 0.3), (0.1, 0.05))


def sir_ode(
    beta: float, gamma: float, s0: float, i0: float, r0: float, days: int
) -> np.ndarray:
    """Solve the well-mixed SIR model with ``scipy.integrate.solve_ivp``.

    The equations are ``dS/dt = -beta*S*I/N``, ``dI/dt = beta*S*I/N -
    gamma*I`` and ``dR/dt = gamma*I`` with ``N = s0 + i0 + r0``. The initial
    values may be counts or fractions; the output uses the same units.

    Parameters
    ----------
    beta : float
        Transmission rate per day; non-negative.
    gamma : float
        Recovery rate per day; non-negative.
    s0, i0, r0 : float
        Initial susceptible, infected and recovered amounts; non-negative,
        with a positive sum.
    days : int
        Number of days to simulate; a positive integer.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(days + 1, 3)`` with the columns S, I, R at
        days 0, 1, ..., ``days``.

    Raises
    ------
    TypeError
        If a numeric argument has the wrong type (``bool`` is rejected) or
        ``days`` is not an integer.
    ValueError
        If a rate or initial value is negative or not finite, all initial
        values are zero, or ``days`` is not positive.
    RuntimeError
        If the numerical integration fails.

    Examples
    --------
    >>> out = sir_ode(beta=0.4, gamma=0.1, s0=990, i0=10, r0=0, days=30)
    >>> out.shape
    (31, 3)
    >>> out[0].tolist()
    [990.0, 10.0, 0.0]
    >>> bool(abs(out.sum(axis=1) - 1000).max() < 1e-6)
    True
    >>> sir_ode(-1, 0.1, 990, 10, 0, 30)
    Traceback (most recent call last):
        ...
    ValueError: beta must be a non-negative number, got -1
    """
    beta = validate_non_negative_number(beta, "beta")
    gamma = validate_non_negative_number(gamma, "gamma")
    s0 = validate_non_negative_number(s0, "s0")
    i0 = validate_non_negative_number(i0, "i0")
    r0 = validate_non_negative_number(r0, "r0")
    days = validate_positive_int(days, "days")
    total = s0 + i0 + r0
    if total <= 0:
        raise ValueError("s0 + i0 + r0 must be positive")

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        """Right-hand side of the SIR equations."""
        s, i, _r = y
        new_infections = beta * s * i / total
        recoveries = gamma * i
        return [-new_infections, new_infections - recoveries, recoveries]

    solution = solve_ivp(
        rhs,
        (0.0, float(days)),
        [s0, i0, r0],
        t_eval=np.arange(days + 1, dtype=float),
        method="LSODA",
        rtol=1e-8,
        atol=1e-10,
    )
    if not solution.success:
        raise RuntimeError(f"SIR integration failed: {solution.message}")
    result = solution.y.T.copy()
    result[0] = (s0, i0, r0)  # the solver may add rounding noise at day 0
    return result


def _as_series(values: Any, name: str) -> np.ndarray:
    """Convert to a validated 1D float array of non-negative finite numbers."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        raise TypeError(
            f"{name} must be a sequence of numbers, got {type(values).__name__}"
        )
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must contain only numbers") from error
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {array.ndim} dimensions")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    if (array < 0).any():
        raise ValueError(f"{name} must not contain negative values")
    return array


def fit_sir(observed_infected: Any, population: float) -> dict[str, float]:
    """Fit ``beta`` and ``gamma`` of the SIR model to an infected curve.

    The model is started from ``I(0) = observed_infected[0]``, ``R(0) = 0``
    and ``S(0) = population - I(0)``. ``beta`` and ``gamma`` are found with
    ``scipy.optimize.least_squares`` by minimising the difference between
    the modelled and the observed number of infected people on each day.
    Both parameters are bounded and strictly positive: ``beta`` lies in
    :data:`BETA_BOUNDS` and ``gamma`` in :data:`GAMMA_BOUNDS`.

    Parameters
    ----------
    observed_infected : array-like of float
        Number of currently infected people on days 0, 1, 2, ...; at least
        three finite, non-negative values, the first one positive.
    population : float
        Total population ``N``; positive and not smaller than any observed
        value.

    Returns
    -------
    dict
        ``{"beta": ..., "gamma": ..., "rmse": ...}`` with Python floats; the
        rates are per day and ``rmse`` is the root-mean-square error in the
        units of ``observed_infected``.

    Raises
    ------
    TypeError
        If ``observed_infected`` is not a sequence of numbers or
        ``population`` is not a number.
    ValueError
        If the series is empty, not one-dimensional, shorter than three
        values, contains negative or non-finite values, starts with zero, or
        exceeds ``population``; or if ``population`` is not positive.

    Examples
    --------
    >>> truth = sir_ode(0.4, 0.1, s0=9990, i0=10, r0=0, days=60)[:, 1]
    >>> fit = fit_sir(truth, population=10000)
    >>> round(fit["beta"], 2), round(fit["gamma"], 2)
    (0.4, 0.1)
    >>> fit["rmse"] < 0.1
    True
    >>> fit_sir([], 1000)
    Traceback (most recent call last):
        ...
    ValueError: observed_infected must not be empty
    """
    observed = _as_series(observed_infected, "observed_infected")
    population = validate_positive_number(population, "population")
    if observed.size < 3:
        raise ValueError("observed_infected must contain at least 3 values")
    if observed[0] <= 0:
        raise ValueError("the first value of observed_infected must be positive")
    if observed.max() > population:
        raise ValueError("observed_infected must not exceed population")

    days = observed.size - 1
    i0 = float(observed[0])

    def residuals(params: np.ndarray) -> np.ndarray:
        """Modelled minus observed infected for the given (beta, gamma)."""
        model = sir_ode(params[0], params[1], population - i0, i0, 0.0, days)
        return model[:, 1] - observed

    lower = [BETA_BOUNDS[0], GAMMA_BOUNDS[0]]
    upper = [BETA_BOUNDS[1], GAMMA_BOUNDS[1]]
    best = None
    for start in _STARTS:
        result = least_squares(
            residuals, x0=start, bounds=(lower, upper), x_scale="jac"
        )
        if best is None or result.cost < best.cost:
            best = result
    return {
        "beta": float(best.x[0]),
        "gamma": float(best.x[1]),
        "rmse": float(np.sqrt(np.mean(best.fun**2))),
    }
