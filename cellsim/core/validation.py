"""Reusable argument validators for ``cellsim``.

Every validator has the signature ``validator(value, name, ...)``. It returns
the (normalised) value when the check passes, raises :class:`TypeError` when
the value has the wrong type and :class:`ValueError` when the type is right
but the value is not acceptable. Every message names the offending parameter.

Booleans are never accepted where an integer or a number is expected, even
though ``bool`` is a subclass of ``int`` in Python.

Because the first two arguments are always ``(value, name)``, validators with
extra settings can be adapted with :func:`functools.partial`, for example
``partial(validate_int_in_range, low=0, high=255)``; this is exactly the form
that :func:`cellsim.core.decorators.validate_args` expects.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from numbers import Integral, Real
from typing import Any

__all__ = [
    "validate_shape",
    "validate_positive_int",
    "validate_non_negative_int",
    "validate_probability",
    "validate_positive_number",
    "validate_non_negative_number",
    "validate_choice",
    "validate_int_in_range",
]


def _is_int(value: Any) -> bool:
    """Return True for integers (including numpy ints) but not for bools."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    """Return True for real numbers (including numpy floats), not for bools."""
    return isinstance(value, Real) and not isinstance(value, bool)


def validate_shape(
    value: Any, name: str = "shape", ndim: int | None = None
) -> tuple[int, ...]:
    """Validate a grid shape: a non-empty tuple of positive integers.

    Parameters
    ----------
    value : Any
        The object to check.
    name : str, optional
        Parameter name used in error messages.
    ndim : int, optional
        If given, the shape must have exactly this many dimensions.

    Returns
    -------
    tuple of int
        The shape with all elements converted to built-in ``int``.

    Raises
    ------
    TypeError
        If ``value`` is not a tuple or one of its items is not an integer.
    ValueError
        If the tuple is empty, contains a non-positive item, or has a length
        different from ``ndim``.

    Examples
    --------
    >>> validate_shape((20, 30))
    (20, 30)
    >>> validate_shape((5,), ndim=2, name="grid")
    Traceback (most recent call last):
        ...
    ValueError: grid must have exactly 2 dimensions, got 1
    >>> validate_shape([20, 30])
    Traceback (most recent call last):
        ...
    TypeError: shape must be a tuple of positive integers, got list
    """
    if not isinstance(value, tuple):
        raise TypeError(
            f"{name} must be a tuple of positive integers, "
            f"got {type(value).__name__}"
        )
    if len(value) == 0:
        raise ValueError(f"{name} must not be empty")
    for index, item in enumerate(value):
        if not _is_int(item):
            raise TypeError(
                f"{name}[{index}] must be an integer, got {type(item).__name__}"
            )
        if item <= 0:
            raise ValueError(
                f"{name} must contain only positive integers, got {value}"
            )
    if ndim is not None and len(value) != ndim:
        raise ValueError(
            f"{name} must have exactly {ndim} dimensions, got {len(value)}"
        )
    return tuple(int(item) for item in value)


def validate_positive_int(value: Any, name: str = "value") -> int:
    """Validate an integer that is strictly greater than zero.

    Parameters
    ----------
    value : Any
        The object to check.
    name : str, optional
        Parameter name used in error messages.

    Returns
    -------
    int
        The value as a built-in ``int``.

    Raises
    ------
    TypeError
        If ``value`` is not an integer (``bool`` is rejected).
    ValueError
        If ``value`` is not positive.

    Examples
    --------
    >>> validate_positive_int(3, "width")
    3
    >>> validate_positive_int(0, "width")
    Traceback (most recent call last):
        ...
    ValueError: width must be a positive integer, got 0
    >>> validate_positive_int(True, "width")
    Traceback (most recent call last):
        ...
    TypeError: width must be an integer, got bool
    """
    if not _is_int(value):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def validate_non_negative_int(value: Any, name: str = "value") -> int:
    """Validate an integer that is greater than or equal to zero.

    Parameters
    ----------
    value : Any
        The object to check.
    name : str, optional
        Parameter name used in error messages.

    Returns
    -------
    int
        The value as a built-in ``int``.

    Raises
    ------
    TypeError
        If ``value`` is not an integer (``bool`` is rejected).
    ValueError
        If ``value`` is negative.

    Examples
    --------
    >>> validate_non_negative_int(0, "steps")
    0
    >>> validate_non_negative_int(-1, "steps")
    Traceback (most recent call last):
        ...
    ValueError: steps must be a non-negative integer, got -1
    >>> validate_non_negative_int(2.0, "steps")
    Traceback (most recent call last):
        ...
    TypeError: steps must be an integer, got float
    """
    if not _is_int(value):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value}")
    return int(value)


def validate_probability(value: Any, name: str = "value") -> float:
    """Validate a probability: a real number in the closed interval [0, 1].

    Parameters
    ----------
    value : Any
        The object to check.
    name : str, optional
        Parameter name used in error messages.

    Returns
    -------
    float
        The value as a built-in ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a real number (``bool`` is rejected).
    ValueError
        If ``value`` is NaN or lies outside [0, 1].

    Examples
    --------
    >>> validate_probability(0.25, "gamma")
    0.25
    >>> validate_probability(1, "gamma")
    1.0
    >>> validate_probability(1.5, "gamma")
    Traceback (most recent call last):
        ...
    ValueError: gamma must be in [0, 1], got 1.5
    >>> validate_probability("0.5", "gamma")
    Traceback (most recent call last):
        ...
    TypeError: gamma must be a number, got str
    """
    if not _is_real(value):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if math.isnan(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return float(value)


def validate_positive_number(value: Any, name: str = "value") -> float:
    """Validate a finite real number that is strictly greater than zero.

    Parameters
    ----------
    value : Any
        The object to check.
    name : str, optional
        Parameter name used in error messages.

    Returns
    -------
    float
        The value as a built-in ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a real number (``bool`` is rejected).
    ValueError
        If ``value`` is NaN, infinite, zero or negative.

    Examples
    --------
    >>> validate_positive_number(2, "population")
    2.0
    >>> validate_positive_number(0, "population")
    Traceback (most recent call last):
        ...
    ValueError: population must be a positive number, got 0
    >>> validate_positive_number("2", "population")
    Traceback (most recent call last):
        ...
    TypeError: population must be a number, got str
    """
    if not _is_real(value):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {value}")
    return float(value)


def validate_non_negative_number(value: Any, name: str = "value") -> float:
    """Validate a finite real number that is greater than or equal to zero.

    Parameters
    ----------
    value : Any
        The object to check.
    name : str, optional
        Parameter name used in error messages.

    Returns
    -------
    float
        The value as a built-in ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a real number (``bool`` is rejected).
    ValueError
        If ``value`` is NaN, infinite or negative.

    Examples
    --------
    >>> validate_non_negative_number(0, "beta")
    0.0
    >>> validate_non_negative_number(-0.5, "beta")
    Traceback (most recent call last):
        ...
    ValueError: beta must be a non-negative number, got -0.5
    >>> validate_non_negative_number(None, "beta")
    Traceback (most recent call last):
        ...
    TypeError: beta must be a number, got NoneType
    """
    if not _is_real(value):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative number, got {value}")
    return float(value)


def validate_choice(value: Any, name: str, allowed: Collection[Any]) -> Any:
    """Validate that ``value`` is one of the ``allowed`` choices.

    Parameters
    ----------
    value : Any
        The object to check.
    name : str
        Parameter name used in error messages.
    allowed : collection
        The accepted values.

    Returns
    -------
    Any
        The unchanged ``value``.

    Raises
    ------
    TypeError
        If all allowed values are strings but ``value`` is not a string.
    ValueError
        If ``value`` is not among the allowed values.

    Examples
    --------
    >>> validate_choice("wrap", "boundary", ("wrap", "fixed"))
    'wrap'
    >>> validate_choice("torus", "boundary", ("wrap", "fixed"))
    Traceback (most recent call last):
        ...
    ValueError: boundary must be one of 'wrap', 'fixed', got 'torus'
    >>> validate_choice(1, "boundary", ("wrap", "fixed"))
    Traceback (most recent call last):
        ...
    TypeError: boundary must be a str, got int
    """
    if all(isinstance(option, str) for option in allowed) and not isinstance(
        value, str
    ):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if value not in allowed:
        options = ", ".join(repr(option) for option in allowed)
        raise ValueError(f"{name} must be one of {options}, got {value!r}")
    return value


def validate_int_in_range(value: Any, name: str, low: int, high: int) -> int:
    """Validate an integer in the closed range ``[low, high]``.

    Parameters
    ----------
    value : Any
        The object to check.
    name : str
        Parameter name used in error messages.
    low : int
        Smallest accepted value (inclusive).
    high : int
        Largest accepted value (inclusive).

    Returns
    -------
    int
        The value as a built-in ``int``.

    Raises
    ------
    TypeError
        If ``value`` is not an integer (``bool`` is rejected).
    ValueError
        If ``value`` is outside ``[low, high]``.

    Examples
    --------
    >>> validate_int_in_range(30, "rule", 0, 255)
    30
    >>> validate_int_in_range(256, "rule", 0, 255)
    Traceback (most recent call last):
        ...
    ValueError: rule must be in the range [0, 255], got 256
    >>> from functools import partial
    >>> check_rule = partial(validate_int_in_range, low=0, high=255)
    >>> check_rule(90, "rule")
    90
    """
    if not _is_int(value):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if not low <= value <= high:
        raise ValueError(
            f"{name} must be in the range [{low}, {high}], got {value}"
        )
    return int(value)
