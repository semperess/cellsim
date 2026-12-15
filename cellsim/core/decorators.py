"""Small decorators used across ``cellsim``: ``timed`` and ``validate_args``."""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from typing import Any, TypeVar

__all__ = ["timed", "validate_args"]

F = TypeVar("F", bound=Callable[..., Any])


def timed(func: F) -> F:
    """Measure how long each call of ``func`` takes.

    The duration of the most recent call, in seconds, is stored on the
    returned wrapper as the attribute ``last_time`` (``None`` before the
    first call). The time is recorded even if the call raises an exception.

    Parameters
    ----------
    func : callable
        The function to wrap.

    Returns
    -------
    callable
        The wrapper; it keeps the name and docstring of ``func``.

    Examples
    --------
    >>> @timed
    ... def add(a, b):
    ...     return a + b
    >>> add.last_time is None
    True
    >>> add(1, 2)
    3
    >>> add.last_time is not None and add.last_time >= 0
    True
    >>> add.__name__
    'add'
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Call the wrapped function and record the elapsed time."""
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            wrapper.last_time = elapsed  # type: ignore[attr-defined]

    wrapper.last_time = None  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def validate_args(**validators: Callable[[Any, str], Any]) -> Callable[[F], F]:
    """Validate named arguments of a function before it runs.

    Each keyword is the name of a parameter of the decorated function and
    each value is a validator called as ``validator(value, name)``, such as
    the functions in :mod:`cellsim.core.validation`. Validators that need
    extra settings can be adapted with :func:`functools.partial`. Arguments
    are matched by name whether they were passed positionally or by keyword,
    and default values are validated too. The return value of a validator is
    ignored; only the exceptions it raises matter.

    Parameters
    ----------
    **validators : callable
        Mapping ``parameter name -> validator``.

    Returns
    -------
    callable
        A decorator that wraps the function and keeps its metadata.

    Raises
    ------
    TypeError
        If a validator is not callable.
    ValueError
        At decoration time, if a name is not a parameter of the function.

    Examples
    --------
    >>> from cellsim.core.validation import validate_probability
    >>> @validate_args(p=validate_probability)
    ... def coin(p):
    ...     return p
    >>> coin(0.5)
    0.5
    >>> coin(p=2)
    Traceback (most recent call last):
        ...
    ValueError: p must be in [0, 1], got 2
    >>> @validate_args(q=validate_probability)
    ... def other(p):
    ...     return p
    Traceback (most recent call last):
        ...
    ValueError: validate_args: 'other' has no parameter(s): 'q'
    """
    for pname, validator in validators.items():
        if not callable(validator):
            raise TypeError(
                f"validator for {pname!r} must be callable, "
                f"got {type(validator).__name__}"
            )

    def decorator(func: F) -> F:
        """Attach the validators to ``func``."""
        signature = inspect.signature(func)
        unknown = [pname for pname in validators if pname not in signature.parameters]
        if unknown:
            names = ", ".join(repr(pname) for pname in unknown)
            raise ValueError(
                f"validate_args: {func.__name__!r} has no parameter(s): {names}"
            )

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Validate the arguments, then call the wrapped function."""
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for pname, validator in validators.items():
                validator(bound.arguments[pname], pname)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
