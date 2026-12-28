"""Validation of mappings from parameter names to parameter values."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping


def validate_parameter_names(parameters: Mapping[Any, Any], /) -> None:
    """Check that all keys are strings and not, for instance, SymPy symbols.

    Parameter values are ignored, so that this check can be used on the arguments of
    functions that are traced by a JIT compiler.

    >>> import sympy as sp
    >>> validate_parameter_names({"a": 1.0})
    >>> validate_parameter_names({"a": 1.0, sp.Symbol("b"): 2.0})
    Traceback (most recent call last):
        ...
    TypeError: Parameter names have to be of type str, but got b (Symbol). Use str() to convert symbols to parameter names.
    """
    if all(isinstance(name, str) for name in parameters):
        return
    listing = ", ".join(
        f"{name} ({type(name).__name__})"
        for name in parameters
        if not isinstance(name, str)
    )
    msg = (
        f"Parameter names have to be of type str, but got {listing}. Use str() to"
        " convert symbols to parameter names."
    )
    raise TypeError(msg)
