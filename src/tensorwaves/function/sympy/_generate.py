"""Generate a numerical function for each of the computational backends."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import sympy as sp

from tensorwaves.config import _initialize_tensorflow
from tensorwaves.function._backend import (
    get_backend_modules,
    get_jit_compile_decorator,
    raise_missing_module_error,
)
from tensorwaves.function._numba import (
    compile_element_wise,
    get_kernel_functions,
    is_element_wise,
)
from tensorwaves.function._torch import get_numpy_namespace

from ._printer import (
    JaxPrinter,
    NumbaPrinter,
    TensorflowPrinter,
    TorchPrinter,
    integer_power,
)
from ._tree import find_free_symbols

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sympy.printing.printer import Printer

SELF_COMPILING_BACKENDS = frozenset({"numba", "torch"})
"""Backends for which `generate_function` already applies JIT compilation.

Functions for other backends have to be compiled by the caller. JAX and TensorFlow
determine the types of the arguments while tracing, so they can compile a function that
still has to generate its code.
"""


class Program(NamedTuple):
    """Function body that consists of assignments and a result."""

    arguments: Sequence[sp.Basic]
    assignments: Sequence[tuple[sp.Symbol, sp.Expr]]
    result: sp.Basic


def generate_function(program: Program, backend: str, use_jit: bool | None) -> Callable:
    """Express a program in a computational backend.

    :param use_jit: Only used for `SELF_COMPILING_BACKENDS`.
    """
    if backend == "jax":
        return _generate_jax(program)
    if backend == "numba":
        return _generate_numba(program, use_jit)
    if backend == "tensorflow":
        return _generate_tensorflow(program)
    if backend == "torch":
        return _generate_torch(program, use_jit)
    return _print_function(program, get_backend_modules(backend))


def _generate_jax(program: Program) -> Callable:
    import jax.numpy as jnp  # ruff:ignore[import-outside-top-level]
    import jax.scipy as jsp  # ruff:ignore[import-outside-top-level]

    return _print_function(program, [jnp, jsp.special], JaxPrinter())


def _generate_numba(program: Program, use_jit: bool | None) -> Callable:
    generate_numpy = partial(_print_function, program, "numpy")
    if use_jit is False:
        return generate_numpy()
    kernel = _print_function(program, [get_kernel_functions(), "numpy"], NumbaPrinter())
    if not is_element_wise(kernel):
        return generate_numpy()
    used_symbols = find_free_symbols(_to_tuple(program))
    return compile_element_wise(
        kernel,
        used_arguments=[symbol in used_symbols for symbol in program.arguments],
        create_fallback=generate_numpy,
    )


def _generate_tensorflow(program: Program) -> Callable:
    try:
        tnp = _initialize_tensorflow().experimental.numpy
    except ImportError:  # pragma: no cover
        raise_missing_module_error("tensorflow", extras_require="tf")
    functions = {
        "imag": partial(_get_part, "imag", tnp.imag),
        "integer_power": integer_power,
        "len": _get_static_length,
        "real": partial(_get_part, "real", tnp.real),
    }
    return _print_function(program, [functions, tnp], TensorflowPrinter())


def _get_static_length(array: Any) -> int:
    """Get the number of events, also from a symbolic tensor in a TensorFlow graph."""
    return array.shape[0]


def _get_part(name: str, function: Callable, value: Any) -> Any:
    """Keep the parts of Python numbers weakly typed, so that they can be single precision."""
    return getattr(value, name) if isinstance(value, complex) else function(value)


def _generate_torch(program: Program, use_jit: bool | None) -> Callable:
    functions = {**get_numpy_namespace(), "integer_power": integer_power}
    function = _print_function(program, [functions], TorchPrinter())
    return get_jit_compile_decorator("torch", use_jit)(function)


def _print_function(
    program: Program, modules: Any, printer: Printer | None = None
) -> Callable:
    """Print a program with :func:`~sympy.utilities.lambdify.lambdify`.

    SymPy only accepts assignments as the result of its ``cse`` argument. The expression
    itself is then only used to find symbols and functions.
    """
    return sp.lambdify(
        program.arguments,
        _to_tuple(program),
        modules=modules,
        printer=printer,
        cse=lambda _: (program.assignments, program.result),
    )


def _to_tuple(program: Program) -> sp.Tuple:
    return sp.Tuple(program.result, *(value for _, value in program.assignments))
