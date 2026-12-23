"""Compile element-wise functions with Numba.

Numba compiles array operations one by one and cannot compile all NumPy functions that
are used in lambdified expressions. The functions in this module therefore compile the
computation for a **single event** and evaluate that in a parallel loop over all events.
This requires no intermediate arrays.
"""

# cspell:ignore ascontiguousarray biufc sinc ufunc ufuncs
from __future__ import annotations

import builtins
from functools import cache, partial, wraps
from math import prod
from types import CodeType, FunctionType
from typing import TYPE_CHECKING, Any

import numpy as np

from tensorwaves.function._backend import raise_missing_module_error

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


_SINGLE_PRECISION = {
    np.dtype("float64"): np.dtype("float32"),
    np.dtype("complex128"): np.dtype("complex64"),
}

_ELEMENT_WISE_FUNCTIONS = {abs, bool, complex, float, int}
_ELEMENT_WISE_FUNCTIONS |= {np.angle, np.imag, np.real, np.sinc, np.where}
"""Element-wise functions that are not a NumPy `~numpy.ufunc`."""


def is_element_wise(function: Callable) -> bool:
    """Check if a lambdified function only calls functions known to be element-wise.

    Numba can compile reductions such as `numpy.sum` for scalars, but they then return
    the value of a single event instead of a reduction over all events.

    >>> from numpy import exp, sum
    >>> is_element_wise(lambda x: exp(x) + 1)
    True
    >>> is_element_wise(lambda x: x / sum(x))
    False
    """
    if not isinstance(function, FunctionType):
        return False
    code = function.__code__
    if any(isinstance(constant, CodeType) for constant in code.co_consts):
        return False
    namespace = {**vars(builtins), **function.__globals__}
    return all(
        name in get_kernel_functions() or _is_element_wise_object(namespace.get(name))
        for name in code.co_names
    )


def _is_element_wise_object(obj: Any) -> bool:
    if isinstance(obj, np.ufunc):
        return obj.signature is None  # generalized ufuncs operate on array axes
    if isinstance(obj, (bool, int, float, complex)):
        return True
    return any(obj is function for function in _ELEMENT_WISE_FUNCTIONS)


def compile_element_wise(
    kernel: Callable,
    used_arguments: Sequence[bool] | None = None,
    create_fallback: Callable[[], Callable] | None = None,
) -> Callable:
    """Create a parallelized array function from a function that operates on scalars.

    The arguments are broadcast against each other, just like in NumPy. The function is
    compiled when it is first called with a certain combination of argument types.

    >>> function = compile_element_wise(lambda x, a: a * x**2)
    >>> function(np.array([1.0, 2.0, 3.0]), 2.0).tolist()
    [2.0, 8.0, 18.0]
    >>> function(np.array([1.0, 2.0, 3.0]), np.array([[1.0], [2.0]])).tolist()
    [[1.0, 4.0, 9.0], [2.0, 8.0, 18.0]]

    :param kernel: Function that takes and returns scalars.
    :param used_arguments: Indicates which arguments the ``kernel`` uses. Other
        arguments do not affect the shape of the result.
    :param create_fallback: Creates the array function to use instead if Numba cannot
        compile the ``kernel`` for scalars, for instance because the original function
        operates on the axes of an array.
    """
    implementation = _ElementWiseFunction(kernel, used_arguments, create_fallback)

    @wraps(kernel)
    def element_wise_function(*args: Any) -> Any:
        return implementation(*args)

    return element_wise_function


class _ElementWiseFunction:
    """Compile a kernel per combination of argument types and evaluate it."""

    def __init__(
        self,
        kernel: Callable,
        used_arguments: Sequence[bool] | None,
        create_fallback: Callable[[], Callable] | None,
    ) -> None:
        try:
            import numba  # ruff:ignore[import-outside-top-level]
        except ImportError:  # pragma: no cover
            raise_missing_module_error("numba", extras_require="numba")
        self.__scalar_function = kernel
        self.__kernel: Any = numba.njit(error_model="numpy")(kernel)
        self.__used_arguments = used_arguments
        self.__create_fallback = create_fallback
        self.__get_fallback = cache(self.__find_fallback)
        self.__get_output_type = cache(self.__compile)
        self.__create_loop = cache(partial(_create_loop, self.__kernel))

    def __reduce__(self) -> tuple:
        """Leave out the compiled code, because it cannot be pickled."""
        return type(self), (
            self.__scalar_function,
            self.__used_arguments,
            self.__create_fallback,
        )

    def __call__(self, *args: Any) -> Any:
        inputs = self.__remove_unused_arguments(args)
        arrays = [np.asarray(value) for value in inputs]
        output_type = None
        if self.__used_arguments is None or any(self.__used_arguments):
            output_type = self.__get_output_type(tuple(a.dtype for a in arrays))
        if output_type is None:
            return self.__get_fallback()(*args)
        if _is_single_precision(inputs):
            output_type = _SINGLE_PRECISION.get(output_type, output_type)
        return _evaluate(self.__kernel, self.__create_loop, arrays, output_type)

    def __remove_unused_arguments(self, args: tuple) -> list[Any]:
        if self.__used_arguments is None:
            return list(args)
        return [
            arg if is_used else 0.0
            for arg, is_used in zip(args, self.__used_arguments, strict=True)
        ]

    def __find_fallback(self) -> Callable:
        if self.__create_fallback is None:
            msg = "Numba cannot compile the function for scalars"
            raise TypeError(msg)
        return self.__create_fallback()

    def __compile(self, dtypes: tuple[np.dtype, ...]) -> np.dtype | None:
        """Get the output type of the compiled kernel, or `None` if it cannot compile."""
        import numba  # ruff:ignore[import-outside-top-level]
        from numba.core.errors import NumbaError  # ruff:ignore[import-outside-top-level]

        if not dtypes or any(dtype.kind not in "biufc" for dtype in dtypes):
            return None
        argument_types = tuple(numba.from_dtype(dtype) for dtype in dtypes)
        try:
            self.__kernel.compile(argument_types)
        except NumbaError:
            if self.__create_fallback is None:
                raise
            return None
        signature = self.__kernel.overloads[argument_types].signature
        return _to_scalar_dtype(signature.return_type)


def _to_scalar_dtype(numba_type: Any) -> np.dtype | None:
    from numba import types  # ruff:ignore[import-outside-top-level]
    from numba.np.numpy_support import as_dtype  # ruff:ignore[import-outside-top-level]

    if isinstance(numba_type, (types.Boolean, types.Number)):
        return as_dtype(numba_type)
    return None


def _is_single_precision(values: Sequence[Any]) -> bool:
    """Check if NumPy would compute with single precision.

    Python scalars do not affect the precision of NumPy arrays.

    >>> _is_single_precision([np.ones(3, dtype="float32"), 1.0])
    True
    >>> _is_single_precision([np.ones(3), 1.0])
    False
    >>> _is_single_precision([1.0])
    False
    """
    dtypes = {
        np.asarray(value).dtype
        for value in values
        if type(value) not in {bool, int, float, complex}
    }
    return bool(dtypes) and dtypes <= {np.dtype("float32"), np.dtype("complex64")}


def _evaluate(
    compiled_kernel: Callable,
    create_loop: Callable[[tuple[bool, ...]], Callable],
    arrays: list[np.ndarray],
    output_type: np.dtype,
) -> Any:
    """Broadcast arrays and evaluate the kernel over their last axis in parallel."""
    shape = np.broadcast_shapes(*(array.shape for array in arrays))
    if not shape:
        return output_type.type(compiled_kernel(*(array[()] for array in arrays)))
    output = np.empty(shape, output_type)
    if output.size == 0:
        return output
    *leading_shape, n_events = shape
    if prod(leading_shape) > n_events:
        # Few values per row, so avoid the overhead of a function call per row
        rows = output.reshape(1, -1)
        arrays = [
            array if array.ndim == 0 else np.broadcast_to(array, shape).reshape(1, -1)
            for array in arrays
        ]
    else:
        rows = output.reshape(-1, n_events)
        arrays = [
            _flatten_leading_axes(array, tuple(leading_shape)) for array in arrays
        ]
    is_vector = tuple(array.ndim > 0 and array.shape[-1] > 1 for array in arrays)
    loop = create_loop(is_vector)
    for i, row in enumerate(rows):
        args = [
            _select_row(array, i, as_vector=as_vector)
            for array, as_vector in zip(arrays, is_vector, strict=True)
        ]
        loop(row, *args)
    return output


def _flatten_leading_axes(array: np.ndarray, leading_shape: tuple) -> np.ndarray:
    """Create an array with one row per element of the leading axes.

    >>> _flatten_leading_axes(np.ones(5), (2, 3)).shape
    (1, 5)
    >>> _flatten_leading_axes(np.ones((3, 1)), (2, 3)).shape
    (6, 1)
    """
    if array.ndim == 0:
        return array
    if prod(array.shape[:-1]) == 1:
        return array.reshape(1, -1)
    n = array.shape[-1]
    return np.broadcast_to(array, (*leading_shape, n)).reshape(-1, n)


def _select_row(array: np.ndarray, i: int, *, as_vector: bool) -> Any:
    if array.ndim == 0:
        return array[()]
    row = array[i if len(array) > 1 else 0]
    if as_vector:
        return np.ascontiguousarray(row)
    return row[0]


def _create_loop(compiled_kernel: Callable, is_vector: tuple[bool, ...]) -> Callable:
    """Create a parallel loop that indexes only the arguments that are arrays."""
    import numba  # ruff:ignore[import-outside-top-level]

    names = [f"arg{i}" for i in range(len(is_vector))]
    values = [
        f"{name}[i]" if as_vector else name
        for name, as_vector in zip(names, is_vector, strict=True)
    ]
    source = (
        f"def loop(output, {', '.join(names)}):\n"
        "    for i in prange(len(output)):\n"
        f"        output[i] = kernel({', '.join(values)})\n"
    )
    namespace: dict[str, Any] = {"kernel": compiled_kernel, "prange": numba.prange}
    exec(source, namespace)  # ruff:ignore[exec]
    return numba.njit(parallel=True, error_model="numpy")(namespace["loop"])


@cache
def get_kernel_functions() -> dict[str, Callable]:
    """Functions that `.NumbaPrinter` uses in addition to those of NumPy."""
    import numba  # ruff:ignore[import-outside-top-level]

    @numba.njit(error_model="numpy")
    def absolute_square(z: Any) -> Any:
        return z.real * z.real + z.imag * z.imag

    @numba.njit(error_model="numpy")
    def integer_power(base: Any, exponent: int) -> Any:
        result = base
        exponent -= 1
        while exponent:
            if exponent % 2:
                result = result * base  # ruff:ignore[non-augmented-assignment]
            base = base * base  # ruff:ignore[non-augmented-assignment]
            exponent //= 2
        return result

    return {
        "absolute_square": absolute_square,
        "integer_power": integer_power,
    }
