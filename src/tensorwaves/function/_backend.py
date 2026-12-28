"""Computational back-end handling."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial, wraps
from typing import TYPE_CHECKING
from warnings import warn

from tensorwaves.config import _initialize_tensorflow, initialize

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Any, NoReturn, ParamSpec, TypeVar

    P = ParamSpec("P")
    T = TypeVar("T")


def find_function(function_name: str, backend: str) -> Callable:
    backend_modules = get_backend_modules(backend)
    if isinstance(backend_modules, dict) and function_name in backend_modules:
        return backend_modules[function_name]
    if isinstance(backend_modules, (tuple, list)):
        for module in backend_modules:
            if isinstance(module, dict):
                module_dict = module
            else:
                module_dict = module.__dict__
            if function_name in module_dict:
                return module_dict[function_name]
    msg = f'Could not find function "{function_name}" in backend "{backend}"'
    raise ValueError(msg)


def get_backend_modules(backend: str | tuple | dict) -> str | tuple | dict:
    """Preprocess the backend argument passed to `~sympy.utilities.lambdify.lambdify`.

    In `~sympy.utilities.lambdify.lambdify` the backend is specified via the ``modules``
    argument. Several back-ends can be specified by passing a `tuple` or dict`.
    """
    if isinstance(backend, str):
        if backend == "jax":
            initialize("jax")
            import jax.numpy as jnp
            import jax.scipy as jsp

            return jnp, jsp.special
        if backend in {"numpy", "numba"}:
            import numpy as np

            return np, np.__dict__
            # returning only np.__dict__ does not work well with conditionals
        if backend == "tensorflow":
            try:
                tf = _initialize_tensorflow()
                tnp = tf.experimental.numpy
            except ImportError:  # pragma: no cover
                raise_missing_module_error("tensorflow", extras_require="tf")
            return tnp.__dict__, tf
        if backend == "torch":
            initialize("torch")
            from tensorwaves.function._torch import get_numpy_namespace

            return (get_numpy_namespace(),)

    return backend


def get_jit_compile_decorator(
    backend: str, use_jit: bool | None
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    if backend == "torch" and not use_jit:
        from tensorwaves.function._torch import accept_arrays

        return accept_arrays
    if use_jit is None:
        if backend.lower() == "tensorflow":
            return partial(_compile_tensorflow, allow_fallback=True)  # ty:ignore[invalid-argument-type]
        backends_supporting_jit = {"jax", "numba"}
        if backend.lower() in backends_supporting_jit:
            return jit_compile(backend)
        return _do_not_compile
    if use_jit:
        return jit_compile(backend)
    return _do_not_compile


def jit_compile(backend: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    backend = backend.lower()
    if backend == "jax":
        try:
            import jax
        except ImportError:  # pragma: no cover
            raise_missing_module_error("jax", extras_require="jax")
        return jax.jit

    if backend == "numba":
        try:
            import numba
        except ImportError:  # pragma: no cover
            raise_missing_module_error("numba", extras_require="numba")
        return numba.jit(forceobj=True, parallel=True)

    if backend == "tensorflow":
        return _compile_tensorflow

    if backend == "torch":
        return _compile_torch

    msg = f"Backend {backend} does not yet support JIT compilation"
    warn(msg, category=UserWarning, stacklevel=3)
    return _do_not_compile


def _compile_tensorflow(
    function: Callable[P, T], *, allow_fallback: bool = False
) -> Callable[P, T]:
    """Compile a function with XLA through `tf.function <tensorflow.function>`.

    Arguments are converted to tensors, because :func:`tensorflow.function` creates a
    new trace for each value of a Python scalar.

    :param allow_fallback: Run the function as a TensorFlow graph without XLA if XLA
        fails to compile it, for instance because it does not support an operation.
    """
    implementation = _TensorFlowFunction(function, allow_fallback)

    @wraps(function)
    def compiled_function(*args: P.args, **kwargs: P.kwargs) -> T:
        return implementation(*args, **kwargs)

    return compiled_function


class _TensorFlowFunction:
    """Run a function with XLA, or as a TensorFlow graph if XLA cannot compile it."""

    def __init__(self, function: Callable, allow_fallback: bool) -> None:
        try:
            self.__tf: Any = _initialize_tensorflow()
        except ImportError:  # pragma: no cover
            raise_missing_module_error("tensorflow", extras_require="tf")
        self.__function = function
        self.__allow_fallback = allow_fallback
        self.__xla_function = self.__tf.function(
            function, autograph=False, jit_compile=True
        )
        self.__graph_function = self.__tf.function(function, autograph=False)
        self.__use_xla = True

    def __reduce__(self) -> tuple:
        """Leave out the compiled code, because it cannot be pickled."""
        return type(self), (self.__function, self.__allow_fallback)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        tensors = _convert_to_tensors(args)
        if not self.__use_xla:
            return self.__graph_function(*tensors, **kwargs)
        errors = self.__tf.errors
        try:
            return self.__xla_function(*tensors, **kwargs)
        except (errors.InvalidArgumentError, errors.UnimplementedError) as error:
            if not self.__allow_fallback:
                raise
            # This raises an error as well if the input is invalid
            result = self.__graph_function(*tensors, **kwargs)
            self.__use_xla = False
            msg = f"Running TensorFlow function without XLA, because: {error.message}"
            warn(msg, category=UserWarning, stacklevel=3)
            return result


def _convert_to_tensors(args: Iterable[T]) -> list[T]:
    """Convert arguments to tensors without promoting single-precision arrays.

    Arguments can also be mappings, such as a `.DataSample`.

    Python scalars do not affect the precision of an operation in eager mode, but would
    do so once they are 64-bit tensors.
    """
    tf = _initialize_tensorflow()
    asarray = tf.experimental.numpy.asarray

    def convert_array(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {key: convert_array(array) for key, array in value.items()}
        if value is None or isinstance(value, (int, float, complex)):
            return value
        return asarray(value)

    tensors = [convert_array(arg) for arg in args]
    dtypes = {value.dtype for value in tf.nest.flatten(tensors) if tf.is_tensor(value)}
    is_single_precision = bool(dtypes) and dtypes <= {tf.float32, tf.complex64}

    def convert(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {key: convert(scalar) for key, scalar in value.items()}
        if value is None or tf.is_tensor(value):
            return value
        if is_single_precision:
            dtype = tf.complex64 if isinstance(value, complex) else tf.float32
            return tf.constant(value, dtype)
        return asarray(value)

    return [convert(tensor) for tensor in tensors]


def _compile_torch(function: Callable[P, T]) -> Callable[P, T]:
    """Compile a function with :func:`torch.compile` once it is first called."""
    initialize("torch")
    from tensorwaves.function._torch import CompiledFunction

    implementation = CompiledFunction(function)

    @wraps(function)
    def compiled_function(*args: P.args, **kwargs: P.kwargs) -> T:
        return implementation(*args, **kwargs)

    return compiled_function


def _do_not_compile(function: Callable[P, T]) -> Callable[P, T]:
    return function


def raise_missing_module_error(
    module_name: str, *, extras_require: str = ""
) -> NoReturn:
    """Raise an `ImportError` with install instructions.

    >>> raise_missing_module_error("missing")
    Traceback (most recent call last):
        ...
    ImportError: Module missing not installed.
    >>> raise_missing_module_error("missing", extras_require="extras")
    Traceback (most recent call last):
        ...
    ImportError: Module missing not installed. Reinstall tensorwaves with:
    <BLANKLINE>
      pip install tensorwaves[extras]
    <BLANKLINE>
    """
    error_message = f"Module {module_name} not installed."
    if extras_require:
        error_message += (
            " Reinstall tensorwaves with:\n\n"
            f"  pip install tensorwaves[{extras_require}]\n"
        )
    raise ImportError(error_message)
