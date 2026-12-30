"""Defines estimators which estimate a model's ability to represent the data.

All estimators have to implement the `.Estimator` interface.

On the JAX and TensorFlow backends, estimators keep the data as it was at construction
and JIT-compile their analytic gradient. On the JAX backend, they also JIT-compile their
analytic Hessian. On the PyTorch backend, estimators copy the data at construction as
well, but compute the gradient and Hessian without compiling them. Estimators of the
same type share the compiled derivatives if their functions are the same or derived from
each other through `~.ParametrizedFunction.with_parameters`.

On a CPU, the JAX backend computes the gradient over a large data sample in chunks of
events. The function therefore has to compute the value for each event independently of
the other events. If it does not, set the ``gradient_chunk_size`` of the estimator to at
least the size of the largest data sample.

On a GPU, the JAX backend computes an estimator in one compiled computation and sends
the values of all scalar parameters in a single array. This requires double-precision
data.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, get_args, overload

import numpy as np

from tensorwaves.config import initialize
from tensorwaves.data._data_sample import get_number_of_events
from tensorwaves.data.transform import SympyDataTransformer
from tensorwaves.function import ParametrizedBackendFunction, _torch
from tensorwaves.function._backend import (
    _convert_to_tensors,
    find_function,
    get_jit_compile_decorator,
)
from tensorwaves.function._parameters import validate_parameter_names
from tensorwaves.function.sympy import create_parametrized_function, prepare_caching
from tensorwaves.interface import (
    Array,
    DataSample,
    DataTransformer,
    Estimator,
    FloatArray,
    ParameterType,
    ParameterValue,
    ParametrizedFunction,
)

if TYPE_CHECKING:
    import logging
    from collections.abc import Callable, Generator, Hashable, Iterable, Mapping

    import sympy as sp

EstimatorBackend = Literal["jax", "numba", "numpy", "tensorflow", "torch"]
"""Computational backend with which an estimator can compute its sums.

This set is smaller than what :func:`.create_function` accepts, because that function
passes any other backend name on to :func:`~sympy.utilities.lambdify.lambdify`.
"""

_GRADIENT_CHUNK_SIZE = 25_000
"""Default for the ``gradient_chunk_size`` of an estimator with JAX on a CPU.

Larger chunks are faster for small models and smaller chunks for models with many
parameters. See `_chunk_backward_pass`.
"""


def create_cached_function(
    expression: sp.Expr,
    parameters: Mapping[sp.Basic, ParameterValue],
    backend: str,
    free_parameters: Iterable[sp.Basic],
    *,
    use_cse: bool = True,
) -> tuple[ParametrizedFunction[DataSample, Array], DataTransformer]:
    """Create a function and data transformer for cached computations.

    Once it is known which parameters in an expression are to be optimized, this
    function makes it easy to cache constant sub-trees.

    :param expression: The `~sympy.core.expr.Expr` that should be expressed in a
        computational backend.
    :param parameters: Symbols in the ``expression`` that should be interpreted as
        parameters. The values in this mapping will be used in the returned
        :attr:`.ParametrizedFunction.parameters`.
    :param backend: The computational backend to which in which to express the input
        ``expression``.
    :param free_parameters: Symbols in the expression that change and should not be
        cached.
    :param use_cse: See :func:`.create_parametrized_function`.

    :returns: A 'cached' `.ParametrizedFunction` with only the free
        `~.ParametrizedFunction.parameters` that are to be optimized and a
        `.DataTransformer` that needs to be used to transform a data sample for the
        original expression to the cached function.

    .. seealso::

        This function is an extension of :func:`.prepare_caching` and
        :func:`.create_parametrized_function`. :doc:`/usage/caching` shows how to use
        this function.
    """
    cache_expression, transformer_expressions = prepare_caching(
        expression, parameters, free_parameters
    )
    free_parameter_values = {
        par: value for par, value in parameters.items() if par in free_parameters
    }
    cached_function = create_parametrized_function(
        cache_expression, free_parameter_values, backend, use_cse=use_cse
    )
    cache_transformer = SympyDataTransformer.from_sympy(
        transformer_expressions, backend, use_cse=use_cse
    )
    return cached_function, cache_transformer


def _determine_backend(function: Callable, backend: str | None) -> EstimatorBackend:
    """Select the backend of an estimator and check that estimators support it.

    >>> _determine_backend(function=abs, backend=None)
    'numpy'
    >>> _determine_backend(function=abs, backend="math")
    Traceback (most recent call last):
        ...
    ValueError: Backend must be one of ['jax', 'numba', 'numpy', 'tensorflow', 'torch'], got "math"
    """
    if backend is None:
        backend = getattr(function, "backend", None)
    if backend is None:
        return "numpy"
    supported_backends = get_args(EstimatorBackend)
    if backend not in supported_backends:
        msg = f'Backend must be one of {sorted(supported_backends)}, got "{backend}"'
        raise ValueError(msg)
    return backend  # ty:ignore[invalid-explicit-return]


def _coerce_parameter_types(
    parameters: Mapping[str, ParameterType], /
) -> dict[str, ParameterType]:
    """Normalize to `float` or `complex`, so that JIT compilers see stable input types.

    An `int` value would otherwise trigger a re-trace once it becomes a `float`.
    """
    validate_parameter_names(parameters)
    return {name: _coerce_parameter_value(value) for name, value in parameters.items()}


def _coerce_parameter_value(value: ParameterType) -> ParameterType:
    """Convert scalars to `float` or `complex` and add an event axis to arrays.

    The trailing axis lets arrays of parameter values broadcast against the event axis
    of the data samples. Zero-dimensional arrays, such as JAX tracers of a scalar, are
    returned unchanged, so that JAX transformations can be applied to an estimator.

    >>> _coerce_parameter_value(1)
    1.0
    >>> _coerce_parameter_value(np.complex64(1 + 2j))
    (1+2j)
    >>> _coerce_parameter_value(np.array([1.0, 2.0])).shape
    (2, 1)
    """
    if isinstance(
        value,
        (complex, np.complexfloating),  # cspell:ignore complexfloating
    ):
        return complex(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if getattr(value, "ndim", 0) >= 1:
        return value[..., None]
    return value


def _conjugate_complex_gradient(
    gradient: Mapping[str, ParameterValue], /
) -> dict[str, ParameterValue]:
    """Conjugate the output of :func:`jax.grad`.

    For complex-valued parameters, :func:`jax.grad` returns ∂f/∂x - i∂f/∂y. Its
    conjugate is a complex number whose real and imaginary parts are (∂f/∂x, ∂f/∂y).
    """
    return {name: value.conjugate() for name, value in gradient.items()}


def gradient_creator(
    function: Callable[[Mapping[str, ParameterValue]], ParameterValue],
    backend: EstimatorBackend | None = None,
) -> Callable[[Mapping[str, ParameterValue]], dict[str, ParameterValue]]:
    """Create a function that computes the gradient with respect to the parameters.

    The ``function`` has to return a single real number. Any other output raises a
    `TypeError` when the gradient is computed. Use :func:`jacobian_creator` for
    functions that return an array.

    If no ``backend`` is given, it is the backend that the ``function`` exposes through
    a ``backend`` attribute, or NumPy if there is none.
    """
    backend = _determine_backend(function, backend)
    if backend == "jax":
        initialize("jax")
        import jax  # ruff:ignore[import-outside-top-level]

        gradient = jax.grad(function)

        def conjugated_gradient(
            parameters: Mapping[str, ParameterValue],
        ) -> dict[str, ParameterValue]:
            validate_parameter_names(parameters)
            return _conjugate_complex_gradient(gradient(parameters))

        return conjugated_gradient

    if backend == "tensorflow":
        gradient = _differentiate_tensorflow(_require_real_scalar(function))

        def tensorflow_gradient(
            parameters: Mapping[str, ParameterValue],
        ) -> dict[str, ParameterValue]:
            (tensors,) = _convert_to_tensors([_coerce_parameter_types(parameters)])
            return _to_numpy(gradient(tensors))

        return tensorflow_gradient

    if backend == "torch":
        initialize("torch")
        torch_gradient = _torch.differentiate(function)
        return lambda parameters: torch_gradient(_coerce_parameter_types(parameters))

    def raise_gradient_not_implemented(
        parameters: Mapping[str, ParameterValue],
    ) -> dict[str, ParameterValue]:
        msg = f"Gradient not implemented for back-end {backend}."
        raise NotImplementedError(msg)

    return raise_gradient_not_implemented


def _require_real_scalar(function: Callable[..., Any], /) -> Callable[..., Any]:
    """Raise an error if a TensorFlow function does not return a single real number.

    `tf.GradientTape` does not check this. It would silently sum the derivatives of all
    outputs and ignore their imaginary parts.
    """
    import tensorflow as tf  # ruff:ignore[import-outside-top-level]

    def checked_function(*args: Any) -> Any:
        value = tf.convert_to_tensor(function(*args))
        if value.shape.rank != 0 or value.dtype.is_complex:
            msg = (
                "Gradient requires a function that returns a single real number, but"
                f" got shape {tuple(value.shape)} and data type {value.dtype.name}"
            )
            raise TypeError(msg)
        return value

    return checked_function


def _differentiate_tensorflow(function: Callable[..., Any]) -> Callable[..., Any]:
    """Differentiate a real-valued function with respect to its first argument.

    TensorFlow defines the gradient for a complex-valued parameter as ∂f/∂x + i∂f/∂y, so
    unlike with :func:`jax.grad`, it does not have to be conjugated.
    """
    initialize("tensorflow")
    import tensorflow as tf  # ruff:ignore[import-outside-top-level]

    def gradient(parameters: Mapping[str, Any], *args: Any) -> dict[str, Any]:
        parameters = dict(parameters)
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(parameters)
            value = function(parameters, *args)
        with _ignore_cast_warnings():
            return tape.gradient(
                value,
                parameters,
                unconnected_gradients=tf.UnconnectedGradients.ZERO,
            )

    return gradient


def jacobian_creator(
    function: Callable[[Mapping[str, ParameterValue]], ParameterType],
    backend: EstimatorBackend | None = None,
) -> Callable[[Mapping[str, ParameterValue]], dict[str, Array]]:
    """Create a function that computes derivatives of an array of real numbers.

    In contrast to :func:`gradient_creator`, the ``function`` can return an array, such
    as the intensity for each point in a `.DataSample`. The result contains one array of
    that shape for each parameter. For a complex parameter, its real and imaginary part
    are the derivatives with respect to the real and imaginary part of the parameter.

    >>> import numpy as np
    >>> data = {"x": np.array([1.0, 2.0, 3.0])}
    >>> jacobian = jacobian_creator(
    ...     lambda parameters: parameters["a"] ** 2 * data["x"], backend="jax"
    ... )
    >>> jacobian({"a": 0.5})["a"].tolist()
    [1.0, 2.0, 3.0]

    The derivatives are computed with forward-mode differentiation, which is efficient
    if there are more array elements than parameters. Except on the PyTorch backend, the
    computation is JIT-compiled in the first call, so the ``function`` should not depend
    on variables that change between calls.

    See :func:`gradient_creator` for how the ``backend`` is determined.
    """
    backend = _determine_backend(function, backend)
    if backend == "jax":
        differentiate = _jit_compile(_create_jax_jacobian(function), backend)
    elif backend == "tensorflow":
        differentiate = _jit_compile(_create_tensorflow_jacobian(function), backend)
    elif backend == "torch":
        differentiate = _create_torch_jacobian(function)
    else:

        def raise_jacobian_not_implemented(
            parameters: Mapping[str, ParameterValue],
        ) -> dict[str, Array]:
            msg = f"Jacobian not implemented for back-end {backend}."
            raise NotImplementedError(msg)

        return raise_jacobian_not_implemented

    def jacobian(parameters: Mapping[str, ParameterValue]) -> dict[str, Array]:
        _validate_scalar_parameters(parameters)
        coerced_parameters = _coerce_parameter_types(parameters)
        if backend == "tensorflow":
            (tensors,) = _convert_to_tensors([coerced_parameters])
            return _to_numpy(differentiate(tensors))
        return differentiate(coerced_parameters)

    return jacobian


def _create_jax_jacobian(function: Callable[..., Any], /) -> Callable[..., Any]:
    initialize("jax")
    import jax  # ruff:ignore[import-outside-top-level]
    import jax.numpy as jnp  # ruff:ignore[import-outside-top-level]

    def jacobian(parameters: Mapping[str, Any]) -> dict[str, Any]:
        parameters = {name: jnp.asarray(value) for name, value in parameters.items()}
        directions = _create_directions(parameters, jnp.iscomplexobj)
        tangents = {
            name: jnp.array(
                [step if name == other else 0 for other, step in directions],
                dtype=value.dtype,
            )
            for name, value in parameters.items()
        }

        def differentiate(tangent: Mapping[str, Any]) -> Any:
            value, derivative = jax.jvp(function, (parameters,), (tangent,))
            _require_real_values(is_complex=jnp.iscomplexobj(value))
            return derivative

        derivatives = jax.vmap(differentiate)(tangents)  # cspell:ignore vmap
        return _merge_directions(directions, derivatives)

    return jacobian


def _create_tensorflow_jacobian(function: Callable[..., Any], /) -> Callable[..., Any]:
    initialize("tensorflow")
    import tensorflow as tf  # ruff:ignore[import-outside-top-level]

    def differentiate(parameters: dict[str, Any], name: str, step: complex) -> Any:
        parameter = parameters[name]
        tangent = tf.constant(step, dtype=parameter.dtype)  # ty:ignore[invalid-argument-type]
        # cspell:ignore autodiff
        with tf.autodiff.ForwardAccumulator(parameter, tangent) as accumulator:
            value = tf.convert_to_tensor(function(parameters))
        _require_real_values(is_complex=value.dtype.is_complex)
        return accumulator.jvp(
            value, unconnected_gradients=tf.UnconnectedGradients.ZERO
        )

    def jacobian(parameters: Mapping[str, Any]) -> dict[str, Any]:
        parameters = dict(parameters)
        directions = _create_directions(parameters, lambda v: v.dtype.is_complex)
        with _ignore_cast_warnings():
            derivatives = [differentiate(parameters, *d) for d in directions]
        return _merge_directions(directions, derivatives, to_complex=tf.complex)

    return jacobian


def _create_torch_jacobian(function: Callable[..., Any], /) -> Callable[..., Any]:
    initialize("torch")

    def differentiate(parameters: Mapping[str, Any], name: str, step: complex) -> Any:
        derivative = _torch.differentiate_along(function, parameters, name, step)
        _require_real_values(is_complex=derivative.is_complex())
        return derivative.detach().cpu().numpy()

    def jacobian(parameters: Mapping[str, Any]) -> dict[str, Any]:
        directions = _create_directions(parameters, np.iscomplexobj)
        derivatives = [differentiate(parameters, *d) for d in directions]
        return _merge_directions(directions, derivatives)

    return jacobian


def _create_directions(
    parameters: Mapping[str, Any], is_complex: Callable[[Any], bool]
) -> list[tuple[str, complex]]:
    """List the steps in parameter space along which to compute derivatives.

    >>> _create_directions({"a": 1.0, "z": 1j}, lambda v: isinstance(v, complex))
    [('a', 1), ('z', 1), ('z', 1j)]
    """
    return [
        (name, step)
        for name, value in parameters.items()
        for step in ([1, 1j] if is_complex(value) else [1])
    ]


def _merge_directions(
    directions: Iterable[tuple[str, complex]],
    derivatives: Iterable[Any],
    to_complex: Callable[[Any, Any], Any] = lambda real, imag: real + 1j * imag,
) -> dict[str, Any]:
    """Combine the derivatives to the real and imaginary part of each parameter.

    >>> directions = [("a", 1), ("z", 1), ("z", 1j)]
    >>> _merge_directions(directions, [3.0, 4.0, 5.0])
    {'a': 3.0, 'z': (4+5j)}
    """
    jacobian: dict[str, Any] = {}
    for (name, _), derivative in zip(directions, derivatives, strict=True):
        if name in jacobian:
            jacobian[name] = to_complex(jacobian[name], derivative)
        else:
            jacobian[name] = derivative
    return jacobian


def _require_real_values(*, is_complex: bool) -> None:
    if is_complex:
        msg = "Jacobian requires a function that returns real numbers, but got complex"
        raise TypeError(msg)


@contextmanager
def _ignore_cast_warnings() -> Generator[None]:
    """Hide warnings about discarded imaginary parts.

    The gradient for a real parameter in a complex expression **is** the real part.
    """
    import tensorflow as tf  # ruff:ignore[import-outside-top-level]

    def is_relevant(record: logging.LogRecord) -> bool:
        return "You are casting an input of type" not in record.getMessage()

    logger = tf.get_logger()
    logger.addFilter(is_relevant)
    try:
        yield
    finally:
        logger.removeFilter(is_relevant)


def _to_numpy(derivatives: Mapping[str, Any], /) -> dict[str, Any]:
    return {name: value.numpy() for name, value in derivatives.items()}


def _jit_compile(function: Callable, backend: EstimatorBackend) -> Callable:
    if backend in {"jax", "tensorflow", "torch"}:
        return get_jit_compile_decorator(backend, use_jit=None)(function)
    return function


@cache
def _create_chi_squared(backend: EstimatorBackend) -> Callable:
    """Create a compiled function that reduces computed values to a chi-squared value.

    The reduction is compiled separately from the intensity function: fusing them into
    one XLA computation makes an estimator call about three times slower, and a new
    closure per estimator would also recompile the whole model for every estimator. The
    intensity function is already JIT-compiled per function object when it is created.
    This holds for a CPU. On a GPU, one computation is faster, see `_create_jax_value`.
    """
    sum_function = find_function("sum", backend)

    def chi_squared(
        computed_values: Array, observed_values: Array, weights: Array
    ) -> float | FloatArray:
        chi_squared = weights * (computed_values - observed_values) ** 2
        return sum_function(chi_squared, axis=-1)

    return _jit_compile(chi_squared, backend)


@cache
def _create_unbinned_nll(backend: EstimatorBackend) -> Callable:
    """Create a compiled function that reduces intensities to a negative log-likelihood.

    Compiled separately from the intensity function for the same reasons as in
    `_create_chi_squared`.
    """
    mean_function = find_function("mean", backend)
    sum_function = find_function("sum", backend)
    log_function = find_function("log", backend)

    def unbinned_nll(
        bare_intensities: FloatArray,
        phsp_intensities: FloatArray,
        phsp_weights: Array | None,
        phsp_volume: float,
    ) -> float | FloatArray:
        if phsp_weights is not None:
            phsp_intensities = phsp_weights * phsp_intensities
        normalization_integral = phsp_volume * mean_function(phsp_intensities, axis=-1)
        log_normalization = bare_intensities.shape[-1] * log_function(
            normalization_integral
        )
        return log_normalization - sum_function(log_function(bare_intensities), axis=-1)

    return _jit_compile(unbinned_nll, backend)


def _convert_arrays_to_backend(
    data: DataSample, /, backend: EstimatorBackend
) -> DataSample:
    """Move data arrays to the device once.

    JIT-compiled estimator calls then do not pay a host-to-device transfer on every
    evaluation.
    """
    if backend in {"jax", "tensorflow"}:
        asarray = find_function("asarray", backend)
        return {key: asarray(array) for key, array in data.items()}
    if backend == "torch":
        copy_array = find_function("array", backend)
        return {key: copy_array(array) for key, array in data.items()}
    return data


def _select_arguments(function: Callable, data: DataSample) -> DataSample:
    """Drop the columns that the function does not use, if its arguments are known."""
    argument_order = getattr(function, "argument_order", None)
    if argument_order is None:
        return data
    return {key: array for key, array in data.items() if key in argument_order}


def _create_jax_value(
    create_core: Callable[[EstimatorBackend], Callable],
    function: ParametrizedFunction[DataSample, FloatArray],
    backend: EstimatorBackend,
    *data_args: DataSample | Array | float | None,
    static_args: tuple[Hashable, ...] = (),
) -> Callable[[Mapping[str, ParameterType]], FloatArray | None]:
    """Create a function that computes an estimator in one call to a GPU.

    The function returns `None` if :func:`_can_pack_parameters` is false for the given
    parameter values, or if this estimator has to be computed in separate steps. That is
    the case on a CPU, see `_create_chi_squared`, and for functions that are not
    JIT-compiled, because these may contain code that JAX cannot trace.
    """
    is_compiled = isinstance(function, ParametrizedBackendFunction) and hasattr(
        function.function, "lower"
    )
    if (
        not is_compiled
        or not _uses_accelerator(backend)
        or not _has_double_precision(data_args)
    ):
        return lambda _: None
    import jax  # ruff:ignore[import-outside-top-level]

    def compile_value() -> Callable:
        objective = _create_objective(create_core, function, backend)
        first_static = 3 + len(data_args)
        static_argnums = range(first_static, first_static + len(static_args))
        return jax.jit(
            _create_packed_objective(objective), static_argnums=(1, *static_argnums)
        )

    compiled_value = _get_or_compile(
        function, key=(create_core, "value"), compile_function=compile_value
    )

    def compute_value(parameters: Mapping[str, ParameterType]) -> FloatArray | None:
        if not _can_pack_parameters(parameters):
            return None
        return compiled_value(
            *_pack_parameters(parameters, function.parameters), *data_args, *static_args
        )

    return compute_value


def _uses_accelerator(backend: EstimatorBackend) -> bool:
    if backend != "jax":
        return False
    initialize("jax")
    import jax  # ruff:ignore[import-outside-top-level]

    return jax.default_backend() != "cpu"


def _has_double_precision(
    data_args: Iterable[DataSample | Array | float | None],
) -> bool:
    """Check that an array of parameter values does not change the precision.

    JAX computes with the precision of the data if a parameter is a Python number, but
    with double precision if it is an element of an array.

    >>> _has_double_precision([{"x": np.ones(3), "n": np.arange(3)}, None, 1.0])
    True
    >>> _has_double_precision([{"x": np.ones(3), "y": np.ones(3, dtype="float32")}])
    False
    """
    arrays: list[Any] = []
    for arg in data_args:
        arrays.extend(arg.values() if isinstance(arg, dict) else [arg])
    dtypes = {str(array.dtype) for array in arrays if hasattr(array, "dtype")}
    return not any(
        dtype.startswith(("float", "bfloat", "complex"))
        and dtype not in {"float64", "complex128"}
        for dtype in dtypes
    )


def _can_pack_parameters(
    parameters: Mapping[str, ParameterType],
) -> TypeGuard[Mapping[str, ParameterValue]]:
    """Check that all parameters are single numbers, and not arrays or JAX tracers.

    >>> _can_pack_parameters({"a": 1.0, "b": 2j})
    True
    >>> _can_pack_parameters({"a": 1.0, "b": np.array([1.0, 2.0])})
    False
    """
    return all(isinstance(value, (float, complex)) for value in parameters.values())


def _to_coordinates(
    parameters: Mapping[str, ParameterValue],
) -> tuple[FloatArray, tuple[tuple[str, bool], ...]]:
    """Put the real and imaginary parts of all parameters in one array.

    >>> coordinates, is_complex = _to_coordinates({"a": 1.0, "b": 2 + 3j})
    >>> coordinates.tolist(), is_complex
    ([1.0, 2.0, 3.0], (('a', False), ('b', True)))
    >>> _from_coordinates(coordinates.tolist(), is_complex)
    {'a': 1.0, 'b': (2+3j)}
    """
    coordinates: list[float] = []
    for value in parameters.values():
        if np.iscomplexobj(value):  # cspell:ignore iscomplexobj
            coordinates += [value.real, value.imag]
        else:
            coordinates.append(value.real)
    is_complex = tuple((k, np.iscomplexobj(v)) for k, v in parameters.items())
    return np.array(coordinates, dtype=float), is_complex


def _from_coordinates(
    coordinates: Iterable[Any], is_complex: tuple[tuple[str, bool], ...]
) -> dict[str, Any]:
    values = iter(coordinates)
    return {
        name: next(values) + 1j * next(values) if complex_ else next(values)
        for name, complex_ in is_complex
    }


def _pack_parameters(
    parameters: Mapping[str, ParameterValue],
    default_parameters: Mapping[str, ParameterValue],
) -> tuple[tuple[FloatArray, FloatArray], tuple, dict[str, ParameterValue]]:
    """Create the parameter arguments for `_create_packed_objective`.

    On a GPU, this saves a transfer for each parameter. Default values are packed as
    well, but separately, because an estimator is not differentiated with respect to
    them. Other types than `float` and `complex`, such as integer powers, keep their
    type.
    """
    defaults = {k: v for k, v in default_parameters.items() if k not in parameters}
    packed_defaults = {
        k: v for k, v in defaults.items() if isinstance(v, (float, complex))
    }
    other_defaults = {k: v for k, v in defaults.items() if k not in packed_defaults}
    coordinates, is_complex = _to_coordinates(parameters)
    default_coordinates, is_complex_default = _to_coordinates(packed_defaults)
    return (
        (coordinates, default_coordinates),
        (is_complex, is_complex_default),
        other_defaults,
    )


def _create_packed_objective(
    objective: Callable[..., float], /
) -> Callable[..., float]:
    """Express an objective in the arrays from `_pack_parameters`."""

    def packed_objective(
        coordinates: tuple[Array, Array],
        is_complex: tuple[tuple[tuple[str, bool], ...], tuple[tuple[str, bool], ...]],
        other_defaults: Mapping[str, ParameterValue],
        *args: Any,
    ) -> float:
        parameters, defaults = map(_from_coordinates, coordinates, is_complex)
        return objective(parameters, {**other_defaults, **defaults}, *args)

    return packed_objective


def _create_gradient(
    create_core: Callable[[EstimatorBackend], Callable],
    function: ParametrizedFunction[DataSample, FloatArray],
    backend: EstimatorBackend,
    chunk_size: int | None = None,
) -> Callable[..., dict[str, ParameterValue]]:
    """Create a JIT-compiled gradient of an estimator core, w.r.t. its parameters."""
    if chunk_size is not None and chunk_size < 1:
        msg = f"Gradient chunk size has to be at least 1, got {chunk_size}"
        raise ValueError(msg)
    if backend not in {"jax", "tensorflow", "torch"}:

        def raise_gradient_not_implemented(
            parameters: Mapping[str, ParameterValue],
            *data_args: DataSample | Array | float | None,
        ) -> dict[str, ParameterValue]:
            msg = f"Gradient not implemented for back-end {backend}."
            raise NotImplementedError(msg)

        return raise_gradient_not_implemented

    compiled_gradient = _get_or_compile(
        function,
        key=(create_core, "gradient", chunk_size),
        compile_function=lambda: _compile_gradient(
            create_core, function, backend, chunk_size
        ),
    )

    compute_packed_gradient = _create_packed_gradient(create_core, function, chunk_size)
    uses_accelerator = _uses_accelerator(backend)

    def gradient(
        parameters: Mapping[str, ParameterValue],
        *data_args: DataSample | Array | float | None,
    ) -> dict[str, ParameterValue]:
        _validate_scalar_parameters(parameters)
        if (
            uses_accelerator
            and _can_pack_parameters(parameters)
            and _has_double_precision(data_args)
        ):
            return compute_packed_gradient(parameters, *data_args)
        gradient = compiled_gradient(parameters, function.parameters, *data_args)
        if backend == "tensorflow":
            return _to_numpy(gradient)
        if backend == "torch":
            return gradient
        return _conjugate_complex_gradient(gradient)

    return gradient


def _compile_gradient(
    create_core: Callable[[EstimatorBackend], Callable],
    function: Callable[..., Array],
    backend: EstimatorBackend,
    chunk_size: int | None,
) -> Callable:
    if backend == "jax":
        return _compile_jax_gradient(create_core, function, chunk_size)
    objective = _create_objective(create_core, function, backend)
    if backend == "torch":
        return _torch.differentiate(objective)
    return _jit_compile(_differentiate_tensorflow(objective), backend)


def _compile_jax_gradient(
    create_core: Callable[[EstimatorBackend], Callable],
    function: Callable[..., Array],
    chunk_size: int | None,
) -> Callable:
    initialize("jax")
    import jax  # ruff:ignore[import-outside-top-level]

    if chunk_size is None and jax.default_backend() == "cpu":
        chunk_size = _GRADIENT_CHUNK_SIZE
    if chunk_size is not None:
        function = _chunk_backward_pass(function, chunk_size)
    return jax.jit(jax.grad(_create_objective(create_core, function, backend="jax")))


def _create_packed_gradient(
    create_core: Callable[[EstimatorBackend], Callable],
    function: ParametrizedFunction[DataSample, FloatArray],
    chunk_size: int | None,
) -> Callable[..., dict[str, ParameterValue]]:
    """Create a JAX gradient that takes and returns all values in a single array."""

    def gradient(
        parameters: Mapping[str, ParameterValue],
        *data_args: DataSample | Array | float | None,
    ) -> dict[str, ParameterValue]:
        compiled_gradient = _get_or_compile(
            function,
            key=(create_core, "packed gradient", chunk_size),
            compile_function=lambda: _compile_packed_gradient(
                create_core, function, chunk_size
            ),
        )
        packed_parameters = _pack_parameters(parameters, function.parameters)
        _, (is_complex, _), _ = packed_parameters
        derivatives = compiled_gradient(*packed_parameters, *data_args)
        return _from_coordinates(np.asarray(derivatives), is_complex)

    return gradient


def _compile_packed_gradient(
    create_core: Callable[[EstimatorBackend], Callable],
    function: Callable[..., Array],
    chunk_size: int | None,
) -> Callable:
    """Compile a gradient with respect to the first array from `_pack_parameters`."""
    import jax  # ruff:ignore[import-outside-top-level]

    if chunk_size is not None:
        function = _chunk_backward_pass(function, chunk_size)
    objective = _create_objective(create_core, function, backend="jax")
    packed_objective = _create_packed_objective(objective)

    def gradient(coordinates: tuple[Array, Array], *args: Any) -> Array:
        parameters, defaults = coordinates
        return jax.grad(lambda x: packed_objective((x, defaults), *args))(parameters)

    return jax.jit(gradient, static_argnums=1)


def _chunk_backward_pass(
    function: Callable[..., Array], chunk_size: int
) -> Callable[..., Array]:
    """Limit the number of events for which a backward pass stores intermediate results.

    The backward pass of a large sample otherwise needs a block of memory that grows
    with the number of events. On a CPU, it is faster to process the events in chunks
    and to recompute the forward pass for each chunk, because the intermediate results
    then remain in the cache and the memory can be reused. The function has to compute
    each event independently of the other events.
    """
    import jax  # ruff:ignore[import-outside-top-level]

    separated = _separate_backward_pass(function)

    @jax.custom_vjp
    def chunked(data: DataSample, parameters: Mapping[str, ParameterValue]) -> Array:
        return function(data, parameters)

    def forward(
        data: DataSample, parameters: Mapping[str, ParameterValue]
    ) -> tuple[Array, tuple]:
        return function(data, parameters), (data, parameters)

    def backward(residuals: tuple, cotangent: Array) -> tuple[None, dict]:
        data, parameters = residuals
        n_events = get_number_of_events(data)
        if cotangent.shape != (n_events,):
            _, pull_back = jax.vjp(lambda p: separated(data, p), parameters)
            return None, *pull_back(cotangent)
        n_chunks = -(-n_events // chunk_size)
        size = -(-n_events // n_chunks)
        # cspell:ignore issubdtype
        differentiable = {
            name: value
            for name, value in parameters.items()
            if jax.numpy.issubdtype(value.dtype, jax.numpy.inexact)
        }

        def add_chunk(gradient: dict, start: Any) -> tuple[dict, None]:
            # The last chunk is shifted back to give all chunks the same size
            shifted_start = jax.numpy.minimum(start, n_events - size)

            def select(array: Any) -> Any:
                return jax.lax.dynamic_slice_in_dim(array, shifted_start, size)

            chunk = {k: select(v) if np.ndim(v) else v for k, v in data.items()}
            is_new = jax.numpy.arange(size) >= start - shifted_start
            _, pull_back = jax.vjp(
                lambda p: separated(chunk, {**parameters, **p}), differentiable
            )
            (contribution,) = pull_back(select(cotangent) * is_new)
            return jax.tree.map(jax.numpy.add, gradient, contribution), None

        gradient, _ = jax.lax.scan(
            add_chunk,
            init=jax.tree.map(jax.numpy.zeros_like, differentiable),
            xs=size * jax.numpy.arange(n_chunks),
        )
        return None, {**dict.fromkeys(parameters), **gradient}

    chunked.defvjp(forward, backward)

    def select_method(
        data: DataSample, parameters: Mapping[str, ParameterValue]
    ) -> Array:
        column_sizes = {len(array) for array in data.values() if np.ndim(array)}
        if len(column_sizes) == 1 and max(column_sizes) > chunk_size:
            return chunked(data, parameters)
        return separated(data, parameters)

    return select_method


def _separate_backward_pass(function: Callable[..., Array], /) -> Callable[..., Array]:
    """Prevent XLA from fusing the forward and backward pass of a function.

    When XLA fuses the two passes of a large amplitude model, it recomputes intermediate
    results of the forward pass in many places of the backward pass. The barrier makes
    it compute them once, which is faster on a CPU. On a GPU, it is faster to recompute
    them than to store them. The returned function can only be differentiated with
    respect to the parameters, and the first derivative has to be taken in reverse mode.
    That gradient can be differentiated in forward mode, for instance for a Hessian.
    """
    import jax  # ruff:ignore[import-outside-top-level]

    @jax.custom_vjp
    def separated(data: DataSample, parameters: Mapping[str, ParameterValue]) -> Array:
        return function(data, parameters)

    def forward(
        data: DataSample, parameters: Mapping[str, ParameterValue]
    ) -> tuple[Array, Callable]:
        return jax.lax.optimization_barrier(
            jax.vjp(lambda p: function(data, p), parameters)
        )

    def backward(pull_back: Callable, cotangent: Array) -> tuple[None, dict]:
        return None, *pull_back(cotangent)

    separated.defvjp(forward, backward)  # cspell:ignore defvjp
    return separated


def _create_hessian(
    create_core: Callable[[EstimatorBackend], Callable],
    /,
    function: ParametrizedFunction[DataSample, FloatArray],
    backend: EstimatorBackend,
    chunk_size: int | None = None,
) -> Callable[..., FloatArray]:
    """Create a JIT-compiled Hessian of an estimator core, see `.Estimator.hessian`."""
    if chunk_size is not None and chunk_size < 1:
        msg = f"Hessian chunk size has to be at least 1, got {chunk_size}"
        raise ValueError(msg)
    if backend not in {"jax", "torch"}:

        def raise_hessian_not_implemented(
            parameters: Mapping[str, ParameterValue],
            *data_args: DataSample | Array | float | None,
        ) -> FloatArray:
            msg = f"Hessian not implemented for back-end {backend}."
            raise NotImplementedError(msg)

        return raise_hessian_not_implemented

    def compile_hessian() -> Callable:
        if backend == "torch":
            objective = _create_objective(create_core, function, backend)
            return _torch.create_hessian(_create_real_objective(objective), chunk_size)
        return _compile_jax_hessian(create_core, function, chunk_size)

    compiled_hessian = _get_or_compile(
        function,
        key=(create_core, "hessian", chunk_size),
        compile_function=compile_hessian,
    )

    def hessian(
        parameters: Mapping[str, ParameterValue],
        *data_args: DataSample | Array | float | None,
    ) -> FloatArray:
        _validate_scalar_parameters(parameters)
        coordinates, is_complex = _to_coordinates(parameters)
        return compiled_hessian(
            coordinates, is_complex, function.parameters, *data_args
        )

    return hessian


def _compile_jax_hessian(
    create_core: Callable[[EstimatorBackend], Callable],
    function: Callable[..., Array],
    chunk_size: int | None,
) -> Callable:
    initialize("jax")
    import jax  # ruff:ignore[import-outside-top-level]

    if jax.default_backend() == "cpu":
        function = _separate_backward_pass(function)
    objective = _create_objective(create_core, function, backend="jax")
    real_objective = _create_real_objective(objective)
    # cspell:ignore argnums
    return jax.jit(_differentiate_twice(real_objective, chunk_size), static_argnums=1)


def _create_real_objective(objective: Callable[..., float], /) -> Callable[..., float]:
    """Express an objective in an array of real and imaginary parts of its parameters."""

    def real_objective(
        coordinates: Array,
        is_complex: tuple[tuple[str, bool], ...],
        default_parameters: Mapping[str, ParameterValue],
        *data_args: DataSample | Array | float | None,
    ) -> float:
        parameters = _from_coordinates(coordinates, is_complex)
        return objective(parameters, default_parameters, *data_args)

    return real_objective


def _differentiate_twice(
    objective: Callable[..., float], chunk_size: int | None
) -> Callable:
    """Create a Hessian with a default chunk size that suits the device.

    On a CPU, one column at a time is faster than all columns at once for all but small
    data samples, and needs much less memory. On a GPU, all columns at once are usually
    as fast or faster.
    """
    import jax  # ruff:ignore[import-outside-top-level]

    if chunk_size is None and jax.default_backend() == "cpu":
        chunk_size = 1
    if chunk_size is None:
        return jax.hessian(objective)
    return _chunk_hessian(objective, chunk_size)


def _chunk_hessian(objective: Callable[..., float], chunk_size: int) -> Callable:
    """Create a Hessian that is computed for a limited number of columns at a time.

    `jax.hessian` pushes all unit vectors through the gradient at once, so that its
    memory grows with the number of parameters. Here, each column is a forward
    derivative of the gradient along one unit vector and the columns are computed in
    batches of ``chunk_size``.
    """
    import jax  # ruff:ignore[import-outside-top-level]

    def hessian(coordinates: Array, *args: Any) -> Array:
        gradient = jax.grad(lambda x: objective(x, *args))
        return jax.lax.map(
            lambda tangent: jax.jvp(gradient, (coordinates,), (tangent,))[1],
            jax.numpy.eye(coordinates.shape[0], dtype=coordinates.dtype),
            batch_size=chunk_size,
        )

    return hessian


def _create_objective(
    create_core: Callable[[EstimatorBackend], Callable],
    function: Callable[..., Array],
    backend: EstimatorBackend,
) -> Callable[..., float]:
    core = create_core(backend)

    def objective(
        parameters: Mapping[str, ParameterValue],
        default_parameters: Mapping[str, ParameterValue],
        *data_args: DataSample | Array | float | None,
    ) -> float:
        all_parameters = {**default_parameters, **parameters}
        return core(lambda data: function(data, all_parameters), *data_args)

    return objective


def _get_or_compile(
    function: ParametrizedFunction, key: Hashable, compile_function: Callable
) -> Callable:
    """Get a compiled derivative from the function object or store it there.

    Derivatives are reused by every estimator for that function and for functions
    derived from it through `~.ParametrizedFunction.with_parameters`. They refer back to
    the function, so that both are released by the garbage collector once these
    functions are no longer in use. The default parameter values are runtime arguments,
    because derived functions differ in them.
    """
    compilation_cache = getattr(function, "_compilation_cache", None)
    if compilation_cache is None:
        return compile_function()
    if key not in compilation_cache:
        compilation_cache[key] = compile_function()
    return compilation_cache[key]


def _validate_scalar_parameters(parameters: Mapping[str, ParameterType], /) -> None:
    """Check that derivatives are requested for a single parameter point.

    >>> _validate_scalar_parameters({"a": 1.0, "b": np.array(2.0)})
    >>> _validate_scalar_parameters({"a": 1.0, "b": np.array([2.0, 3.0])})
    Traceback (most recent call last):
        ...
    ValueError: Derivatives can only be computed for scalar parameter values, but got arrays for b
    """
    array_names = [name for name, value in parameters.items() if np.ndim(value) > 0]
    if array_names:
        msg = (
            "Derivatives can only be computed for scalar parameter values, but got"
            f" arrays for {', '.join(array_names)}"
        )
        raise ValueError(msg)


def _create_chi_squared_core(backend: EstimatorBackend) -> Callable:
    chi_squared = _create_chi_squared(backend)

    def core(
        evaluate: Callable[[DataSample], FloatArray],
        domain: DataSample,
        observed_values: Array,
        weights: Array,
    ) -> float:
        return chi_squared(evaluate(domain), observed_values, weights)

    return core


def _create_unbinned_nll_core(backend: EstimatorBackend) -> Callable:
    unbinned_nll = _create_unbinned_nll(backend)

    def core(
        evaluate: Callable[[DataSample], FloatArray],
        data: DataSample,
        phsp: DataSample,
        phsp_weights: Array | None,
        phsp_volume: float,
    ) -> float:
        return unbinned_nll(evaluate(data), evaluate(phsp), phsp_weights, phsp_volume)

    return core


def _create_validated_unbinned_nll_core(backend: EstimatorBackend) -> Callable:
    unbinned_nll = _create_unbinned_nll(backend)

    def core(  # ruff:ignore[too-many-parameters, too-many-positional-parameters]
        evaluate: Callable[[DataSample], FloatArray],
        data: DataSample,
        phsp: DataSample,
        phsp_weights: Array | None,
        phsp_volume: float,
        n_events: int,
    ) -> float:
        intensities = evaluate(data)
        _validate_event_axis(intensities, n_events)
        return unbinned_nll(intensities, evaluate(phsp), phsp_weights, phsp_volume)

    return core


class ChiSquared(Estimator):
    r"""Chi-squared test estimator.

    .. math::

        \chi^2 = \sum_{i=1}^n w_i\left(y_i - f_\mathbf{p}(x_i)\right)^2

    :param function: A `.ParametrizedFunction` :math:`f_\mathbf{p}` with a set of free
        `~.ParametrizedFunction.parameters` :math:`\mathbf{p}`.
    :param domain: Input data-set :math:`\mathbf{x}` of :math:`n` events :math:`x_i`
        over which to compute ``function`` :math:`f_\mathbf{p}`.
    :param observed_values: Observed values :math:`y_i`.
    :param weights: Optional weights :math:`w_i`. Default: :math:`w_i=1` (unweighted). A
        common choice is :math:`w_i = 1/\sigma_i^2`, with :math:`\sigma_i` the
        uncertainty in each measured value of :math:`y_i`.
    :param backend: Computational backend with which to compute the sum
        :math:`\sum_{i=1}^n`. By default, this is the backend of the ``function``, if it
        has a ``backend`` attribute, or NumPy otherwise.
    :param gradient_chunk_size: Maximum number of events over which the JAX backend
        computes the :meth:`gradient` at once. By default, this is 25 000 events on a
        CPU, while other devices, such as a GPU, process all events at once. Smaller
        chunks take less memory and can be faster for models with many parameters.
        Chunks require that the ``function`` computes the value for each event
        independently of the other events. If it does not, for instance because it
        divides by the mean over the sample, set a chunk size that is at least the size
        of the largest data sample. Otherwise, the gradient is wrong. Other backends
        ignore this argument.
    :param hessian_chunk_size: Number of columns of the :meth:`hessian` to compute at a
        time. By default, this is one column on a CPU, which is fastest for all but
        small data samples and limits the memory to a few times that of the
        :meth:`gradient`. On other devices, such as a GPU, all columns are computed at
        once by default, which takes an amount of memory that grows with the number of
        parameters. Set a small chunk size if that does not fit.

    See :mod:`tensorwaves.estimator` for how each backend handles data and derivatives.

    .. seealso::

        :doc:`/usage/chi-squared`
    """

    def __init__(  # ruff:ignore[too-many-parameters]
        self,
        function: ParametrizedFunction[DataSample, FloatArray],
        domain: DataSample,
        observed_values: Array,
        weights: Array | None = None,
        backend: EstimatorBackend | None = None,
        *,
        gradient_chunk_size: int | None = None,
        hessian_chunk_size: int | None = None,
    ) -> None:
        backend = _determine_backend(function, backend)
        self.__domain = _convert_arrays_to_backend(
            _select_arguments(function, domain), backend
        )
        if weights is None:
            ones = find_function("ones", backend)
            weights = ones(len(observed_values))
        converted = _convert_arrays_to_backend(
            {"observed_values": observed_values, "weights": weights}, backend
        )
        self.__observed_values = converted["observed_values"]
        self.__weights = converted["weights"]
        self.__function = function
        self.__chi_squared = _create_chi_squared(backend)
        self.__compute_in_one_call = _create_jax_value(
            _create_chi_squared_core,
            function,
            backend,
            self.__domain,
            self.__observed_values,
            self.__weights,
        )
        self.__gradient = _create_gradient(
            _create_chi_squared_core, function, backend, chunk_size=gradient_chunk_size
        )
        self.__hessian = _create_hessian(
            _create_chi_squared_core, function, backend, chunk_size=hessian_chunk_size
        )

    @overload
    def __call__(self, parameters: Mapping[str, ParameterValue], /) -> float: ...
    @overload
    def __call__(self, parameters: Mapping[str, Array], /) -> FloatArray: ...
    @overload
    def __call__(
        self, parameters: Mapping[str, ParameterType], /
    ) -> float | FloatArray: ...
    def __call__(
        self, parameters: Mapping[str, ParameterType], /
    ) -> float | FloatArray:
        parameters = _coerce_parameter_types(parameters)
        value = self.__compute_in_one_call(parameters)
        if value is not None:
            return value
        computed_values = self.__function(self.__domain, parameters)
        return self.__chi_squared(
            computed_values, self.__observed_values, self.__weights
        )

    def gradient(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> dict[str, ParameterValue]:
        return self.__gradient(
            _coerce_parameter_types(parameters),
            self.__domain,
            self.__observed_values,
            self.__weights,
        )

    def hessian(self, parameters: Mapping[str, ParameterValue], /) -> FloatArray:
        return self.__hessian(
            _coerce_parameter_types(parameters),
            self.__domain,
            self.__observed_values,
            self.__weights,
        )


class UnbinnedNLL(Estimator):
    r"""Unbinned negative log likelihood estimator.

    The **log likelihood** :math:`\log\mathcal{L}` for a given function
    :math:`f_\mathbf{p}: X^m \rightarrow \mathbb{R}` over :math:`N` data points
    :math:`\mathbf{x}` and over a (phase space) domain of :math:`n_\mathrm{phsp}` points
    :math:`\mathbf{x}_\mathrm{phsp}`, is given by:

    .. math::

        -\log\mathcal{L} = N\log\lambda -\sum_{i=1}^N \log\left(f_\mathbf{p}(x_i)\right)

    with :math:`\lambda` the normalization integral over :math:`f_\mathbf{p}`. The
    integral is computed numerically by averaging over a significantly large (phase
    space) domain sample :math:`\mathbf{x}_\mathrm{phsp}` of size :math:`n`:

    .. math::

        \lambda = \frac{\sum_{j=1}^n V f_\mathbf{p}(x_{\mathrm{phsp},j})}{n}.

    :param function: A `.ParametrizedFunction` :math:`f_\mathbf{p}` that describes a
        distribution over a certain domain.
    :param data: The `.DataSample` :math:`\mathbf{x}` over which to compute
        :math:`f_\mathbf{p}`.
    :param phsp: The domain (phase space) with which the likelihood is normalized. When
        correcting for the detector efficiency, use a phase space sample that passed the
        detector reconstruction.
    :param phsp_volume: Optional phase space volume :math:`V`, used in the normalization
        factor. Default: :math:`V=1`.
    :param backend: The computational back-end with which the sums and averages should
        be computed. By default, this is the backend of the ``function``, if it has a
        ``backend`` attribute, or NumPy otherwise.
    :param gradient_chunk_size: Maximum number of events over which the JAX backend
        computes the :meth:`gradient` at once. By default, this is 25 000 events on a
        CPU, while other devices, such as a GPU, process all events at once. Smaller
        chunks take less memory and can be faster for models with many parameters.
        Chunks require that the ``function`` computes the value for each event
        independently of the other events. If it does not, for instance because it
        divides by the mean over the sample, set a chunk size that is at least the size
        of the largest data sample. Otherwise, the gradient is wrong. Other backends
        ignore this argument.
    :param hessian_chunk_size: Number of columns of the :meth:`hessian` to compute at a
        time. By default, this is one column on a CPU, which is fastest for all but
        small data samples and limits the memory to a few times that of the
        :meth:`gradient`. On other devices, such as a GPU, all columns are computed at
        once by default, which takes an amount of memory that grows with the number of
        parameters. Set a small chunk size if that does not fit.

    See :mod:`tensorwaves.estimator` for how each backend handles data and derivatives.

    Arrays of parameter values are evaluated in a single call, for instance to propagate
    uncertainties over bootstrapped parameter values. Each array has the shape ``(p,)``
    and the result contains one estimator value per parameter point:

    >>> import numpy as np
    >>> import sympy as sp
    >>> x, a = sp.symbols("x a")
    >>> function = create_parametrized_function(1 + a * x, {a: 1.0}, backend="numpy")
    >>> data = {"x": np.array([0.2, 0.5, 0.9])}
    >>> phsp = {"x": np.linspace(0, 1, num=11)}
    >>> estimator = UnbinnedNLL(function, data, phsp)
    >>> bootstrapped_values = np.random.default_rng(seed=0).normal(1.0, 0.1, size=100)
    >>> estimator({"a": bootstrapped_values}).shape
    (100,)

    Parameter arrays of other shapes are broadcast against each other and the result has
    their broadcast shape. This can be used to scan the likelihood over a grid:

    >>> b = sp.Symbol("b")
    >>> function = create_parametrized_function(
    ...     1 + a * x + b * x**2,
    ...     parameters={a: 1.0, b: 0.5},
    ...     backend="numpy",
    ... )
    >>> estimator = UnbinnedNLL(function, data, phsp)
    >>> a_values = np.linspace(0.5, 1.5, num=4)
    >>> b_values = np.linspace(0.0, 1.0, num=3)
    >>> estimator({"a": a_values[:, None], "b": b_values[None, :]}).shape
    (4, 3)

    .. seealso::

        :doc:`/usage/unbinned-fit`
    """

    def __init__(  # ruff:ignore[too-many-parameters]
        self,
        function: ParametrizedFunction[DataSample, FloatArray],
        data: DataSample,
        phsp: DataSample,
        phsp_volume: float = 1.0,
        backend: EstimatorBackend | None = None,
        *,
        gradient_chunk_size: int | None = None,
        hessian_chunk_size: int | None = None,
    ) -> None:
        backend = _determine_backend(function, backend)
        self.__n_events = get_number_of_events(data)
        self.__data = _convert_arrays_to_backend(
            _select_arguments(function, dict(data)), backend
        )
        phsp_without_weights = {k: v for k, v in phsp.items() if k != "weights"}
        self.__phsp = _convert_arrays_to_backend(
            _select_arguments(function, phsp_without_weights), backend
        )
        phsp_weights = {k: v for k, v in phsp.items() if k == "weights"}
        self.__phsp_weights = _convert_arrays_to_backend(phsp_weights, backend).get(
            "weights"
        )
        self.__phsp_volume = phsp_volume
        self.__function = function
        self.__unbinned_nll = _create_unbinned_nll(backend)
        self.__compute_in_one_call = _create_jax_value(
            _create_validated_unbinned_nll_core,
            function,
            backend,
            self.__data,
            self.__phsp,
            self.__phsp_weights,
            self.__phsp_volume,
            static_args=(self.__n_events,),
        )
        self.__gradient = _create_gradient(
            _create_unbinned_nll_core, function, backend, chunk_size=gradient_chunk_size
        )
        self.__hessian = _create_hessian(
            _create_unbinned_nll_core, function, backend, chunk_size=hessian_chunk_size
        )

    @overload
    def __call__(self, parameters: Mapping[str, ParameterValue], /) -> float: ...
    @overload
    def __call__(self, parameters: Mapping[str, Array], /) -> FloatArray: ...
    @overload
    def __call__(
        self, parameters: Mapping[str, ParameterType], /
    ) -> float | FloatArray: ...
    def __call__(
        self, parameters: Mapping[str, ParameterType], /
    ) -> float | FloatArray:
        parameters = _coerce_parameter_types(parameters)
        value = self.__compute_in_one_call(parameters)
        if value is not None:
            return value
        intensities = self.__function(self.__data, parameters)
        _validate_event_axis(intensities, self.__n_events)
        return self.__unbinned_nll(
            intensities,
            self.__function(self.__phsp, parameters),
            self.__phsp_weights,
            self.__phsp_volume,
        )

    def gradient(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> dict[str, ParameterValue]:
        return self.__gradient(
            _coerce_parameter_types(parameters),
            self.__data,
            self.__phsp,
            self.__phsp_weights,
            self.__phsp_volume,
        )

    def hessian(self, parameters: Mapping[str, ParameterValue], /) -> FloatArray:
        return self.__hessian(
            _coerce_parameter_types(parameters),
            self.__data,
            self.__phsp,
            self.__phsp_weights,
            self.__phsp_volume,
        )


def _validate_event_axis(intensities: Array, n_events: int) -> None:
    """Check that there is one intensity per event along the last axis.

    A function that does not depend on the data returns fewer values, so that a
    reduction over the last axis would count the wrong number of events.

    >>> _validate_event_axis(np.ones((2, 5)), n_events=5)
    >>> _validate_event_axis(np.ones((2, 1)), n_events=5)
    Traceback (most recent call last):
        ...
    ValueError: Expected 5 intensities along the last axis, but got shape (2, 1). Does the function depend on the data?
    """
    shape = tuple(np.shape(intensities))
    if shape[-1:] != (n_events,):
        msg = (
            f"Expected {n_events} intensities along the last axis, but got shape"
            f" {shape}. Does the function depend on the data?"
        )
        raise ValueError(msg)
