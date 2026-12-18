"""Defines estimators which estimate a model's ability to represent the data.

All estimators have to implement the `.Estimator` interface.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from tensorwaves.config import _initialize_jax
from tensorwaves.data.transform import SympyDataTransformer
from tensorwaves.function._backend import find_function, raise_missing_module_error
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
    from collections.abc import Callable, Hashable, Iterable, Mapping

    import sympy as sp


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


def _determine_backend(function: Callable, backend: str | None) -> str:
    if backend is not None:
        return backend
    function_backend = getattr(function, "backend", None)
    if function_backend is None:
        return "numpy"
    return function_backend


def _coerce_parameter_types(
    parameters: Mapping[str, ParameterType],
) -> dict[str, ParameterType]:
    return {name: _coerce_parameter_value(value) for name, value in parameters.items()}


def _coerce_parameter_value(value: ParameterType) -> ParameterType:
    """Normalize values for stable JIT inputs and event-axis broadcasting.

    Scalars are converted to ``float`` or ``complex`` so that a change from an integer
    value does not trigger retracing. Parameter arrays receive a new trailing axis so
    that they broadcast against the data samples' event axis.
    """
    if isinstance(value, complex):
        return complex(value)
    if isinstance(value, (int, float)):
        return float(value)
    if getattr(value, "ndim", 0) >= 1:
        return value[..., None]
    return value


def _import_jax():  # ruff: ignore[missing-return-annotation-for-private-function]
    try:
        return _initialize_jax()
    except ImportError:  # pragma: no cover
        raise_missing_module_error("jax", extras_require="jax")


def _conjugate_complex_gradient(
    gradient: Mapping[str, ParameterValue],
) -> dict[str, ParameterValue]:
    # jax.grad() returns the conjugated Wirtinger derivative ∂f/∂x - i∂f/∂y
    # for complex-valued parameters, so conjugate to get a complex number
    # whose real and imaginary parts are (∂f/∂x, ∂f/∂y)
    return {name: value.conjugate() for name, value in gradient.items()}


def gradient_creator(
    function: Callable[[Mapping[str, ParameterValue]], ParameterValue],
    backend: str | None = None,
) -> Callable[[Mapping[str, ParameterValue]], dict[str, ParameterValue]]:
    """Create a function that computes the gradient with respect to the parameters.

    If no ``backend`` is given, it is the backend that the ``function`` exposes through
    a ``backend`` attribute (see `.BackendFunction`), or NumPy if there is none.
    """
    backend = _determine_backend(function, backend)
    if backend == "jax":
        jax = _import_jax()
        gradient = jax.grad(function)

        def conjugated_gradient(
            parameters: Mapping[str, ParameterValue],
        ) -> dict[str, ParameterValue]:
            return _conjugate_complex_gradient(gradient(parameters))

        return conjugated_gradient

    def raise_gradient_not_implemented(
        parameters: Mapping[str, ParameterValue],
    ) -> dict[str, ParameterValue]:
        msg = f"Gradient not implemented for back-end {backend}."
        raise NotImplementedError(msg)

    return raise_gradient_not_implemented


def _jit_compile(function: Callable, backend: str) -> Callable:
    if backend == "jax":
        jax = _import_jax()
        return jax.jit(function)
    return function


# The reductions are compiled separately from the intensity function: fusing them into
# one XLA computation makes an estimator call about three times slower, and a new
# closure per estimator would also recompile the whole model for every estimator. The
# intensity function is already JIT-compiled per function object when it is created.
@cache
def _create_chi_squared(backend: str) -> Callable:
    sum_function = find_function("sum", backend)

    def chi_squared(
        computed_values: Array, observed_values: Array, weights: Array
    ) -> float | FloatArray:
        chi_squared = weights * (computed_values - observed_values) ** 2
        return sum_function(chi_squared, axis=-1)

    return _jit_compile(chi_squared, backend)


@cache
def _create_unbinned_nll(backend: str) -> Callable:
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


def _convert_arrays_to_backend(data: DataSample, backend: str) -> DataSample:
    # move data arrays to the device once, so that JIT-compiled estimator calls
    # do not pay a host-to-device transfer on every evaluation
    if backend == "jax":
        jax = _import_jax()
        return {key: jax.numpy.asarray(array) for key, array in data.items()}
    return data


def _create_gradient(
    create_core: Callable[[str], Callable],
    function: ParametrizedFunction[DataSample, FloatArray],
    backend: str,
) -> Callable[..., dict[str, ParameterValue]]:
    """Create a JIT-compiled gradient of an estimator core, w.r.t. its parameters."""
    if backend != "jax":

        def raise_gradient_not_implemented(
            parameters: Mapping[str, ParameterValue],
            *data_args: DataSample | Array | float | None,
        ) -> dict[str, ParameterValue]:
            msg = f"Gradient not implemented for back-end {backend}."
            raise NotImplementedError(msg)

        return raise_gradient_not_implemented

    def compile_gradient() -> Callable:
        jax = _import_jax()
        return jax.jit(jax.grad(_create_objective(create_core, function, backend)))

    compiled_gradient = _get_or_compile(
        function, key=(create_core, "gradient"), compile_function=compile_gradient
    )

    def gradient(
        parameters: Mapping[str, ParameterValue],
        *data_args: DataSample | Array | float | None,
    ) -> dict[str, ParameterValue]:
        return _conjugate_complex_gradient(
            compiled_gradient(parameters, function.parameters, *data_args)
        )

    return gradient


def _create_hessian(
    create_core: Callable[[str], Callable],
    function: ParametrizedFunction[DataSample, FloatArray],
    backend: str,
    chunk_size: int | None = None,
) -> Callable[..., FloatArray]:
    """Create a JIT-compiled Hessian of an estimator core, see `.Estimator.hessian`."""
    if chunk_size is not None and chunk_size < 1:
        msg = f"Hessian chunk size has to be at least 1, got {chunk_size}"
        raise ValueError(msg)
    if backend != "jax":

        def raise_hessian_not_implemented(
            parameters: Mapping[str, ParameterValue],
            *data_args: DataSample | Array | float | None,
        ) -> FloatArray:
            msg = f"Hessian not implemented for back-end {backend}."
            raise NotImplementedError(msg)

        return raise_hessian_not_implemented

    def compile_hessian() -> Callable:
        jax = _import_jax()
        objective = _create_objective(create_core, function, backend)

        def real_objective(
            coordinates: Array,
            is_complex: tuple[tuple[str, bool], ...],
            default_parameters: Mapping[str, ParameterValue],
            *data_args: DataSample | Array | float | None,
        ) -> float:
            values = iter(coordinates)
            parameters = {
                name: next(values) + 1j * next(values) if complex_ else next(values)
                for name, complex_ in is_complex
            }
            return objective(parameters, default_parameters, *data_args)

        if chunk_size is None:
            return jax.jit(jax.hessian(real_objective), static_argnums=1)
        return jax.jit(_chunk_hessian(real_objective, chunk_size), static_argnums=1)

    compiled_hessian = _get_or_compile(
        function,
        key=(create_core, "hessian", chunk_size),
        compile_function=compile_hessian,
    )

    def hessian(
        parameters: Mapping[str, ParameterValue],
        *data_args: DataSample | Array | float | None,
    ) -> FloatArray:
        coordinates: list[float] = []
        for value in parameters.values():
            if isinstance(value, complex):
                coordinates += [value.real, value.imag]
            else:
                coordinates.append(value)
        is_complex = tuple((k, isinstance(v, complex)) for k, v in parameters.items())
        return compiled_hessian(
            np.array(coordinates, dtype=float),
            is_complex,
            function.parameters,
            *data_args,
        )

    return hessian


def _chunk_hessian(objective: Callable[..., float], chunk_size: int) -> Callable:
    """Create a Hessian that is computed for a limited number of columns at a time.

    `jax.hessian` pushes all unit vectors through the gradient at once, so that its
    memory grows with the number of parameters. Here, each column is a forward
    derivative of the gradient along one unit vector and the columns are computed in
    batches of ``chunk_size``.
    """
    jax = _import_jax()

    def hessian(coordinates: Array, *args: Any) -> Array:
        gradient = jax.grad(lambda x: objective(x, *args))
        return jax.lax.map(
            lambda tangent: jax.jvp(gradient, (coordinates,), (tangent,))[1],
            jax.numpy.eye(coordinates.shape[0], dtype=coordinates.dtype),
            batch_size=chunk_size,
        )

    return hessian


def _create_objective(
    create_core: Callable[[str], Callable],
    function: ParametrizedFunction[DataSample, FloatArray],
    backend: str,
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
    derived from it through `~.ParametrizedFunction.with_parameters`, and are released
    together with them. The default parameter values are therefore runtime arguments.
    """
    compilation_cache = getattr(function, "_compilation_cache", None)
    if compilation_cache is None:
        return compile_function()
    if key not in compilation_cache:
        compilation_cache[key] = compile_function()
    return compilation_cache[key]


def _create_chi_squared_core(backend: str) -> Callable:
    chi_squared = _create_chi_squared(backend)

    def core(
        evaluate: Callable[[DataSample], FloatArray],
        domain: DataSample,
        observed_values: Array,
        weights: Array,
    ) -> float:
        return chi_squared(evaluate(domain), observed_values, weights)

    return core


def _create_unbinned_nll_core(backend: str) -> Callable:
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
        exposes one (see `.BackendFunction`).
    :param hessian_chunk_size: Number of columns of the :meth:`hessian` to compute at a
        time. By default, all columns are computed at once, which is fastest, but takes
        an amount of memory that grows with the number of parameters. A small chunk size
        limits the memory to a few times that of the :meth:`gradient`.

    On the JAX backend, the analytic :meth:`gradient` and :meth:`hessian` of the full
    estimator are JIT-compiled once and cached over all further evaluations.

    .. seealso::

        :doc:`/usage/chi-squared`
    """

    def __init__(  # ruff:ignore[too-many-parameters]
        self,
        function: ParametrizedFunction[DataSample, FloatArray],
        domain: DataSample,
        observed_values: Array,
        weights: Array | None = None,
        backend: str | None = None,
        *,
        hessian_chunk_size: int | None = None,
    ) -> None:
        backend = _determine_backend(function, backend)
        self.__domain = _convert_arrays_to_backend(domain, backend)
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
        self.__gradient = _create_gradient(_create_chi_squared_core, function, backend)
        self.__hessian = _create_hessian(
            _create_chi_squared_core, function, backend, hessian_chunk_size
        )

    @overload
    def __call__(self, parameters: Mapping[str, ParameterValue]) -> float: ...
    @overload
    def __call__(self, parameters: Mapping[str, Array]) -> FloatArray: ...
    @overload
    def __call__(
        self, parameters: Mapping[str, ParameterType]
    ) -> float | FloatArray: ...
    def __call__(self, parameters: Mapping[str, ParameterType]) -> float | FloatArray:
        parameters = _coerce_parameter_types(parameters)
        computed_values = self.__function(self.__domain, parameters)
        return self.__chi_squared(
            computed_values, self.__observed_values, self.__weights
        )

    def gradient(
        self, parameters: Mapping[str, ParameterValue]
    ) -> dict[str, ParameterValue]:
        return self.__gradient(
            _coerce_parameter_types(parameters),
            self.__domain,
            self.__observed_values,
            self.__weights,
        )

    def hessian(self, parameters: Mapping[str, ParameterValue]) -> FloatArray:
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
        be computed. By default, this is the backend of the ``function``, if it exposes
        one (see `.BackendFunction`).
    :param hessian_chunk_size: Number of columns of the :meth:`hessian` to compute at a
        time. By default, all columns are computed at once, which is fastest, but takes
        an amount of memory that grows with the number of parameters. A small chunk size
        limits the memory to a few times that of the :meth:`gradient`.

    On the JAX backend, the analytic :meth:`gradient` and :meth:`hessian` of the full
    estimator are JIT-compiled once and cached over all further evaluations.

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

    .. seealso::

        :doc:`/usage/unbinned-fit`
    """

    def __init__(  # ruff:ignore[too-many-parameters]
        self,
        function: ParametrizedFunction[DataSample, FloatArray],
        data: DataSample,
        phsp: DataSample,
        phsp_volume: float = 1.0,
        backend: str | None = None,
        *,
        hessian_chunk_size: int | None = None,
    ) -> None:
        backend = _determine_backend(function, backend)
        self.__data = _convert_arrays_to_backend(dict(data), backend)
        converted_phsp = _convert_arrays_to_backend(dict(phsp), backend)
        self.__phsp = {k: v for k, v in converted_phsp.items() if k != "weights"}
        self.__phsp_weights = converted_phsp.get("weights")
        self.__phsp_volume = phsp_volume
        self.__function = function
        self.__unbinned_nll = _create_unbinned_nll(backend)
        self.__gradient = _create_gradient(_create_unbinned_nll_core, function, backend)
        self.__hessian = _create_hessian(
            _create_unbinned_nll_core, function, backend, hessian_chunk_size
        )

    @overload
    def __call__(self, parameters: Mapping[str, ParameterValue]) -> float: ...
    @overload
    def __call__(self, parameters: Mapping[str, Array]) -> FloatArray: ...
    @overload
    def __call__(
        self, parameters: Mapping[str, ParameterType]
    ) -> float | FloatArray: ...
    def __call__(self, parameters: Mapping[str, ParameterType]) -> float | FloatArray:
        parameters = _coerce_parameter_types(parameters)
        return self.__unbinned_nll(
            self.__function(self.__data, parameters),
            self.__function(self.__phsp, parameters),
            self.__phsp_weights,
            self.__phsp_volume,
        )

    def gradient(
        self, parameters: Mapping[str, ParameterValue]
    ) -> dict[str, ParameterValue]:
        return self.__gradient(
            _coerce_parameter_types(parameters),
            self.__data,
            self.__phsp,
            self.__phsp_weights,
            self.__phsp_volume,
        )

    def hessian(self, parameters: Mapping[str, ParameterValue]) -> FloatArray:
        return self.__hessian(
            _coerce_parameter_types(parameters),
            self.__data,
            self.__phsp,
            self.__phsp_weights,
            self.__phsp_volume,
        )
