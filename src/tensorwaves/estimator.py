"""Defines estimators which estimate a model's ability to represent the data.

All estimators have to implement the `.Estimator` interface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

from tensorwaves.config import _initialize_jax
from tensorwaves.data.transform import SympyDataTransformer
from tensorwaves.function._backend import find_function, raise_missing_module_error
from tensorwaves.function.sympy import create_parametrized_function, prepare_caching
from tensorwaves.interface import (
    DataSample,
    DataTransformer,
    Estimator,
    ParameterValue,
    ParametrizedFunction,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    import numpy as np
    import sympy as sp

EstimatorBackend = Literal["jax", "numba", "numpy", "tensorflow"]
"""Computational backend with which an estimator can compute its sums.

This set is smaller than what :func:`.create_function` accepts, because that function
passes any other backend name on to :func:`~sympy.utilities.lambdify.lambdify`.
"""


def create_cached_function(
    expression: sp.Expr,
    parameters: Mapping[sp.Basic, ParameterValue],
    backend: str,
    free_parameters: Iterable[sp.Basic],
    *,
    use_cse: bool = True,
) -> tuple[ParametrizedFunction[DataSample, np.ndarray], DataTransformer]:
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
    ValueError: Backend must be one of ['jax', 'numba', 'numpy', 'tensorflow'], got "math"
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


def gradient_creator(
    function: Callable[[Mapping[str, ParameterValue]], ParameterValue],
    backend: EstimatorBackend | None = None,
) -> Callable[[Mapping[str, ParameterValue]], dict[str, ParameterValue]]:
    """Create a function that computes the gradient with respect to the parameters.

    If no ``backend`` is given, it is the backend that the ``function`` exposes through
    a ``backend`` attribute, or NumPy if there is none.
    """
    backend = _determine_backend(function, backend)
    if backend == "jax":
        try:
            jax = _initialize_jax()
        except ImportError:  # pragma: no cover
            raise_missing_module_error("jax", extras_require="jax")
        gradient = jax.grad(function)

        def conjugated_gradient(
            parameters: Mapping[str, ParameterValue],
        ) -> dict[str, ParameterValue]:
            # jax.grad() returns the conjugated Wirtinger derivative ∂f/∂x - i∂f/∂y
            # for complex-valued parameters, so conjugate to get a complex number
            # whose real and imaginary parts are (∂f/∂x, ∂f/∂y)
            return {k: v.conjugate() for k, v in gradient(parameters).items()}

        return conjugated_gradient

    def raise_gradient_not_implemented(
        parameters: Mapping[str, ParameterValue],
    ) -> dict[str, ParameterValue]:
        msg = f"Gradient not implemented for back-end {backend}."
        raise NotImplementedError(msg)

    return raise_gradient_not_implemented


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

    .. seealso::

        :doc:`/usage/chi-squared`
    """

    def __init__(
        self,
        function: ParametrizedFunction[DataSample, np.ndarray],
        domain: DataSample,
        observed_values: np.ndarray,
        weights: np.ndarray | None = None,
        backend: EstimatorBackend | None = None,
    ) -> None:
        backend = _determine_backend(function, backend)
        self.__function = function
        self.__domain = domain
        self.__observed_values = observed_values
        if weights is None:
            ones = find_function("ones", backend)
            self.__weights = ones(len(self.__observed_values))
        else:
            self.__weights = weights

        self.__gradient = gradient_creator(self.__call__, backend)
        self.__sum = find_function("sum", backend)

    def __call__(self, parameters: Mapping[str, ParameterValue], /) -> float:
        computed_values = self.__function(self.__domain, parameters)
        chi_squared = self.__weights * (computed_values - self.__observed_values) ** 2
        return self.__sum(chi_squared)

    def gradient(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> dict[str, ParameterValue]:
        return self.__gradient(parameters)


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

    .. seealso::

        :doc:`/usage/unbinned-fit`
    """

    def __init__(
        self,
        function: ParametrizedFunction[DataSample, np.ndarray],
        data: DataSample,
        phsp: DataSample,
        phsp_volume: float = 1.0,
        backend: EstimatorBackend | None = None,
    ) -> None:
        backend = _determine_backend(function, backend)
        self.__data = dict(data)  # shallow copy
        self.__phsp = {k: v for k, v in phsp.items() if k != "weights"}
        self.__phsp_weights = phsp.get("weights")
        self.__function = function
        self.__gradient = gradient_creator(self.__call__, backend)

        self.__mean = find_function("mean", backend)
        self.__sum = find_function("sum", backend)
        self.__log = find_function("log", backend)

        self.__phsp_volume = phsp_volume

    def __call__(self, parameters: Mapping[str, ParameterValue], /) -> float:
        data_intensities = self.__function(self.__data, parameters)
        phsp_intensities = self.__function(self.__phsp, parameters)
        if self.__phsp_weights is not None:
            phsp_intensities = self.__phsp_weights * phsp_intensities
        normalization_integral = self.__phsp_volume * self.__mean(phsp_intensities)
        log_normalization = len(data_intensities) * self.__log(normalization_integral)
        return log_normalization - self.__sum(self.__log(data_intensities))

    def gradient(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> dict[str, ParameterValue]:
        return self.__gradient(parameters)
