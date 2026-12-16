# cspell: ignore nfcn
"""Minuit2 adapter to the `iminuit.Minuit` package."""

from __future__ import annotations

import logging
import time
import warnings
from typing import TYPE_CHECKING, Any, Literal

import iminuit

from tensorwaves.config import _initialize_jax
from tensorwaves.interface import Estimator, FitResult, Optimizer, ParameterValue
from tensorwaves.optimizer.callbacks import Callback, _create_log
from tensorwaves.optimizer.parameter import ParameterFlattener

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

_LOGGER = logging.getLogger(__name__)


class Minuit2(Optimizer):
    """Adapter to `Minuit2 <https://root.cern.ch/root/htmldoc/guides/minuit2/Minuit2.html>`_.

    Implements the `.Optimizer` interface using `iminuit.Minuit`.

    :param callback: Optionally insert behavior through :mod:`.callbacks` into the
        :meth:`optimize` method.
    :param use_analytic_gradient: Use the :meth:`.Estimator.gradient` when calling
        :meth:`optimize`.
    :param second_derivative: Supply the Hessian diagonal ("g2") or full Hessian
        ("hessian"). Requires a JAX-traceable estimator and iminuit with second
        derivative support. Also enables the analytic gradient. The compiled derivative
        functions are reused when :meth:`optimize` is called again with the same
        estimator and the same parameter names.
    :param minuit_modifier: Modify the internal `iminuit.Minuit` optimizer that is
        constructed during the :meth:`optimize` call. See :ref:`usage/basics:Minuit2`
        for an example.
    :param migrad_args: Keyword arguments given to :meth:`iminuit.Minuit.migrad`.
    """

    def __init__(
        self,
        callback: Callback | None = None,
        use_analytic_gradient: bool = False,
        minuit_modifier: Callable[[iminuit.Minuit], None] | None = None,
        migrad_args: dict[str, Any] | None = None,
        *,
        second_derivative: Literal["g2", "hessian"] | None = None,
    ) -> None:
        if second_derivative not in {None, "g2", "hessian"}:
            msg = "second_derivative must be 'g2', 'hessian' or None"
            raise ValueError(msg)
        self.__second_derivative = second_derivative
        self.__callback = callback
        self.__use_gradient = use_analytic_gradient or second_derivative is not None
        if minuit_modifier is not None and not callable(minuit_modifier):
            msg = (
                "minuit_modifier has to be a callable that takes a"
                f" {iminuit.Minuit.__module__}.{iminuit.Minuit.__name__} instance. See"
                " constructor signature."
            )
            raise TypeError(msg)
        self.__minuit_modifier = minuit_modifier
        self.__migrad_args = {} if migrad_args is None else migrad_args
        self.__curvature_cache: tuple[Estimator, tuple, dict[str, Any]] | None = None

    def optimize(
        self,
        estimator: Estimator,
        initial_parameters: Mapping[str, ParameterValue],
    ) -> FitResult:
        parameter_handler = ParameterFlattener(initial_parameters)
        flattened_parameters = parameter_handler.flatten(initial_parameters)

        n_function_calls = 0

        parameters = parameter_handler.unflatten(flattened_parameters)
        if self.__callback is not None:
            self.__callback.on_optimize_start(
                logs=_create_log(
                    optimizer=type(self),
                    estimator_type=type(estimator),
                    estimator_value=estimator(parameters),
                    function_call=n_function_calls,
                    parameters=parameters,
                )
            )

        def update_parameters(pars: list) -> None:
            for i, k in enumerate(flattened_parameters):
                flattened_parameters[k] = pars[i]

        def wrapped_function(pars: list) -> float:
            nonlocal n_function_calls
            n_function_calls += 1
            update_parameters(pars)
            parameters = parameter_handler.unflatten(flattened_parameters)
            estimator_value = float(estimator(parameters))
            if self.__callback is not None:
                self.__callback.on_function_call_end(
                    n_function_calls,
                    logs=_create_log(
                        optimizer=type(self),
                        estimator_type=type(estimator),
                        estimator_value=estimator_value,
                        function_call=n_function_calls,
                        parameters=parameters,
                    ),
                )
            return estimator_value

        def wrapped_gradient(pars: list) -> Iterable[float]:
            update_parameters(pars)
            parameters = parameter_handler.unflatten(flattened_parameters)
            grad = estimator.gradient(parameters)
            values = parameter_handler.flatten({
                k: complex(v) if isinstance(parameters[k], complex) else v
                for k, v in grad.items()
            })
            return [values[name] for name in flattened_parameters]

        with warnings.catch_warnings():
            # The Hessian diagonal is passed along with the full Hessian, see
            # _curvature_kwargs, which iminuit reports as having no effect.
            warnings.filterwarnings("ignore", message="hessian overrides g2")
            minuit = iminuit.Minuit(
                wrapped_function,  # ty:ignore[invalid-argument-type]
                tuple(flattened_parameters.values()),
                grad=wrapped_gradient if self.__use_gradient else None,  # ty:ignore[invalid-argument-type]
                name=tuple(flattened_parameters),
                **self.__get_curvature_kwargs(estimator, initial_parameters),
            )
        minuit.errors = tuple(
            0.1 * abs(x) if abs(x) else 0.1 for x in flattened_parameters.values()
        )
        minuit.errordef = (
            iminuit.Minuit.LIKELIHOOD
        )  # that error definition should be defined in the estimator

        if self.__minuit_modifier is not None:
            self.__minuit_modifier(minuit)

        start_time = time.time()
        minuit.migrad(**self.__migrad_args)
        end_time = time.time()

        parameter_values = {}
        parameter_errors = {}
        for i, name in enumerate(flattened_parameters):
            par_state = minuit.params[i]
            parameter_values[name] = par_state.value
            parameter_errors[name] = par_state.error

        assert minuit.fmin is not None  # ruff:ignore[assert]
        fit_result = FitResult(
            minimum_valid=minuit.valid,
            execution_time=end_time - start_time,
            function_calls=minuit.fmin.nfcn,
            estimator_value=minuit.fmin.fval,
            parameter_values=parameter_handler.unflatten(parameter_values),
            parameter_errors=parameter_handler.unflatten(parameter_errors),
            specifics=minuit,
        )

        if self.__callback is not None:
            self.__callback.on_optimize_end(
                logs=_create_log(
                    optimizer=type(self),
                    estimator_type=type(estimator),
                    estimator_value=fit_result.estimator_value,
                    function_call=fit_result.function_calls,
                    parameters=fit_result.parameter_values,
                )
            )

        return fit_result

    def __get_curvature_kwargs(
        self, estimator: Estimator, initial: Mapping[str, ParameterValue]
    ) -> dict[str, Any]:
        signature = tuple((k, isinstance(v, complex)) for k, v in initial.items())
        cache = self.__curvature_cache
        if cache is not None and cache[0] is estimator and cache[1] == signature:
            return cache[2]
        kwargs = _curvature_kwargs(estimator, initial, self.__second_derivative)
        self.__curvature_cache = (estimator, signature, kwargs)
        return kwargs


def _curvature_kwargs(
    estimator: Estimator, initial: Mapping[str, ParameterValue], mode: str | None
) -> dict[str, Any]:
    """Differentiate in Minuit's real coordinates, including complex cross terms."""
    if mode is None:
        return {}
    jax = _initialize_jax()
    jnp = jax.numpy

    def objective(pars: Any) -> float:
        values = iter(pars)
        parameters = {}
        for name, start in initial.items():
            value = next(values)
            if isinstance(start, complex):
                value += 1j * next(values)
            parameters[name] = value
        return estimator(parameters)

    if mode == "hessian":
        hessian = jax.jit(jax.hessian(objective))
        # Minuit2 asks for the diagonal without checking that it is available when
        # the Hessian has a negative diagonal element at the starting point.
        return {"hessian": hessian, "g2": lambda pars: jnp.diagonal(hessian(pars))}

    @jax.jit
    def diagonal(pars: Any) -> Any:
        _, product = jax.linearize(jax.grad(objective), pars)
        return jax.lax.map(
            lambda i: product(jax.nn.one_hot(i, pars.size, dtype=pars.dtype))[i],
            jnp.arange(pars.size),
        )

    return {"g2": diagonal}
