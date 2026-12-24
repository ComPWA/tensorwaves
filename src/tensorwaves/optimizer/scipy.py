# cspell:ignore BFGS disp nfev
"""Adapter to the `scipy.optimize` package."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Literal

from tensorwaves.function._backend import raise_missing_module_error
from tensorwaves.interface import Estimator, FitResult, Optimizer, ParameterValue
from tensorwaves.optimizer.parameter import ParameterFlattener

from .callbacks import Callback, _create_log

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

_LOGGER = logging.getLogger(__name__)


class ScipyMinimizer(Optimizer):
    """The Scipy Optimizer adapter.

    Implements the `~.interface.Optimizer` interface.

    :param method: Name of the method of :func:`scipy.optimize.minimize`.
    :param callback: Optionally insert behavior through :mod:`.callbacks` into the
        :meth:`optimize` method.
    :param derivatives: Derivatives of the estimator to use in :meth:`optimize`. By
        default, SciPy estimates them numerically from estimator values if the
        ``method`` needs them. Use ``"gradient"`` for :meth:`.Estimator.gradient`.
    :param scipy_options: Options of the ``method``.

    .. seealso::

        :ref:`usage/basics:Scipy`
    """

    def __init__(
        self,
        method: str = "BFGS",
        callback: Callback | None = None,
        derivatives: Literal["numerical", "gradient"] = "numerical",
        **scipy_options: dict[Any, Any],
    ) -> None:
        if "use_analytic_gradient" in scipy_options:
            msg = (
                "use_analytic_gradient has been replaced by derivatives. Use"
                " derivatives='gradient' instead of use_analytic_gradient=True"
            )
            raise TypeError(msg)
        if derivatives not in {"numerical", "gradient"}:
            msg = f"derivatives must be 'numerical' or 'gradient', got {derivatives!r}"
            raise ValueError(msg)
        self.__callback = callback
        self.__use_gradient = derivatives == "gradient"
        self.__method = method
        self.__minimize_options = scipy_options

    def optimize(  # ruff:ignore[complex-structure]
        self,
        estimator: Estimator,
        initial_parameters: Mapping[str, ParameterValue],
    ) -> FitResult:
        try:
            from scipy.optimize import minimize  # ruff:ignore[import-outside-top-level]
        except ImportError:  # pragma: no cover
            raise_missing_module_error("scipy", extras_require="scipy")

        parameter_handler = ParameterFlattener(initial_parameters)
        flattened_parameters = parameter_handler.flatten(initial_parameters)

        n_function_calls = 0
        iterations = 0
        estimator_value = 0.0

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

        def create_parameter_dict(
            pars: Iterable[float],
        ) -> dict[str, ParameterValue]:
            return parameter_handler.unflatten(
                dict(zip(flattened_parameters.keys(), pars, strict=True))
            )

        def wrapped_function(pars: list) -> float:
            nonlocal n_function_calls, estimator_value
            n_function_calls += 1
            update_parameters(pars)
            parameters = parameter_handler.unflatten(flattened_parameters)
            estimator_value = estimator(parameters)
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
            return float(estimator_value)

        def wrapped_gradient(pars: list) -> Iterable[float]:
            update_parameters(pars)
            parameters = parameter_handler.unflatten(flattened_parameters)
            grad = estimator.gradient(parameters)
            return parameter_handler.flatten_gradient(grad)

        def wrapped_callback(pars: Iterable[float]) -> None:
            nonlocal iterations
            iterations += 1
            if self.__callback is not None:
                self.__callback.on_iteration_end(
                    iterations,
                    logs=_create_log(
                        optimizer=type(self),
                        estimator_type=type(estimator),
                        estimator_value=estimator_value,
                        function_call=n_function_calls,
                        parameters=create_parameter_dict(pars),
                    ),
                )

        start_time = time.time()
        fit_result = minimize(
            wrapped_function,
            list(flattened_parameters.values()),
            method=self.__method,
            jac=wrapped_gradient if self.__use_gradient else None,
            options=self.__minimize_options,
            callback=wrapped_callback,
        )
        end_time = time.time()

        fit_result = FitResult(
            minimum_valid=fit_result.success,
            execution_time=end_time - start_time,
            function_calls=fit_result.nfev,
            estimator_value=fit_result.fun,
            parameter_values=create_parameter_dict(fit_result.x),
            iterations=fit_result.nit,
            specifics=fit_result,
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
