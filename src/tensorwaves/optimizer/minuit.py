# cspell: ignore nfcn
"""Minuit2 adapter to the `iminuit.Minuit` package."""

from __future__ import annotations

import logging
import math
import time
import warnings
from typing import TYPE_CHECKING, Any, Literal

import iminuit
import numpy as np

from tensorwaves.interface import (
    Estimator,
    FitResult,
    FloatArray,
    Optimizer,
    ParameterValue,
)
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
    :param second_derivative: Supply the full Hessian ("hessian") or only its diagonal
        ("g2") from :meth:`.Estimator.hessian` when calling :meth:`optimize`. Also
        enables the analytic gradient. See :ref:`usage/basics:Analytic derivatives` for
        an example.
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
            return parameter_handler.flatten_gradient(grad)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="hessian overrides g2")
            minuit = iminuit.Minuit(
                wrapped_function,  # ty:ignore[invalid-argument-type]
                tuple(flattened_parameters.values()),
                grad=wrapped_gradient if self.__use_gradient else None,  # ty:ignore[invalid-argument-type]
                name=tuple(flattened_parameters),
                **_create_second_derivatives(
                    estimator, initial_parameters, mode=self.__second_derivative
                ),
            )
        minuit.errors = tuple(
            0.1 * abs(x) if abs(x) else 0.1 for x in flattened_parameters.values()
        )
        minuit.errordef = (
            iminuit.Minuit.LIKELIHOOD
        )  # that error definition should be defined in the estimator

        if self.__minuit_modifier is not None:
            self.__minuit_modifier(minuit)
        _validate_fixed_parameters(minuit, mode=self.__second_derivative)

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
            minimum_valid=_is_valid(minuit),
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


def _create_second_derivatives(
    estimator: Estimator,
    initial_parameters: Mapping[str, ParameterValue],
    mode: Literal["g2", "hessian"] | None,
) -> dict[str, Any]:
    """Create the second-derivative arguments for `iminuit.Minuit`.

    The full Hessian is accompanied by its diagonal, because Minuit2 asks for the
    diagonal without checking that it is available when the Hessian has a negative
    diagonal element at the starting point. This makes iminuit warn that the diagonal
    has no effect.
    """
    if mode is None:
        return {}
    parameter_handler = ParameterFlattener(initial_parameters)
    names = tuple(parameter_handler.flatten(initial_parameters))

    def hessian(pars: list) -> FloatArray:
        parameters = parameter_handler.unflatten(dict(zip(names, pars, strict=True)))
        return estimator.hessian({**initial_parameters, **parameters})

    second_derivatives: dict[str, Any] = {"g2": lambda pars: np.diagonal(hessian(pars))}
    if mode == "hessian":
        second_derivatives["hessian"] = hessian
    return second_derivatives


def _validate_fixed_parameters(
    minuit: iminuit.Minuit, mode: Literal["g2", "hessian"] | None
) -> None:
    """Prevent fits for which iminuit reports a valid minimum with wrong errors.

    With fixed parameters, iminuit 2.33 does not correctly map the full Hessian to the
    free parameters.
    """
    fixed_names = [parameter.name for parameter in minuit.params if parameter.is_fixed]
    if mode == "hessian" and fixed_names:
        msg = (
            "second_derivative='hessian' results in wrong parameter errors if there are"
            f" fixed parameters ({', '.join(fixed_names)}). Leave them out of the"
            " initial parameters to keep their default values, or use 'g2'."
        )
        raise ValueError(msg)


def _is_valid(minuit: iminuit.Minuit) -> bool:
    """Check validity, as iminuit can accept a minimum for which the errors are NaN."""
    return minuit.valid and all(map(math.isfinite, minuit.errors))
