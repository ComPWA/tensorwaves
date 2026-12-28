# cspell: ignore nfcn
"""Minuit2 adapter to the `iminuit.Minuit` package."""

from __future__ import annotations

import logging
import math
import time
import warnings
from typing import TYPE_CHECKING, Any, Literal

import attrs
import iminuit
import numpy as np
from attrs import field, frozen
from iminuit.util import Matrix

from tensorwaves.interface import (
    Estimator,
    FitResult,
    FloatArray,
    Optimizer,
    ParameterValue,
)
from tensorwaves.optimizer.callbacks import (
    Callback,
    _cast_parameters,
    _create_log,
    _MatrixRow,
    register_specifics_serializer,
)
from tensorwaves.optimizer.parameter import ParameterFlattener

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

_LOGGER = logging.getLogger(__name__)


class Minuit2(Optimizer):
    """Adapter to `Minuit2 <https://root.cern.ch/root/htmldoc/guides/minuit2/Minuit2.html>`_.

    Implements the `.Optimizer` interface using `iminuit.Minuit`.

    :param callback: Optionally insert behavior through :mod:`.callbacks` into the
        :meth:`optimize` method.
    :param derivatives: Derivatives of the estimator to use in :meth:`optimize`. By
        default, Minuit2 estimates them numerically from estimator values. Use
        ``"gradient"`` for :meth:`.Estimator.gradient`, or ``"hessian"`` for both
        :meth:`.Estimator.gradient` and :meth:`.Estimator.hessian`. See
        :ref:`usage/basics:Analytic derivatives` for an example.
    :param minuit_modifier: Modify the internal `iminuit.Minuit` optimizer that is
        constructed during the :meth:`optimize` call. See :ref:`usage/basics:Minuit2`
        for an example.
    :param migrad_args: Keyword arguments given to :meth:`iminuit.Minuit.migrad`.
    """

    def __init__(
        self,
        callback: Callback | None = None,
        derivatives: Literal["numerical", "gradient", "hessian"] = "numerical",
        minuit_modifier: Callable[[iminuit.Minuit], None] | None = None,
        migrad_args: dict[str, Any] | None = None,
    ) -> None:
        if derivatives not in {"numerical", "gradient", "hessian"}:
            msg = (
                "derivatives must be 'numerical', 'gradient', or 'hessian', got"
                f" {derivatives!r}"
            )
            raise ValueError(msg)
        self.__callback = callback
        self.__use_gradient = derivatives != "numerical"
        self.__use_hessian = derivatives == "hessian"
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

        second_derivatives = (
            _create_second_derivatives(estimator, initial_parameters)
            if self.__use_hessian
            else {}
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="hessian overrides g2")
            minuit = iminuit.Minuit(
                wrapped_function,
                tuple(flattened_parameters.values()),
                grad=wrapped_gradient if self.__use_gradient else None,  # ty:ignore[invalid-argument-type]
                name=tuple(flattened_parameters),
                **second_derivatives,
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
            minimum_valid=_is_valid(minuit),
            execution_time=end_time - start_time,
            function_calls=minuit.fmin.nfcn,
            estimator_value=minuit.fmin.fval,
            parameter_values=parameter_handler.unflatten(parameter_values),
            parameter_errors=parameter_handler.unflatten(parameter_errors),
            specifics=minuit,
            initial_parameters=_cast_parameters(initial_parameters),
        )

        if self.__callback is not None:
            self.__callback.on_optimize_end(
                logs={
                    **_create_log(
                        optimizer=type(self),
                        estimator_type=type(estimator),
                        estimator_value=fit_result.estimator_value,
                        function_call=fit_result.function_calls,
                        parameters=fit_result.parameter_values,
                    ),
                    "fit_result": fit_result,
                }
            )

        return fit_result


def _create_second_derivatives(
    estimator: Estimator, initial_parameters: Mapping[str, ParameterValue]
) -> dict[str, Any]:
    """Create the second-derivative arguments for `iminuit.Minuit`.

    The full Hessian is accompanied by its diagonal, because Minuit2 asks for the
    diagonal without checking that it is available when the Hessian has a negative
    diagonal element at the starting point. This makes iminuit warn that the diagonal
    has no effect.
    """
    parameter_handler = ParameterFlattener(initial_parameters)
    names = tuple(parameter_handler.flatten(initial_parameters))

    def hessian(pars: list) -> FloatArray:
        parameters = parameter_handler.unflatten(dict(zip(names, pars, strict=True)))
        return estimator.hessian({**initial_parameters, **parameters})

    return {"g2": lambda pars: np.diagonal(hessian(pars)), "hessian": hessian}


def _is_valid(minuit: iminuit.Minuit) -> bool:
    """Check validity, as iminuit can accept a minimum for which the errors are NaN."""
    return minuit.valid and all(map(math.isfinite, minuit.errors))


@frozen
class MinuitSpecifics:
    """Part of `iminuit.Minuit` that `.YAMLSummary` writes to file.

    An `iminuit.Minuit` object cannot be restored from file, because it needs the
    function that it minimizes.
    """

    covariance: Matrix | None = field(eq=attrs.cmp_using(eq=np.array_equal))
    """Same as `iminuit.Minuit.covariance`."""


def _dump_minuit(minuit: iminuit.Minuit) -> dict[str, Any]:
    if minuit.covariance is None:
        return {}
    return {
        "parameters": list(minuit.parameters),
        "covariance": [_MatrixRow(row) for row in np.array(minuit.covariance).tolist()],
    }


def _load_minuit(entries: dict[str, Any]) -> MinuitSpecifics:
    if "covariance" not in entries:
        return MinuitSpecifics(covariance=None)
    covariance = Matrix(tuple(entries["parameters"]))
    covariance[...] = np.array(entries["covariance"], dtype=float)
    return MinuitSpecifics(covariance)


register_specifics_serializer(
    name="iminuit.Minuit",
    specifics_type=iminuit.Minuit,
    dump=_dump_minuit,
    load=_load_minuit,
)
