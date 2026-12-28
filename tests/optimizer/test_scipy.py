# cspell:ignore BFGS krylov nhev
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from tensorwaves.estimator import ChiSquared
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.optimizer.scipy import ScipyMinimizer

from . import (
    POLYNOMIAL_MINIMA_CASES,
    CallbackMock,
    Polynomial1DMinimaEstimator,
    assert_invocations,
)

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from tensorwaves.interface import Estimator


def describe_ScipyMinimizer():
    def it_invokes_the_callbacks_in_order(mocker: MockerFixture) -> None:
        estimator = Polynomial1DMinimaEstimator(lambda x: x**2 - 1)
        initial_params = {"x": 0.5}

        callback_stub = mocker.stub(name="callback_stub")
        scipy_optimizer = ScipyMinimizer(callback=CallbackMock(callback_stub))
        scipy_optimizer.optimize(estimator, initial_params)

        assert_invocations(callback_stub)

    @pytest.mark.parametrize(
        ("estimator", "initial_params", "expected_result"), POLYNOMIAL_MINIMA_CASES
    )
    def it_finds_the_minimum(
        estimator: Estimator,
        initial_params: dict,
        expected_result: dict | None,
    ):
        scipy_optimizer = ScipyMinimizer()
        fit_result = scipy_optimizer.optimize(estimator, initial_params)

        par_values = fit_result.parameter_values
        if expected_result:
            assert fit_result.minimum_valid is True
            for par_name, value in expected_result.items():
                assert value == pytest.approx(par_values[par_name], rel=1e-2, abs=1e-8)
        else:
            assert fit_result.minimum_valid is False

    @pytest.mark.parametrize("derivatives", ["g2", True])
    def it_rejects_unknown_derivatives(derivatives):
        with pytest.raises(ValueError, match="derivatives must be"):
            ScipyMinimizer(derivatives=derivatives)

    def it_does_not_pass_the_old_gradient_argument_to_scipy():
        with pytest.raises(TypeError, match="derivatives='gradient'"):
            ScipyMinimizer(use_analytic_gradient=True)  # ty:ignore[invalid-argument-type]

    @pytest.mark.parametrize("backend", ["jax", "torch"])
    @pytest.mark.parametrize(
        "method",
        [
            "Newton-CG",
            "dogleg",
            "trust-constr",
            "trust-exact",
            "trust-krylov",
            "trust-ncg",
        ],
    )
    def it_uses_the_hessian(backend: str, method: str):
        x, z, a = sp.symbols("x z a")
        function = create_parametrized_function(
            expression=sp.Abs(z * x + 1) ** 2 + a,
            parameters={z: 1 + 1j, a: 0.0},
            backend=backend,
        )
        domain = {"x": np.linspace(-1, 1, num=50)}
        observed_values = np.abs((2 + 0.5j) * domain["x"] + 1) ** 2 + 0.3
        estimator = ChiSquared(function, domain, observed_values)
        optimizer = ScipyMinimizer(method, derivatives="hessian")
        result = optimizer.optimize(estimator, {"z": 2.2 + 0.8j, "a": 0.2})
        assert result.specifics is not None
        assert result.specifics.nhev > 0
        assert result.parameter_values["z"] == pytest.approx(2 + 0.5j, abs=0.01)
        assert result.parameter_values["a"] == pytest.approx(0.3, abs=0.01)

    def it_rejects_a_hessian_for_methods_that_ignore_it():
        with pytest.raises(ValueError, match="BFGS does not use a Hessian"):
            ScipyMinimizer(derivatives="hessian")
