# cspell: ignore nhessian Rosenbrock
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from tensorwaves.estimator import ChiSquared, UnbinnedNLL
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.interface import Estimator
from tensorwaves.optimizer.minuit import Minuit2

from . import (
    POLYNOMIAL_MINIMA_CASES,
    CallbackMock,
    Polynomial1DMinimaEstimator,
    assert_invocations,
)

if TYPE_CHECKING:
    import iminuit
    from pytest_mock import MockerFixture


def describe_Minuit2():
    def it_invokes_the_callbacks_in_order(mocker: MockerFixture) -> None:
        estimator = Polynomial1DMinimaEstimator(lambda x: x**2 - 1)
        initial_params = {"x": 0.5}

        callback_stub = mocker.stub(name="callback_stub")
        minuit2 = Minuit2(callback=CallbackMock(callback_stub))
        minuit2.optimize(estimator, initial_params)

        assert_invocations(callback_stub)

    @pytest.mark.parametrize(
        ("estimator", "initial_params", "expected_result"), POLYNOMIAL_MINIMA_CASES
    )
    def it_finds_the_minimum_within_the_parameter_errors(
        estimator: Estimator,
        initial_params: dict[str, float],
        expected_result: dict[str, float] | None,
    ):
        minuit2 = Minuit2()
        fit_result = minuit2.optimize(estimator, initial_params)

        par_values = fit_result.parameter_values
        par_errors = fit_result.parameter_errors
        assert par_errors is not None

        if expected_result:
            for par_name, value in expected_result.items():
                par_value = par_values[par_name]
                par_error = par_errors[par_name]
                assert isinstance(par_value, float)
                assert isinstance(par_error, float)
                assert value == pytest.approx(par_value, abs=3 * par_error)
        else:
            assert fit_result.minimum_valid is False

    def describe_hessian():
        def it_optimizes_complex_parameters():
            x, z, a = sp.symbols("x z a")
            function = create_parametrized_function(
                expression=sp.Abs(z * x + 1) ** 2 + a,
                parameters={z: 1 + 1j, a: 0.0},
                backend="jax",
            )
            domain = {"x": np.linspace(-1, 1, num=50)}
            observed_values = np.abs((2 + 0.5j) * domain["x"] + 1) ** 2 + 0.3
            estimator = ChiSquared(function, domain, observed_values)
            optimizer = Minuit2(derivatives="hessian")
            result = optimizer.optimize(estimator, {"z": 1 + 1j, "a": 0.0})
            assert result.minimum_valid
            assert result.parameter_values["z"] == pytest.approx(2 + 0.5j, abs=0.01)
            assert result.parameter_values["a"] == pytest.approx(0.3, abs=0.01)
            assert result.specifics is not None
            assert result.specifics.nhessian > 0

        def it_converges_from_a_negative_diagonal():
            optimizer = Minuit2(derivatives="hessian")
            result = optimizer.optimize(Rosenbrock(), {"x": 0.5, "y": 2.0})
            assert result.minimum_valid
            assert result.parameter_values == pytest.approx({"x": 1, "y": 1}, abs=0.01)

        def it_respects_limits():
            def set_limits(minuit: iminuit.Minuit) -> None:
                minuit.limits["y"] = (0, 5)

            optimizer = Minuit2(derivatives="hessian", minuit_modifier=set_limits)
            result = optimizer.optimize(Rosenbrock(), {"x": 0.5, "y": 2.0})
            assert result.minimum_valid
            assert result.parameter_values == pytest.approx({"x": 1, "y": 1}, abs=0.01)

        def it_requires_a_hessian():
            class NoHessian(Rosenbrock):
                hessian = Estimator.hessian

            optimizer = Minuit2(derivatives="hessian")
            with pytest.raises(NotImplementedError, match="NoHessian"):
                optimizer.optimize(NoHessian(), {"x": 0.5, "y": 2.0})

    def it_finds_the_same_minimum_with_torch_as_with_jax():
        optimizer = Minuit2(derivatives="hessian")
        expected, result = (
            optimizer.optimize(*_create_gaussian_fit(backend))
            for backend in ["jax", "torch"]
        )
        assert result.minimum_valid
        assert result.parameter_values == pytest.approx(expected.parameter_values)
        assert result.parameter_errors == pytest.approx(expected.parameter_errors)

    def describe_fixed_parameters():
        def it_computes_the_same_errors_as_with_the_gradient():
            estimator, initial_parameters = _create_gaussian_fit()
            expected = Minuit2(
                derivatives="gradient", minuit_modifier=_fix_mean
            ).optimize(estimator, initial_parameters)
            result = Minuit2(derivatives="hessian", minuit_modifier=_fix_mean).optimize(
                estimator, initial_parameters
            )
            assert result.minimum_valid
            assert result.parameter_values["m"] == initial_parameters["m"]
            assert result.parameter_values == pytest.approx(
                expected.parameter_values, rel=1e-2
            )
            assert result.parameter_errors == pytest.approx(
                expected.parameter_errors, rel=1e-2
            )

        def it_computes_the_same_errors_if_the_parameter_is_left_out():
            estimator, initial_parameters = _create_gaussian_fit()
            expected = Minuit2(
                derivatives="gradient", minuit_modifier=_fix_mean
            ).optimize(estimator, initial_parameters)
            del initial_parameters["m"]
            optimizer = Minuit2(derivatives="hessian")
            result = optimizer.optimize(estimator, initial_parameters)
            assert result.minimum_valid
            assert result.parameter_errors is not None
            assert expected.parameter_errors is not None
            for name in initial_parameters:
                assert result.parameter_errors[name] == pytest.approx(
                    expected.parameter_errors[name], rel=1e-2
                )

    @pytest.mark.parametrize("derivatives", ["g2", True])
    def it_rejects_unknown_derivatives(derivatives):
        with pytest.raises(ValueError, match="derivatives must be"):
            Minuit2(derivatives=derivatives)

    def it_does_not_accept_a_minimum_without_finite_errors():
        x, m, s, b = sp.symbols("x m s b")
        function = create_parametrized_function(
            expression=sp.exp(-(((x - m) / s) ** 2) / 2) + b,
            parameters={m: 0.1, s: 1.2, b: 0.3},
            backend="jax",
        )
        rng = np.random.default_rng(seed=0)
        estimator = UnbinnedNLL(
            function,
            data={"x": rng.normal(size=1_000)},
            phsp={"x": np.linspace(-5, 5, num=10_000)},
            phsp_volume=10,
        )
        optimizer = Minuit2(derivatives="hessian")
        result = optimizer.optimize(estimator, function.parameters)
        assert result.parameter_errors is not None
        assert np.isnan(result.parameter_errors["b"])
        assert not result.minimum_valid


def _create_gaussian_fit(
    backend: str = "jax",
) -> tuple[UnbinnedNLL, dict[str, float]]:
    x, m, s, b = sp.symbols("x m s b")
    initial_parameters = {"m": 0.3, "s": 1.3, "b": 0.1}
    function = create_parametrized_function(
        expression=sp.exp(-(((x - m) / s) ** 2) / 2) + b,
        parameters={m: 0.3, s: 1.3, b: 0.1},
        backend=backend,
    )
    rng = np.random.default_rng(seed=0)
    signal = rng.normal(size=5_000)
    background = rng.uniform(-5, 5, size=2_000)
    estimator = UnbinnedNLL(
        function,
        data={"x": np.concatenate([signal, background])},
        phsp={"x": np.linspace(-5, 5, num=10_000)},
        phsp_volume=10,
    )
    return estimator, initial_parameters


def _fix_mean(minuit: iminuit.Minuit) -> None:
    minuit.fixed["m"] = True


class Rosenbrock(Estimator):
    def __call__(self, parameters, /):
        x, y = parameters["x"], parameters["y"]
        return 100 * (y - x**2) ** 2 + (1 - x) ** 2

    def gradient(self, parameters, /):
        x, y = parameters["x"], parameters["y"]
        return {"x": -400 * x * (y - x**2) - 2 * (1 - x), "y": 200 * (y - x**2)}

    def hessian(self, parameters, /):
        x, y = parameters["x"], parameters["y"]
        return np.array([[1200 * x**2 - 400 * y + 2, -400 * x], [-400 * x, 200]])
