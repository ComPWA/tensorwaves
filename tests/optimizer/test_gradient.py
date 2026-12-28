from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from tensorwaves.estimator import ChiSquared, gradient_creator, jacobian_creator
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.optimizer.minuit import Minuit2
from tensorwaves.optimizer.scipy import ScipyMinimizer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tensorwaves.estimator import EstimatorBackend
    from tensorwaves.interface import ParameterValue


class Function1D:
    def __init__(self, a: float, b: float, c: float) -> None:
        self.__a = a
        self.__b = b
        self.__c = c

    def __call__(self, parameters: Mapping[str, ParameterValue]) -> ParameterValue:
        x = parameters["x"]
        return self.__a * x * x + self.__b * x + self.__c

    def true_gradient(
        self, parameters: dict[str, ParameterValue]
    ) -> dict[str, ParameterValue]:
        return {"x": 2.0 * self.__a * parameters["x"] + self.__b}


class Function2D:
    def __init__(self, a: float, b: float, c: float) -> None:
        self.__a = a
        self.__b = b
        self.__c = c

    def __call__(self, parameters: Mapping[str, ParameterValue]) -> ParameterValue:
        x = parameters["x"]
        y = parameters["y"]
        return self.__a * x * x - self.__b * x * y + self.__c * y

    def true_gradient(
        self, parameters: dict[str, ParameterValue]
    ) -> dict[str, ParameterValue]:
        return {
            "x": 2.0 * self.__a * parameters["x"] - self.__b * parameters["y"],
            "y": -self.__b * parameters["x"] + self.__c,
        }


class ComplexFunction:
    """Real-valued function of a complex parameter and a real parameter."""

    def __init__(self, a: float, b: float) -> None:
        self.__a = a
        self.__b = b

    def __call__(self, parameters: Mapping[str, ParameterValue]) -> ParameterValue:
        z = parameters["z"]
        x = parameters["x"]
        if not hasattr(z, "real"):  # TensorFlow
            import tensorflow as tf

            return self.__a * tf.math.real(z) ** 2 + self.__b * tf.math.imag(z) * x
        return self.__a * z.real**2 + self.__b * z.imag * x

    def true_gradient(
        self, parameters: dict[str, ParameterValue]
    ) -> dict[str, ParameterValue]:
        z = complex(parameters["z"])
        x = parameters["x"]
        return {
            "z": complex(2.0 * self.__a * z.real, self.__b * x),
            "x": self.__b * z.imag,
        }


def describe_gradient_creator():
    @pytest.mark.parametrize(
        ("function", "params_cases"),
        [
            (
                Function1D(a=2, b=3, c=5),
                [{"x": x} for x in np.arange(-1.0, 1.0, 0.5)],
            ),
            (
                Function1D(a=-4, b=1, c=2),
                [{"x": x} for x in np.arange(-1.0, 1.0, 0.5)],
            ),
            (
                Function1D(a=3, b=-2, c=-7),
                [{"x": x} for x in np.arange(-1.0, 1.0, 0.5)],
            ),
            (
                Function2D(a=2, b=3, c=5),
                [
                    {"x": x, "y": y}
                    for x, y in product(
                        np.arange(-1.0, 1.0, 0.5), np.arange(-1.0, 1.0, 0.5)
                    )
                ],
            ),
            (
                Function2D(a=-4, b=1, c=2),
                [
                    {"x": x, "y": y}
                    for x, y in product(
                        np.arange(-1.0, 1.0, 0.5), np.arange(-1.0, 1.0, 0.5)
                    )
                ],
            ),
            (
                Function2D(a=3, b=-2, c=-7),
                [
                    {"x": x, "y": y}
                    for x, y in product(
                        np.arange(-1.0, 1.0, 0.5), np.arange(-1.0, 1.0, 0.5)
                    )
                ],
            ),
            (
                ComplexFunction(a=2, b=3),
                [
                    {"z": complex(re, im), "x": x}
                    for re, im, x in product(
                        np.arange(-1.0, 1.0, 0.5),
                        np.arange(-1.0, 1.0, 0.5),
                        [-2.0, 1.0],
                    )
                ],
            ),
            (
                ComplexFunction(a=-4, b=1),
                [
                    {"z": complex(re, im), "x": x}
                    for re, im, x in product(
                        np.arange(-1.0, 1.0, 0.5),
                        np.arange(-1.0, 1.0, 0.5),
                        [-2.0, 1.0],
                    )
                ],
            ),
        ],
    )
    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_reproduces_the_analytic_gradient(
        backend: EstimatorBackend,
        function: ComplexFunction | Function1D | Function2D,
        params_cases: list[dict[str, ParameterValue]],
    ):
        gradient = gradient_creator(function, backend=backend)
        for params in params_cases:
            gradient_values = gradient(params)
            assert gradient_values == function.true_gradient(params)

    def it_infers_the_backend_from_the_function():
        class JaxFunction1D(Function1D):
            backend = "jax"

        parameters: dict[str, ParameterValue] = {"x": 0.5}
        function = JaxFunction1D(a=3, b=-2, c=-7)
        gradient = gradient_creator(function)
        assert gradient(parameters) == function.true_gradient(parameters)
        gradient = gradient_creator(Function1D(a=3, b=-2, c=-7))
        with pytest.raises(NotImplementedError, match="back-end numpy"):
            gradient(parameters)

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    @pytest.mark.parametrize(
        ("expression", "message"),
        [
            (sp.Symbol("a") * sp.Symbol("x"), r"shape:? \(3,\)"),
            (sp.Symbol("a") * (1 + sp.I), "complex"),
        ],
        ids=["array", "complex"],
    )
    def it_requires_a_single_real_number(
        backend: EstimatorBackend, expression: sp.Expr, message: str
    ):
        function = create_parametrized_function(
            expression, {sp.Symbol("a"): 1.0}, backend=backend
        )
        data = {"x": np.array([1.0, 2.0, 3.0])}
        gradient = gradient_creator(
            lambda p: function(data, p),  # ty:ignore[invalid-argument-type]
            backend=backend,
        )
        with pytest.raises(TypeError, match=message):
            gradient({"a": 1.0})

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_rejects_symbolic_parameter_names(backend: EstimatorBackend):
        gradient = gradient_creator(Function1D(a=3, b=-2, c=-7), backend=backend)
        with pytest.raises(TypeError, match=r"got x \(Symbol\)"):
            gradient({sp.Symbol("x"): 0.5})  # ty:ignore[invalid-argument-type]


def describe_jacobian_creator():
    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    @pytest.mark.parametrize("use_cse", [False, True])
    def it_reproduces_numerical_derivatives(backend: EstimatorBackend, use_cse: bool):
        a, x, y, z = sp.symbols("a x y z")
        amplitude = z * sp.exp(-a * x) + sp.sqrt(y - 2) / (x - a + sp.I)
        function = create_parametrized_function(
            sp.Abs(amplitude) ** 2,
            parameters={a: 0.7, z: 0.4 - 1.3j},
            backend=backend,
            use_cse=use_cse,
        )
        data = {"x": np.linspace(0, 2, num=6), "y": np.linspace(1, 4, num=6)}
        jacobian = jacobian_creator(lambda p: function(data, p), backend=backend)
        parameters = function.parameters
        result = jacobian(parameters)

        def differentiate(name: str, step: complex) -> np.ndarray:
            upper = function(data, {name: parameters[name] + step})
            lower = function(data, {name: parameters[name] - step})
            return (np.asarray(upper) - np.asarray(lower)) / (2 * abs(step))

        assert set(result) == {"a", "z"}
        np.testing.assert_allclose(
            result["a"], differentiate("a", 1e-5), rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(
            result["z"],
            differentiate("z", 1e-5) + 1j * differentiate("z", 1e-5j),
            rtol=1e-6,
            atol=1e-8,
        )

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_agrees_with_the_gradient_for_a_single_number(backend: EstimatorBackend):
        function = ComplexFunction(a=2, b=3)
        parameters: dict[str, ParameterValue] = {"z": 0.5 - 2j, "x": 1.5}
        jacobian = jacobian_creator(function, backend=backend)
        assert jacobian(parameters) == function.true_gradient(parameters)

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_returns_zeros_for_unused_parameters(backend: EstimatorBackend):
        jacobian = jacobian_creator(lambda p: 2 * p["a"], backend=backend)
        assert jacobian({"a": 1.0, "b": 3.0, "z": 1j}) == {"a": 2, "b": 0, "z": 0}

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_requires_real_values(backend: EstimatorBackend):
        jacobian = jacobian_creator(lambda p: p["z"] ** 2, backend=backend)
        with pytest.raises(TypeError, match="returns real numbers"):
            jacobian({"z": 1 + 2j})

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_rejects_invalid_parameters(backend: EstimatorBackend):
        jacobian = jacobian_creator(lambda p: 2 * p["a"], backend=backend)
        with pytest.raises(TypeError, match=r"got a \(Symbol\)"):
            jacobian({sp.Symbol("a"): 1.0})  # ty:ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="scalar parameter values"):
            jacobian({"a": np.array([1.0, 2.0])})  # ty:ignore[invalid-argument-type]

    def it_infers_the_backend_from_the_function():
        jacobian = jacobian_creator(Function1D(a=3, b=-2, c=-7))
        with pytest.raises(NotImplementedError, match="back-end numpy"):
            jacobian({"x": 0.5})


def describe_optimize_with_analytic_gradient():
    @pytest.fixture
    def estimator() -> ChiSquared:
        x, a, b = sp.symbols("x a b")
        function = create_parametrized_function(
            a * x**2 + b, parameters={a: 1.0, b: 1.0}, backend="jax"
        )
        domain = {"x": np.linspace(0, 1, num=50)}
        return ChiSquared(
            function, domain, observed_values=3 * domain["x"] ** 2 + 0.5, backend="jax"
        )

    def it_passes_the_gradient_in_parameter_order_to_minuit(estimator: ChiSquared):
        # A fit result cannot show this, because Minuit2 also converges if the
        # gradient components are swapped.
        initial_parameters = {"b": 1.0, "a": 1.0}  # not in alphabetical order
        gradients: list[np.ndarray] = []
        optimizer = Minuit2(
            derivatives="gradient",
            minuit_modifier=lambda minuit: gradients.append(
                minuit.grad(np.array(minuit.values))
            ),
        )
        optimizer.optimize(estimator, initial_parameters)
        expected = estimator.gradient(initial_parameters)
        assert not np.isclose(expected["a"], expected["b"])
        np.testing.assert_allclose(gradients, [[expected["b"], expected["a"]]])

    def it_converges_with_scipy_if_parameters_are_not_sorted(estimator: ChiSquared):
        optimizer = ScipyMinimizer(derivatives="gradient")
        fit_result = optimizer.optimize(estimator, {"b": 1.0, "a": 1.0})
        assert fit_result.minimum_valid
        assert fit_result.parameter_values == pytest.approx(
            {"a": 3.0, "b": 0.5}, abs=1e-2
        )

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    @pytest.mark.parametrize("optimizer_type", [Minuit2, ScipyMinimizer])
    def it_optimizes_complex_parameters(
        backend: EstimatorBackend,
        optimizer_type: type[Minuit2 | ScipyMinimizer],
    ):
        x, z, a = sp.symbols("x z a")
        function = create_parametrized_function(
            sp.Abs(z * x + 1) ** 2 + a, parameters={z: 1 + 1j, a: 0.0}, backend=backend
        )
        domain = {"x": np.linspace(-1, 1, num=50)}
        observed_values = np.abs((2 + 0.5j) * domain["x"] + 1) ** 2 + 0.3
        estimator = ChiSquared(function, domain, observed_values, backend=backend)
        optimizer = optimizer_type(derivatives="gradient")
        fit_result = optimizer.optimize(estimator, {"z": 1 + 1j, "a": 0.0})
        assert fit_result.minimum_valid
        assert fit_result.parameter_values["z"] == pytest.approx(2 + 0.5j, abs=1e-2)
        assert fit_result.parameter_values["a"] == pytest.approx(0.3, abs=1e-2)
