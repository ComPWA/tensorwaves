import operator
from textwrap import dedent

import numpy as np
import pytest
import sympy as sp

from tensorwaves.function import (
    ParametrizedBackendFunction,
    PositionalArgumentFunction,
    get_source_code,
)
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.interface import DataSample


def describe_ParametrizedBackendFunction():
    @pytest.fixture(scope="module")
    def function() -> ParametrizedBackendFunction:
        c_1, c_2, c_3, c_4 = sp.symbols("c_(1:5)")
        x = sp.Symbol("x")
        parameters = {
            c_1: 1 + 1j,
            c_2: -1 + 1j,
            c_3: 1 - 1j,
            c_4: -1 - 1j,
        }
        expression = (
            c_1 * sp.sqrt(x) / x
            + c_2 * sp.exp(-sp.Rational(1, 2) * ((x - 2) / sp.Rational(1, 2)) ** 2)
            + c_3 * (x**2 - 3 * x)
            + c_4
        )
        expression = sp.simplify(sp.conjugate(expression) * expression)
        return create_parametrized_function(expression, parameters, backend="numpy")

    def it_orders_data_arguments_before_parameters(
        function: ParametrizedBackendFunction,
    ):
        assert function.argument_order == ("x", "c_1", "c_2", "c_3", "c_4")

    def it_exposes_the_lambdified_function(function: ParametrizedBackendFunction):
        assert callable(function.function)

    def it_exposes_the_computational_backend(function: ParametrizedBackendFunction):
        assert function.backend == "numpy"
        assert function.with_parameters({}).backend == "numpy"

    @pytest.mark.parametrize(
        ("test_data", "expected_results"),
        [
            (
                {"x": np.array([0.5, 1.0, 1.5, 2.0, 2.5])},
                [3.52394, 9.11931, 16.3869, 18.1716, 7.16359],
            ),
        ],
    )
    def it_evaluates_a_data_sample(
        function,
        test_data: DataSample,
        expected_results: np.ndarray,
    ):
        results = function(test_data)
        np.testing.assert_array_almost_equal(results, expected_results, decimal=4)

    @pytest.mark.parametrize(
        "backend", ["jax", "numba", "numpy", "tensorflow", "torch"]
    )
    def it_broadcasts_scalar_values_in_the_input(backend: str):
        pytest.importorskip(backend)
        a, x, y = sp.symbols("a x y")
        function = create_parametrized_function(
            a * x + y, parameters={a: 2.0}, backend=backend
        )
        output = function({"x": np.array([1.0, 2.0, 3.0]), "y": 1.0})
        np.testing.assert_allclose(output, [3.0, 5.0, 7.0])

    def it_evaluates_pure_calls_with_additional_parameters():
        initial_parameter_values = {"a": 1.0, "b": 2.0}
        func = ParametrizedBackendFunction(
            lambda a, b, x: a * x + b,
            argument_order=("a", "b", "x"),
            parameters=initial_parameter_values,
        )
        data: DataSample = {"x": np.array([0.0, 1.0, 2.0])}
        np.testing.assert_array_equal(func(data), [2.0, 3.0, 4.0])
        np.testing.assert_array_equal(func(data, {"a": -1.0}), [2.0, 1.0, 0.0])
        with pytest.raises(
            ValueError,
            match=r"^Parameters {'c'} do not exist in function arguments\.",
        ):
            func(data, {"a": 2.0, "c": 1.0})
        assert func.parameters == initial_parameter_values
        np.testing.assert_array_equal(func(data), [2.0, 3.0, 4.0])

    def it_creates_a_new_function_with_updated_default_parameters():
        initial_parameter_values = {"a": 1.0, "b": 2.0}
        func = ParametrizedBackendFunction(
            lambda a, b, x: a * x + b,
            argument_order=("a", "b", "x"),
            parameters=initial_parameter_values,
        )
        new_func = func.with_parameters({"a": 2.0})
        assert new_func is not func
        assert new_func.parameters == {"a": 2.0, "b": 2.0}
        assert new_func.function is func.function
        assert func.backend is None
        assert func.parameters == initial_parameter_values
        data: DataSample = {"x": np.array([0.0, 1.0, 2.0])}
        np.testing.assert_array_equal(new_func(data), [2.0, 4.0, 6.0])
        with pytest.raises(
            ValueError,
            match=r"^Parameters {'c'} do not exist in function arguments\.",
        ):
            func.with_parameters({"c": 1.0})

    def it_rejects_symbolic_parameter_names():
        a, x = sp.symbols("a x")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="numpy")
        with pytest.raises(TypeError, match=r"got a \(Symbol\)"):
            function({"x": np.ones(3)}, {a: 2.0})
        with pytest.raises(TypeError, match=r"got a \(Symbol\)"):
            function.with_parameters({a: 2.0})


def describe_PositionalArgumentFunction():
    def it_requires_unique_argument_names():
        with pytest.raises(
            ValueError, match=r"^There are duplicate argument names: \['b'\]$"
        ):
            PositionalArgumentFunction(
                function=lambda a, b, c: a + b + c,
                argument_order=("a", "b", "b"),
            )

    def it_maps_the_data_sample_onto_the_positional_arguments():
        function = PositionalArgumentFunction(
            function=lambda a, b, x, y: a * x**2 + b * y**2,
            argument_order=("a", "b", "x", "y"),
        )
        assert callable(function.function)
        data: DataSample = {
            "a": np.array([1, 0, +1, 1]),
            "b": np.array([1, 0, -1, 1]),
            "x": np.array([1, 1, +4, 2]),
            "y": np.array([1, 1, -4, 3]),
        }
        output = function(data)
        assert pytest.approx(output) == [2, 0, 0, 4 + 9]

    def it_broadcasts_scalar_values_in_the_input():
        function = PositionalArgumentFunction(
            function=operator.mul,
            argument_order=("a", "x"),
        )
        output = function({"a": 2.0, "x": np.array([1.0, 2.0, 3.0])})
        np.testing.assert_array_equal(output, [2.0, 4.0, 6.0])

    def it_accepts_a_function_with_variadic_arguments():
        function = PositionalArgumentFunction(
            function=lambda *args: args[0] + args[1],
            argument_order=("a", "b"),
        )
        assert callable(function.function)
        data: DataSample = {
            "a": np.array([1, 2, 3]),
            "b": np.array([1, 2, 3]),
        }
        output = function(data)
        assert pytest.approx(output) == [2, 4, 6]


def describe_get_source_code():
    def it_returns_the_source_of_the_wrapped_function():
        def inline_function(a, x):  # ruff:ignore[reimplemented-operator]
            return a * x

        function = PositionalArgumentFunction(
            function=inline_function,
            argument_order=("a", "x"),
        )
        src = get_source_code(function)
        expected_src = """
            def inline_function(a, x):  # ruff:ignore[reimplemented-operator]
                return a * x
        """
        assert dedent(src).strip() == dedent(expected_src).strip()
