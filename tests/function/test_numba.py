# cspell:ignore ufuncs
from __future__ import annotations

from typing import NoReturn

import cloudpickle
import numpy as np
import pytest
import sympy as sp

from tensorwaves.function._backend import jit_compile
from tensorwaves.function._numba import compile_element_wise
from tensorwaves.function.sympy import create_function, create_parametrized_function


def _fail() -> NoReturn:
    pytest.fail("Expression was not compiled for scalars")


def describe_compile_element_wise():
    def it_accepts_more_arguments_than_numpy_ufuncs():
        symbols = sp.symbols("x:70")
        function = create_function(sp.Add(*symbols), backend="numba")
        data = {str(symbol): np.arange(5.0) for symbol in symbols}
        np.testing.assert_allclose(function(data), 70 * np.arange(5.0))

    @pytest.mark.parametrize(
        ("x_shape", "a_shape"),
        [
            ((), ()),
            ((0,), ()),
            ((1,), ()),
            ((7,), ()),
            ((7,), (1,)),
            ((7,), (3, 1)),
            ((7,), (2, 3, 1)),
            ((3,), (10, 1)),
            ((1,), (3, 1)),
            ((5, 4), ()),
            ((5, 1), (5, 4)),
            ((4,), (5, 4)),
        ],
    )
    def it_broadcasts_like_numpy(x_shape, a_shape):
        rng = np.random.default_rng(seed=0)
        x, a = rng.uniform(size=x_shape), rng.uniform(size=a_shape)
        function = compile_element_wise(lambda x, a: x + 2 * a, create_fallback=_fail)
        result = function(x, a)
        expected = x + 2 * a
        assert np.shape(result) == np.shape(expected)
        np.testing.assert_allclose(result, expected)

    def it_accepts_non_contiguous_and_read_only_arrays():
        x = np.arange(12.0).reshape(6, 2)
        x.flags.writeable = False
        function = compile_element_wise(lambda x: x + 1, create_fallback=_fail)
        np.testing.assert_allclose(function(x[:, 0]), x[:, 0] + 1)

    @pytest.mark.parametrize("dtype", ["complex64", "complex128", "float32", "float64"])
    @pytest.mark.parametrize("parameter", [1.5, 1 + 0.5j])
    def it_preserves_the_precision_of_numpy(dtype: str, parameter: complex):
        a, x = sp.symbols("a x")
        data = {"x": np.array([0.5, 1.0, 2.0], dtype)}
        expected, result = (
            create_parametrized_function(a * x**2 + 1, {a: parameter}, backend)(data)
            for backend in ["numpy", "numba"]
        )
        assert result.dtype == expected.dtype
        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def it_falls_back_to_numpy_if_the_function_uses_array_axes():
        def shift_energy(p):
            return p[:, 0] + 0.5

        function = compile_element_wise(
            shift_energy, create_fallback=lambda: shift_energy
        )
        p = np.arange(8.0).reshape(2, 4)
        np.testing.assert_allclose(function(p), [0.5, 4.5])

    def it_raises_without_fallback_if_numba_cannot_compile():
        from numba.core.errors import NumbaError

        function = compile_element_wise(lambda p: p[:, 0] + 0.5)
        with pytest.raises(NumbaError):
            function(np.ones((2, 4)))

    def it_raises_without_fallback_for_unsupported_data_types():
        function = compile_element_wise(lambda x: x)
        with pytest.raises(TypeError, match="cannot compile the function for scalars"):
            function(np.array(["a", "b"]))


def describe_jit_compile():
    def it_supports_reductions():
        x = np.array([1.0, 2.0, 5.0])
        function = jit_compile("numba")(lambda x: x / np.sum(x))
        np.testing.assert_allclose(function(x), x / 8)


def describe_create_function():
    @pytest.mark.parametrize("is_compiled", [False, True])
    def it_supports_cloudpickle(is_compiled: bool):
        """Downstream packages cache functions to disk with :mod:`!cloudpickle`."""
        a, x = sp.symbols("a x")
        function = create_parametrized_function(a * x**2, {a: 2.0}, backend="numba")
        data = {"x": np.array([1.0, 2.0])}
        if is_compiled:
            function(data)
        imported_function = cloudpickle.loads(cloudpickle.dumps(function))
        np.testing.assert_allclose(imported_function(data), [2.0, 8.0])

    @pytest.mark.parametrize("reduction", ["sum", "mean", "max"])
    @pytest.mark.parametrize("arguments", ["", ", axis=0"])
    def it_evaluates_reductions_over_all_events(reduction: str, arguments: str):
        class Reduction(sp.Expr):
            def _numpycode(self, printer, *_) -> str:
                printer.module_imports["numpy"].add(reduction)
                return f"{reduction}({printer._print(self.args[0])}{arguments})"

        x = sp.Symbol("x")
        data = {"x": np.array([1.0, 2.0, 5.0])}
        function = create_function(x / Reduction(x), backend="numba")
        expected = data["x"] / getattr(np, reduction)(data["x"])
        np.testing.assert_allclose(function(data), expected)

    @pytest.mark.parametrize("dtype", [complex, float])
    @pytest.mark.parametrize(
        "create_expression",
        [
            lambda x, y: x**-1 + x**-4 + x**3 + y**7.0 + x**0.5 + y**-0.5,
            lambda x, y: sp.Abs(x + sp.I * y) ** 2 + sp.Abs(x) ** 4,
            lambda x, y: 1 / (x + y) ** 2 / y**-3 * x,
            lambda x, y: sp.exp(sp.I * x) * sp.conjugate(y) + sp.re(x) + sp.im(y),
            lambda x, y: sp.sqrt(x) * sp.log(y) * sp.cos(x) / sp.sin(y),
        ],
    )
    def it_evaluates_like_numpy(create_expression, dtype: type):
        _assert_equal_to_numpy(create_expression, dtype)

    @pytest.mark.parametrize(
        "create_expression",
        [
            lambda x, y: sp.Piecewise((x, x < 1), (y**2, x < 2), (0, True)),
            lambda x, y: sp.Piecewise((sp.I * x, x < 1), (y, True)),
            lambda x, y: sp.Piecewise((x * y, x < 1)),
            lambda x, y: sp.Piecewise((x, (x < 1) & (y > 1)), (y, True)),
            lambda x, y: sp.Piecewise((x, (x < 1) | (y > 1)), (y, True)),
            lambda x, y: sp.Piecewise((x, ~((x < 1) & (y > 1))), (y, True)),
            lambda x, y: sp.Min(x, y, 1) + sp.Max(x, y, 1),
        ],
    )
    def it_evaluates_conditions_like_numpy(create_expression):
        _assert_equal_to_numpy(create_expression, float)

    @pytest.mark.parametrize("options", [{"use_jit": False}, {"max_complexity": 2}])
    def it_evaluates_like_numpy_with_options(options: dict):
        x, y = sp.symbols("x y")
        expression = sp.exp(x) * sp.sin(y) + sp.sqrt(x**2 + y**2)
        data = {"x": np.array([0.5, 1.0, 2.0]), "y": np.array([1.0, 2.0, 3.0])}
        result = create_function(expression, backend="numba", **options)(data)
        expected = create_function(expression, backend="numpy")(data)
        np.testing.assert_allclose(result, expected)

    def it_supports_constant_expressions():
        from tensorwaves.function.sympy import lambdify

        x = sp.Symbol("x")
        function = lambdify(sp.Integer(3), symbols=(x,), backend="numba")
        assert function(np.ones(4)) == 3

    def it_does_not_broadcast_against_unused_arguments():
        from tensorwaves.function.sympy import lambdify

        x, y = sp.symbols("x y")
        function = lambdify(2 * x, symbols=(x, y), backend="numba")
        assert function(1.5, np.ones(4)) == 3.0
        assert function(np.ones(3), np.ones(4)).shape == (3,)


def _assert_equal_to_numpy(create_expression, dtype: type) -> None:
    x, y = sp.symbols("x y")
    expression = create_expression(x, y)
    rng = np.random.default_rng(seed=0)
    data = {name: rng.uniform(0.1, 3, size=50).astype(dtype) for name in ["x", "y"]}
    if dtype is complex:
        data["x"] += 0.3j
    result = create_function(expression, backend="numba")(data)
    expected = create_function(expression, backend="numpy")(data)
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(result, expected)
