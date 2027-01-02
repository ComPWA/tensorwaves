from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import sympy as sp

from tensorwaves.function.sympy import (
    create_function,
    fast_lambdify,
    prepare_caching,
    split_expression,
)
from tensorwaves.function.sympy._caching import _estimate_cost

if TYPE_CHECKING:
    from collections.abc import Callable

a, b, c, d, x, y, z = cast("list[sp.Symbol]", sp.symbols("a b c d x y z"))


def create_expression(a, x, y, z) -> sp.Expr:
    return a * (x**z + 2 * y)


def describe_create_function():
    @pytest.mark.parametrize("backend", ["jax", "math", "numpy", "tensorflow", "torch"])
    def it_orders_the_arguments_as_the_symbols_appear(backend: str):
        expression = create_expression(a, x, y, z)
        function = create_function(expression, backend)
        assert callable(function.function)
        assert function.argument_order == ("a", "x", "y", "z")

    @pytest.mark.parametrize("backend", ["jax", "math", "numpy", "tensorflow", "torch"])
    def it_names_indexed_symbols_by_their_index(backend: str):
        a = sp.IndexedBase("A")
        expr = a[0] ** 2 + a[1] ** 2
        func = create_function(expr, backend=backend)
        assert func.argument_order == ("A[0]", "A[1]")

    @pytest.mark.parametrize("backend", ["jax", "math", "numpy", "tensorflow", "torch"])
    def it_names_matrix_symbols_by_their_element(backend: str):
        M = sp.MatrixSymbol("M", 2, 2)  # ruff:ignore[non-lowercase-variable-in-function]
        expr = M[0, 0] ** 2 + M[1, 1] ** 2
        func = create_function(expr, backend=backend)
        assert func.argument_order == ("M[0, 0]", "M[1, 1]")

    @pytest.mark.parametrize("factor", [1, sp.I])
    @pytest.mark.parametrize(
        "backend", ["jax", "numba", "numpy", "tensorflow", "torch"]
    )
    def it_accepts_equal_conditions_in_several_piecewise_functions(
        backend: str, factor: sp.Expr
    ):
        piecewise1 = sp.Piecewise((x, x > 1), (y, True))
        piecewise2 = sp.Piecewise((y**2, x > 1), (x**2, True))
        function = create_function(piecewise1 + factor * piecewise2, backend)
        data = {"x": np.array([0.5, 2.0]), "y": np.array([3.0, 4.0])}
        expected = np.array([3.0, 2.0]) + complex(factor) * np.array([0.25, 16.0])
        assert pytest.approx(np.asarray(function(data))) == expected

    @pytest.mark.parametrize(
        "real_expression",
        [
            sp.arg(z),
            sp.Piecewise((x, x > 1), (y, True)),
            sp.Piecewise((sp.re(z), sp.im(z) > 0), (y, True)),
        ],
    )
    @pytest.mark.parametrize(
        "backend", ["jax", "numba", "numpy", "tensorflow", "torch"]
    )
    def it_recognizes_real_arguments_in_a_complex_expression(
        backend: str, real_expression: sp.Expr
    ):
        expression = sp.atan2(real_expression, y) + real_expression + z
        data = {
            "x": np.array([0.5, 2.0]),
            "y": np.array([3.0, 4.0]),
            "z": np.array([1 - 2j, -3 + 1j]),
        }
        function = create_function(expression, backend)
        expected = [
            complex(expression.subs({x: x_, y: y_, z: z_}))
            for x_, y_, z_ in zip(data["x"], data["y"], data["z"], strict=True)
        ]
        inputs = {name: data[name] for name in function.argument_order}
        assert pytest.approx(np.asarray(function(inputs))) == expected


def describe_fast_lambdify():
    @pytest.mark.parametrize("backend", ["jax", "math", "numpy", "tensorflow", "torch"])
    @pytest.mark.parametrize("max_complexity", [0, 1, 2, 3, 4, 5])
    @pytest.mark.parametrize("use_cse", [False, True])
    @pytest.mark.parametrize("use_jit", [False, True, None])
    def it_evaluates_the_same_as_the_original_expression(
        backend: str, max_complexity: int, use_cse: bool, use_jit: bool | None
    ):
        def call_fast_lambdify() -> Callable:
            return fast_lambdify(
                expression=create_expression(a, x, y, z),
                symbols=(a, x, y, z),
                backend=backend,
                use_cse=use_cse,
                use_jit=use_jit,
                max_complexity=max_complexity,
            )

        if use_jit and backend not in {"jax", "numba", "tensorflow", "torch"}:
            with pytest.warns(
                UserWarning,
                match=f"Backend {backend} does not yet() support JIT compilation",
            ):
                function = call_fast_lambdify()
        else:
            function = call_fast_lambdify()

        func_repr = str(function)
        if 0 < max_complexity <= 4:
            repr_start = "<function fast_lambdify.<locals>"
        else:
            # cspell:ignore lambdifygenerated
            repr_start = "<function _lambdifygenerated"
            if use_cse and (backend != "tensorflow" or use_jit is False):
                repr_start = (
                    "<tensorwaves.function.sympy._specialize.SpecializedFunction"
                )
        if backend == "jax" and use_jit is not False:
            repr_start = "<PjitFunction of " + repr_start
            # cspell:ignore Pjit
        assert func_repr.startswith(repr_start)

        data = (
            4,
            np.array([1, 2]),
            np.array([1, np.e]),
            np.array([1, 2]),
        )
        output = function(*data)
        expected = create_expression(*data)
        assert pytest.approx(output) == expected


def describe_prepare_caching():
    def it_moves_the_constant_sub_expressions_into_the_transformer():
        cache_expression, transformer_expressions = prepare_caching(
            expression=a * x + b * (c * x**2 + d * y**2),
            parameters={a: -2.5, b: 1, c: 0.0, d: 3.7},
            free_parameters={a, d},
        )
        f0 = sp.Symbol("f0")
        assert cache_expression == a * x + d * f0
        assert transformer_expressions == {x: x, f0: y**2}

    def it_passes_on_only_the_variables_that_the_cache_expression_needs():
        cache_expression, transformer_expressions = prepare_caching(
            expression=a * sp.exp(y) + d * sp.sin(z),
            parameters={a: 1.0, d: 1.0},
            free_parameters={a, d},
        )
        f0, f1 = sp.symbols("f0 f1")
        assert cache_expression == a * f0 + d * f1
        assert transformer_expressions == {f0: sp.exp(y), f1: sp.sin(z)}

    def it_passes_on_variables_that_also_appear_in_each_sub_expression():
        cache_expression, transformer_expressions = prepare_caching(
            expression=a * x + sp.exp(y) * sp.sin(x * y),
            parameters={a: 1.0},
            free_parameters={a},
        )
        f0 = sp.Symbol("f0")
        assert cache_expression == a * x + f0
        assert transformer_expressions == {x: x, f0: sp.exp(y) * sp.sin(x * y)}

    def it_names_matrix_symbols_by_their_element():
        M = sp.MatrixSymbol("M", 2, 2)  # ruff:ignore[non-lowercase-variable-in-function]
        cache_expression, transformer_expressions = prepare_caching(
            expression=a * M[0, 0] + sp.exp(M[1, 1]),
            parameters={a: 1.0},
            free_parameters={a},
        )
        f0 = sp.Symbol("f0")
        m00, m11 = sp.Symbol("M[0, 0]"), sp.Symbol("M[1, 1]")
        assert cache_expression == a * m00 + f0
        assert transformer_expressions == {m00: m00, f0: sp.exp(m11)}


def describe_estimate_cost():
    def it_does_not_depend_on_the_order_of_the_symbols():
        expression = a * b + a + b * x
        assert _estimate_cost(expression, [a, b]) == _estimate_cost(expression, [b, a])


def describe_split_expression():
    def it_splits_off_sub_expressions_within_the_complexity_range():
        expression = create_expression(a, x, y, z)

        assert expression.args[0] is a
        assert len(expression.args[1].args) == 2
        sub_expr, _ = expression.args[1].args
        assert sub_expr == x**z
        n_nodes = sp.count_ops(sub_expr)
        assert n_nodes == 1

        top_expr, sub_expressions = split_expression(
            expression,
            min_complexity=n_nodes,
            max_complexity=n_nodes,
        )
        assert top_expr.free_symbols == set(sub_expressions)
        assert expression == top_expr.xreplace(sub_expressions)

        free_symbols = cast("set[sp.Symbol]", top_expr.free_symbols)
        sub_symbols = sorted(free_symbols, key=str)
        assert len(sub_symbols) == 3
        f0, f1, f2 = tuple(sub_symbols)
        assert f0 is a
        assert sub_expressions[f0] == a
        assert sub_expressions[f1] == x**z
        assert sub_expressions[f2] == 2 * y

    def it_substitutes_equal_sub_expressions_by_one_symbol():
        expression = sp.sin(x * y + x**2) + z * sp.cos(x * y + x**2)
        top_expression, sub_expressions = split_expression(expression, max_complexity=3)
        f0 = sp.Symbol("f0")
        assert top_expression == sp.sin(f0) + z * sp.cos(f0)
        assert sub_expressions == {f0: x * y + x**2, z: z}

    def it_does_not_reuse_names_of_existing_symbols():
        f0, f1 = sp.symbols("f0 f1")
        top_expression, sub_expressions = split_expression(
            f0 * sp.sin(x * y), max_complexity=1
        )
        assert top_expression == f0 * sp.sin(f1)
        assert sub_expressions == {f0: f0, f1: x * y}

    @pytest.mark.parametrize("max_complexity", [1, 2, 3, 5])
    def it_does_not_split_expressions_with_bound_symbols(max_complexity: int):
        i = sp.Symbol("i")
        expression = x + sp.Sum(sp.sin(i * x) * y + i, (i, 1, 3))
        function = create_function(expression, "numpy", max_complexity=max_complexity)
        data = {"x": np.array([0.5, 1.0]), "y": np.array([0.3, 2.0])}
        expected = data["x"] + sum(
            np.sin(i * data["x"]) * data["y"] + i for i in range(1, 4)
        )
        np.testing.assert_allclose(function(data), expected)
