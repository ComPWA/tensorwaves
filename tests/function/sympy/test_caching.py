import random
from typing import Any

import numpy as np
import pytest
import sympy as sp

from tensorwaves.function.sympy import (
    create_function,
    create_parametrized_function,
    prepare_caching,
)
from tensorwaves.function.sympy._caching import separate_constants

from . import BACKENDS, create_breit_wigner

a, b, c, x, y, z = sp.symbols("a b c x y z")


def describe_separate_constants():
    def it_caches_a_product_of_constants_as_one_column():
        expression = a * x * y * sp.sin(z) + b * y
        top_expression, constants = separate_constants(expression, {a, b})
        assert len(constants) == 1
        assert top_expression.count_ops() < expression.count_ops()

    def it_needs_one_column_for_constants_that_differ_by_a_factor():
        expression = sp.exp(a * (x - y)) + sp.sin(3 * a * (y - x)) * b
        _, constants = separate_constants(expression, {a, b})
        assert list(constants.values()) in ([x - y], [y - x])

    def it_caches_a_number_that_always_multiplies_the_same_constant():
        expression = 3 * a * sp.sin(x) + 2 * b * sp.cos(x) + sp.exp(5 * a * sp.cos(x))
        top_expression, constants = separate_constants(expression, {a, b})
        symbols = {constant: symbol for symbol, constant in constants.items()}
        assert set(symbols) == {3 * sp.sin(x), sp.cos(x)}
        f_sin, f_cos = symbols[3 * sp.sin(x)], symbols[sp.cos(x)]
        assert top_expression == a * f_sin + 2 * b * f_cos + sp.exp(5 * a * f_cos)

    def it_caches_a_shared_complex_factor_separately():
        line_shape = 1 / (x - 1 - sp.I * y)
        expression = sum(
            sp.Abs(a * line_shape * angle + b) ** 2
            for angle in [sp.cos(z), sp.sin(z), sp.exp(z)]
        )
        _, constants = separate_constants(expression, {a, b})  # ty:ignore[invalid-argument-type]
        assert len(constants) == 5

    @pytest.mark.parametrize("function", [sp.Abs, sp.arg, sp.im, sp.re])
    def it_caches_a_real_function_of_a_complex_constant_as_one_column(
        function: type[sp.Function],
    ):
        constant = function(sp.sin(x + sp.I * y))
        top_expression, constants = separate_constants(a * constant + b, {a, b})
        assert list(constants.values()) == [constant]
        assert not top_expression.has(sp.I)

    def it_does_not_multiply_a_shared_sum_by_each_constant():
        parameters = sp.symbols("p:9")
        shared_sum = sum(p * sp.cos(i * x) for i, p in enumerate(parameters, 1))
        expression = sum(sp.Abs(1 + sp.sin(i * y) * shared_sum) for i in range(1, 5))
        _, constants = separate_constants(expression, parameters)  # ty:ignore[invalid-argument-type]
        assert len(constants) == len(parameters) + 4

    def it_keeps_free_symbols_in_functions_of_several_arguments():
        expression = sp.atan2(a, x + y)
        top_expression, constants = separate_constants(expression, {a})
        ((symbol, constant),) = constants.items()
        assert constant == x + y
        assert top_expression == sp.atan2(a, symbol)

    @pytest.mark.parametrize("name", ["f0", "f0_re", "f0_im"])
    def it_does_not_reuse_names_of_existing_symbols(name: str):
        existing = sp.Symbol(name, real=True)
        expression = a * sp.exp(sp.I * x) + b * existing
        _, constants = separate_constants(expression, {a, b})
        assert {str(symbol) for symbol in constants} == {"f1_re", "f1_im"}

    def it_does_not_separate_expressions_with_bound_symbols():
        i = sp.Symbol("i")
        free_sum = sp.Sum(a * x * i, (i, 1, 3))
        constant_sum = sp.Sum(sp.sin(x * i), (i, 1, 3))
        integral = sp.Integral(a * sp.sin(x * y), (y, 0, 1))
        expression = free_sum + b * constant_sum + integral
        top_expression, constants = separate_constants(expression, {a, b})
        ((symbol, constant),) = constants.items()
        assert constant == constant_sum
        assert top_expression == free_sum + b * symbol + integral

    def it_does_not_rename_bound_symbols():
        f0 = sp.Symbol("f0")
        free_sum = sp.Sum(a * f0, (f0, 1, 3))
        top_expression, constants = separate_constants(
            free_sum + b * sp.exp(sp.I * x), {a, b}
        )
        assert {str(symbol) for symbol in constants} == {"f1_re", "f1_im"}
        assert free_sum in top_expression.args

    def it_distinguishes_bound_symbols_from_free_symbols():
        constant = sp.Sum(sp.sin(a * x), (a, 1, 3))
        _, constants = separate_constants(a * constant, {a})
        assert list(constants.values()) == [constant]

    @pytest.mark.parametrize(
        "expression",
        [
            sp.Piecewise((x * y, y > 1), (a * y, True)),
            sp.Piecewise((a * x, x * y > 1), (sp.I * y, True)),
            sp.Piecewise((x * y, (y > 1) & (x < 2)), (a * y, x + y > a), (x, True)),
        ],
        ids=str,
    )
    def it_supports_conditions(expression: sp.Expr):
        parameters = {a: 1.2}
        data = {"x": np.array([0.5, 1.1, 2.3]), "y": np.array([0.7, 1.9, 3.1])}
        top_expression, transformers = prepare_caching(expression, parameters, {a})
        columns = {
            str(symbol): create_function(constant, "numpy")(data)
            for symbol, constant in transformers.items()
        }
        result = create_function(top_expression, "numpy")({**columns, "a": 1.2})
        expected = create_function(expression, "numpy", use_cse=False)
        np.testing.assert_allclose(result, expected({**data, "a": 1.2}), rtol=1e-12)

    @pytest.mark.parametrize("free", [{a}, {a, b}, {a, b, c}])
    @pytest.mark.parametrize("backend", BACKENDS)
    def it_does_not_change_the_result(backend: str, free: set):
        amplitude = a * create_breit_wigner(x, b, c) * (sp.cos(y) - y) + sp.I * z * a
        amplitude += (c * z + a * (y - x)) * (x - y) * create_breit_wigner(y, b, c)
        expression = sp.Abs(amplitude) ** 2 + sp.Abs(amplitude.subs(y, y + 1)) ** 2
        parameters = {a: 1.2, b: 0.8, c: 0.1}
        data = {k: np.linspace(0.3, i + 2, 5) for i, k in enumerate("xyz")}
        cached_expression, transformers = prepare_caching(expression, parameters, free)
        columns = {
            str(symbol): create_function(constant, backend)(data)
            for symbol, constant in transformers.items()
        }
        values = {str(k): v for k, v in parameters.items()}
        result = create_function(cached_expression, backend)({**columns, **values})
        expected = create_function(expression, "numpy", use_cse=False)
        np.testing.assert_allclose(result, expected({**data, **values}), rtol=1e-12)

    @pytest.mark.parametrize("seed", range(50))
    def it_does_not_change_the_value_of_random_expressions(seed: int):
        rng = random.Random(seed)  # ruff:ignore[suspicious-non-cryptographic-random-usage]
        shared = [_create_random_expression(rng, depth=2) for _ in range(3)]
        expression = sum(
            rng.choice(shared) * _create_random_expression(rng, depth=3)
            for _ in range(4)
        )
        values = {"a": 1.2 - 0.3j, "b": 0.8, "c": 0.1}
        values |= {"x": 0.7, "y": 1.9, "z": -0.4}
        top_expression, constants = separate_constants(
            expression,
            free_symbols={a, b},
            complex_symbols={a},
        )
        assert all({a, b}.isdisjoint(k.free_symbols) for k in constants.values())
        columns = {str(k): _evaluate(v, values) for k, v in constants.items()}
        result = _evaluate(top_expression, {**values, **columns})
        expected = _evaluate(expression, values)
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-11)


def _create_random_expression(rng: random.Random, depth: int) -> sp.Expr:
    if depth == 0:
        return rng.choice([a, b, c, x, y, z, sp.I, sp.Integer(-2), sp.Rational(1, 3)])
    args = [_create_random_expression(rng, depth - 1) for _ in range(3)]
    create = rng.choice([
        sp.Add,
        sp.Add,
        sp.Mul,
        sp.Mul,
        lambda *args: sp.sin(args[0] / 5),
        lambda *args: sp.Abs(args[0] - args[1]) ** 2,
        lambda *args: args[0] / (sp.Abs(args[1]) + 1),
        lambda *args: sp.conjugate(args[0]) * args[1],
    ])
    return create(*args)


def _evaluate(expression: sp.Expr, values: dict[str, Any]) -> np.ndarray:
    return create_function(expression, "numpy", use_cse=False)(values)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("use_caching", [False, True])
def test_complex_values_for_symbols_that_are_declared_real(
    use_caching: bool, backend: str
):
    h = sp.Symbol("h")
    s, m = sp.symbols("s m", nonnegative=True)
    x = sp.Symbol("x", real=True)
    line_shape = 1 / (m**2 - s - sp.I * m * sp.sqrt(s))
    expression = sp.Abs(m * h * line_shape * sp.sin(x) + m * line_shape * x) ** 2
    parameters = {h: 0.3 - 0.4j, m: 1.2 + 0.1j}
    data = {
        "s": np.array([0.5, 1.5]) + 0.2j,
        "x": np.array([0.1, 0.7]) - 0.3j,
    }
    h_, m_, s_, x_ = parameters[h], parameters[m], data["s"], data["x"]
    amplitude = m_ * (h_ * np.sin(x_) + x_) / (m_**2 - s_ - 1j * m_ * np.sqrt(s_))
    top_expression = expression
    if use_caching:
        top_expression, transformers = prepare_caching(expression, parameters, {h})
        data = {
            str(symbol): create_function(definition, backend="numpy")(data)
            for symbol, definition in transformers.items()
        }
        del parameters[m]
    function = create_parametrized_function(top_expression, parameters, backend)
    result = np.asarray(function(data))
    assert result.dtype.kind == "f"
    np.testing.assert_allclose(result, np.abs(amplitude) ** 2, rtol=1e-6)
