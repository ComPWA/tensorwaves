# cspell:ignore errstate
from __future__ import annotations

import pickle  # ruff:ignore[suspicious-pickle-import]

import numpy as np
import pytest
import sympy as sp

from tensorwaves.function.sympy import (
    create_function,
    create_parametrized_function,
    prepare_caching,
)
from tensorwaves.function.sympy._optimize import (
    ImaginaryPart,
    RealPart,
    normalize_signs,
    separate_constants,
    split_complex_numbers,
)

BACKENDS = ["jax", "numba", "numpy", "tensorflow", "torch"]
a, b, c, x, y, z = sp.symbols("a b c x y z")


def create_breit_wigner(s: sp.Expr, mass: sp.Expr, width: sp.Expr) -> sp.Expr:
    return mass * width / (mass**2 - s - sp.I * mass * width * sp.sqrt(s))


EXPRESSIONS = [
    sp.Abs(a * create_breit_wigner(y, b, c) + x) ** 2,
    sp.Abs(a * x + sp.I * y),
    (a + sp.I * x) ** 5 + (y + sp.I * x) ** -3,
    sp.conjugate(a * x) * sp.re(x + sp.I * y) - sp.im(a * x * sp.I),
    sp.exp(sp.I * a * y) * x,
    sp.sqrt(x + sp.I * y) * a + sp.sin(a * x + sp.I),
    sp.sqrt(-y) + a * sp.I,
    sp.Piecewise((x + sp.I * y, y > 1), (a * y, True)),
    (x * sp.I) * (a + sp.I * y) / (x - y * sp.I) ** 2,
    a * b * x + sp.I * sp.cos(y),
    a * sp.sign(x + sp.I * y) + sp.sign(y),
    a * sp.Mod(y, 2) + sp.I * x,
]


def describe_create_function():
    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("dtype", ["complex128", "float64"])
    @pytest.mark.parametrize("parameter", [1.5, 1.5 - 0.5j])
    @pytest.mark.parametrize(
        "expression",
        EXPRESSIONS,
        ids=str,
    )
    def it_evaluates_the_same_without_optimization(
        backend: str, dtype: str, parameter: complex, expression: sp.Expr
    ):
        columns = {
            "x": np.array([0.5, 1.1, 2.3], dtype) * (1 + 0.2j if "c" in dtype else 1),
            "y": np.array([0.7, 1.9, 3.1]),
        }
        values = {**columns, "a": parameter, "b": 1.2, "c": 0.3}
        optimized = create_function(expression, backend)
        plain = create_function(expression, "numpy", use_cse=False)
        with np.errstate(invalid="ignore"):
            expected = plain(values)
        np.testing.assert_allclose(optimized(values), expected, rtol=1e-12, atol=1e-14)


def describe_normalize_signs():
    @pytest.mark.parametrize(
        ("left", "right"),
        [
            (sp.sin(x - y), sp.sin(y - x)),
            ((x - y) ** 2, (y - x) ** 2),
            (1 / (x - y) ** 3, -1 / (y - x) ** 3),
            ((x - y) * (a - b), (y - x) * (b - a)),
            (sp.sqrt((x - y) * (a - b)), sp.sqrt((y - x) * (b - a))),
        ],
    )
    def it_writes_equal_expressions_in_the_same_way(left: sp.Expr, right: sp.Expr):
        if left.func is not sp.sin:
            assert normalize_signs(left) == normalize_signs(right)
        assert normalize_signs(left).equals(left)
        assert normalize_signs(right).equals(right)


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

    def it_caches_a_shared_complex_factor_separately():
        line_shape = 1 / (x - 1 - sp.I * y)
        expression = sum(
            sp.Abs(a * line_shape * angle + b) ** 2
            for angle in [sp.cos(z), sp.sin(z), sp.exp(z)]
        )
        _, constants = separate_constants(expression, {a, b})  # ty:ignore[invalid-argument-type]
        assert len(constants) == 5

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


def describe_split_complex_numbers():
    @pytest.mark.parametrize(
        "scalar_symbols", [(), (a, b, c)], ids=["arrays", "scalars"]
    )
    @pytest.mark.parametrize("complex_symbols", [(), (a,), (a, x)], ids=str)
    @pytest.mark.parametrize("expression", EXPRESSIONS, ids=str)
    def it_does_not_change_the_result(
        expression: sp.Expr,
        complex_symbols: tuple[sp.Symbol, ...],
        scalar_symbols: tuple[sp.Symbol, ...],
    ):
        values = {
            "a": 1.5 - 0.5j if a in complex_symbols else 1.5,
            "b": 1.2,
            "c": 0.3,
            "x": np.array([0.5, 1.1, 2.3]) * (1 + 0.2j if x in complex_symbols else 1),
            "y": np.array([0.7, 1.9, 3.1]),
        }
        assignments, result = split_complex_numbers(
            expression, complex_symbols, scalar_symbols
        )

        def evaluate(expr: sp.Expr) -> np.ndarray:
            with np.errstate(invalid="ignore"):
                return create_function(expr, "numpy", use_cse=False)(values)

        expected = evaluate(expression)
        for symbol, definition in assignments:
            values[str(symbol)] = evaluate(definition)
        np.testing.assert_allclose(evaluate(result), expected, rtol=1e-12, atol=1e-14)

    def it_leaves_only_real_numbers_in_an_intensity():
        expression = sp.Abs(a * create_breit_wigner(x, b, c) + y * sp.I) ** 2
        assignments, result = split_complex_numbers(expression)
        assert not any(e.has(sp.I, sp.Abs) for _, e in assignments)
        assert not result.has(sp.I, sp.Abs)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("use_cse", [False, True])
@pytest.mark.parametrize("part", [RealPart, ImaginaryPart])
def test_unevaluated_parts(part: type[sp.Expr], use_cse: bool, backend: str):
    x, y, z = sp.symbols("x y z", real=True)
    argument = 1 / (x + sp.I * y) ** 2
    expression = part(argument)
    for rebuilt in (
        pickle.loads(pickle.dumps(expression)),  # ruff:ignore[suspicious-pickle-usage]
        expression.doit(),
        expression.xreplace({x: z}).xreplace({z: x}),
    ):
        assert rebuilt == expression
        assert rebuilt.args == (argument,)
    function = create_function(expression, backend=backend, use_cse=use_cse)
    data = {"x": np.array([0.5, 1.5, -2.0]), "y": np.array([1.0, -0.3, 0.7])}
    expected = 1 / (data["x"] + 1j * data["y"]) ** 2
    expected = expected.real if part is RealPart else expected.imag
    np.testing.assert_allclose(np.asarray(function(data)), expected, rtol=1e-6)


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
