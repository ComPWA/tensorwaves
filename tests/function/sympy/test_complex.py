# cspell:ignore errstate
from __future__ import annotations

import pickle  # ruff:ignore[suspicious-pickle-import]

import numpy as np
import pytest
import sympy as sp

from tensorwaves.function.sympy import create_function
from tensorwaves.function.sympy._complex import (
    ImaginaryPart,
    RealPart,
    split_complex_numbers,
)

from . import BACKENDS, create_breit_wigner

a, b, c, x, y, z = sp.symbols("a b c x y z")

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
    @pytest.mark.parametrize(
        "parameter", [1.5, 1.5 - 0.5j, np.full(3, 1.5), np.full(3, 1.5 - 0.5j)], ids=str
    )
    @pytest.mark.parametrize(
        "expression",
        EXPRESSIONS,
        ids=str,
    )
    def it_evaluates_the_same_without_optimization(
        backend: str, dtype: str, parameter: complex | np.ndarray, expression: sp.Expr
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


def describe_split_complex_numbers():
    def it_leaves_only_real_numbers_in_an_intensity():
        expression = sp.Abs(a * create_breit_wigner(x, b, c) + y * sp.I) ** 2
        assignments, result = split_complex_numbers(expression)
        assert not any(e.has(sp.I, sp.Abs) for _, e in assignments)
        assert not result.has(sp.I, sp.Abs)

    def it_multiplies_by_a_common_factor_once():
        expression = a * x + b * x + c * x
        assert split_complex_numbers(expression) == ([], x * (a + b + c))

    def it_combines_scalars_before_arrays():
        expression = a * b * x * y + sp.I * a * b * z
        assignments, _ = split_complex_numbers(expression, scalar_symbols={a, b})
        assert a * b in {value for _, value in assignments}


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
