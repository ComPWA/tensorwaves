from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from tensorwaves.function.sympy import create_function, prepare_caching
from tensorwaves.function.sympy._complex import split_complex_numbers

from . import BACKENDS

a, i, x, y, z0 = sp.symbols("a i x y z0")
EXPRESSIONS = {
    "repeated term": sp.Sum(sp.sin(i * x) + sp.sin(i * x) ** 2, (i, 1, 3)),
    "repeated sum": sp.Sum(i * x, (i, 1, 3)) + sp.cos(sp.Sum(i * x, (i, 1, 3))),
    "shared with outside": sp.sin(x * y) + sp.Sum(i * sp.sin(x * y), (i, 1, 3)),
    "name of a generated argument": sp.Sum(z0 * x, (z0, 1, 3)) * y,
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("expression", EXPRESSIONS.values(), ids=EXPRESSIONS)
def test_create_function(expression: sp.Expr, backend: str):
    data = {"x": np.array([0.5, 1.1, 2.3]), "y": np.array([0.7, 1.9, 3.1])}
    data = {k: v for k, v in data.items() if sp.Symbol(k) in expression.free_symbols}
    result = create_function(expression, backend)(data)
    expected = create_function(expression.doit(), "numpy", use_cse=False)(data)
    np.testing.assert_allclose(result, expected, rtol=1e-6)


@pytest.mark.parametrize("expression", EXPRESSIONS.values(), ids=EXPRESSIONS)
def test_prepare_caching(expression: sp.Expr):
    expression = a * expression + expression.subs(x, a * x)
    data = {"x": np.array([0.5, 1.1, 2.3]), "y": np.array([0.7, 1.9, 3.1])}
    top_expression, transformers = prepare_caching(expression, {a: 1.2}, {a})
    columns = {
        str(symbol): create_function(constant, "numpy")(data)
        for symbol, constant in transformers.items()
    }
    result = create_function(top_expression, "numpy")({**columns, "a": 1.2})
    expected = create_function(expression.doit(), "numpy", use_cse=False)
    np.testing.assert_allclose(result, expected({**data, "a": 1.2}), rtol=1e-12)


def test_split_complex_numbers():
    expression = EXPRESSIONS["repeated term"]
    assert split_complex_numbers(expression) == ([], expression)
