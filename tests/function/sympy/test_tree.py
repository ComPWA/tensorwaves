from __future__ import annotations

import pytest
import sympy as sp

from tensorwaves.function.sympy._tree import normalize_signs

a, b, x, y = sp.symbols("a b x y")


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
