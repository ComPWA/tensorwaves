"""Traverse expression trees and rewrite them into cheaper, equal expressions.

Large expressions contain many equal nodes. The functions in this module visit these
only once.
"""

# cspell:ignore boolalg coeff
from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import TYPE_CHECKING

import sympy as sp
from sympy.logic.boolalg import Boolean

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence


def replace_symbols(
    expression: sp.Basic, replacements: Mapping[sp.Basic, sp.Basic]
) -> sp.Basic:
    """Like `~sympy.core.basic.Basic.xreplace`, but visit equal nodes only once.

    >>> x, y = sp.symbols("x y")
    >>> replace_symbols((x + 1) ** 2 + sp.sin(x + 1), {x: y})
    (y + 1)**2 + sin(y + 1)
    """
    results: dict[sp.Basic, sp.Basic] = dict(replacements)

    def visit(node: sp.Basic) -> sp.Basic:
        if node in results:
            return results[node]
        if type(node)._xreplace is not sp.Basic._xreplace:  # ruff:ignore[private-member-access]
            result = node.xreplace(replacements)
        else:
            result = visit_arguments(node, visit)
        results[node] = result
        return result

    return visit(expression)


def visit_arguments(node: sp.Basic, visit: Callable[[sp.Basic], sp.Basic]) -> sp.Basic:
    """Apply a function to each argument and only rebuild the node if one changes."""
    args = [visit(arg) if isinstance(arg, sp.Basic) else arg for arg in node.args]
    is_unchanged = all(new is old for new, old in zip(args, node.args, strict=True))
    return node if is_unchanged else rebuild_node(node, args)


def transform_nodes(
    expression: sp.Basic, transform: Callable[[sp.Basic], sp.Basic]
) -> sp.Basic:
    """Apply a function to each node with arguments, from the innermost ones outwards.

    Equal nodes are visited only once.

    >>> x, y = sp.symbols("x y")
    >>> transform_nodes(
    ...     sp.sin(x + y) + x * y,
    ...     lambda node: sp.Mul(*node.args) if node.is_Add else node,
    ... )
    x*y*sin(x*y)
    """
    known: dict[sp.Basic, sp.Basic] = {}

    def visit(node: sp.Basic) -> sp.Basic:
        if not node.args:
            return node
        if node not in known:
            known[node] = transform(visit_arguments(node, visit))
        return known[node]

    return visit(expression)


def rebuild_node(node: sp.Basic, args: Sequence[sp.Basic]) -> sp.Basic:
    """Create a node with other arguments, but do not evaluate `~.Abs`.

    See `AbsoluteValue` for the reason. Evaluation is also slow for large arguments.
    """
    if isinstance(node, sp.Abs):
        return sp.Abs(*args, evaluate=False)
    return node.func(*args)


def find_free_symbols(expression: sp.Basic) -> set[sp.Basic]:
    """Like `~sympy.core.basic.Basic.free_symbols`, but visit equal nodes only once.

    >>> x, y = sp.symbols("x y")
    >>> find_free_symbols(sp.Sum(x * y, (x, 0, 2)))
    {y}
    """
    symbols: set[sp.Basic] = set()
    visited: set[sp.Basic] = set()
    remaining = [expression]
    while remaining:
        node = remaining.pop()
        if node in visited:
            continue
        visited.add(node)
        if _defines_free_symbols(type(node)) is sp.Basic:
            remaining.extend(arg for arg in node.args if isinstance(arg, sp.Basic))
        else:
            symbols |= node.free_symbols
    return symbols


def _defines_free_symbols(cls: type[sp.Basic]) -> type:
    """Get the class from which ``cls`` inherits ``free_symbols``.

    Comparing ``cls.free_symbols`` does not work for SymPy functions, because their
    metaclass has a property with the same name.
    """
    return next(base for base in cls.__mro__ if "free_symbols" in vars(base))


def find_symbol_names(expression: sp.Basic) -> set[str]:
    """Find the names of all symbols, including bound symbols."""
    nodes = _iterate_unique_nodes(expression)
    return {node.name for node in nodes if isinstance(node, sp.Symbol)}


def generate_symbols(used_names: Collection[str]) -> Iterator[sp.Symbol]:
    """Generate symbols that can also be split into a real and an imaginary part.

    Names are compared instead of symbols, because data columns are identified by name,
    whatever the assumptions of the symbol.

    >>> symbols = generate_symbols(used_names={"f0", "f2_re"})
    >>> next(symbols)
    f1
    >>> next(symbols)
    f3
    """
    for i in itertools.count():
        name = f"f{i}"
        if not {name, f"{name}_re", f"{name}_im"} & set(used_names):
            yield sp.Symbol(name)


def find_common_sub_expressions(
    expression: sp.Expr,
) -> tuple[list[tuple[sp.Symbol, sp.Expr]], sp.Expr]:
    """Like :func:`~sympy.simplify.cse_main.cse`, but respect bound symbols.

    SymPy also takes out sub-expressions with a bound symbol, such as the index of a
    sum, although that symbol is not defined outside the sum.

    >>> i, x = sp.symbols("i x")
    >>> find_common_sub_expressions(sp.Sum(sp.sin(i * x) ** sp.sin(i * x), (i, 1, 3)))
    ([], Sum(sin(i*x)**sin(i*x), (i, 1, 3)))

    Conditions stay in place, because `~sympy.functions.elementary.piecewise.Piecewise`
    does not accept a symbol for a number as condition.

    >>> y = sp.Symbol("y")
    >>> a = sp.Piecewise((x, x > 0), (y, True))
    >>> b = sp.Piecewise((y, x > 0), (x, True))
    >>> find_common_sub_expressions(a * b)
    ([], Piecewise((x, x > 0), (y, True))*Piecewise((y, x > 0), (x, True)))
    """
    sub_expressions, reduced = sp.cse(
        expression, ignore=find_bound_symbols(expression), list=False
    )
    conditions: dict[sp.Basic, sp.Basic] = {}
    numbers: list[tuple[sp.Symbol, sp.Expr]] = []
    for symbol, sub_expression in sub_expressions:
        node = sub_expression.xreplace(conditions)
        if isinstance(node, Boolean | sp.Tuple):
            conditions[symbol] = node
        else:
            numbers.append((symbol, node))
    return numbers, reduced.xreplace(conditions)


def find_bound_symbols(expression: sp.Basic) -> set[sp.Basic]:
    """Find symbols that are only defined within a node, such as the index of a sum.

    >>> i, x = sp.symbols("i x")
    >>> find_bound_symbols(x + sp.Sum(i * x, (i, 1, 3)))
    {i}
    """
    return {
        symbol
        for node in _iterate_unique_nodes(expression)
        for symbol in getattr(node, "bound_symbols", ())
    }


def binds_symbols(node: sp.Basic) -> bool:
    """Whether a node defines symbols that have no meaning outside that node.

    >>> i, x = sp.symbols("i x")
    >>> binds_symbols(sp.Sum(i * x, (i, 0, 2)))
    True
    >>> binds_symbols(i * x)
    False
    """
    return bool(getattr(node, "bound_symbols", ()))


def _iterate_unique_nodes(expression: sp.Basic) -> Iterator[sp.Basic]:
    visited: set[sp.Basic] = set()
    remaining = [expression]
    while remaining:
        node = remaining.pop()
        if node in visited:
            continue
        visited.add(node)
        yield node
        remaining.extend(arg for arg in node.args if isinstance(arg, sp.Basic))


def normalize_signs(expression: sp.Expr) -> sp.Expr:
    """Write sums that only differ by their sign in the same way.

    SymPy treats :math:`a-b` and :math:`b-a` as unrelated expressions, so that both
    would be computed.

    >>> a, b, c = sp.symbols("a b c")
    >>> normalize_signs(c / (a - b) + (b - a) ** 2)
    c/(a - b) + (a - b)**2
    >>> normalize_signs(c / (b - a) + (b - a) ** 2)
    -c/(a - b) + (a - b)**2
    """
    known: dict[sp.Basic, tuple[int, sp.Basic]] = {}

    def visit(node: sp.Basic) -> tuple[int, sp.Basic]:
        """Split a node into its sign and the remainder."""
        if not node.args:
            if node.is_Number and node.is_negative:
                return -1, -node  # ty:ignore[unsupported-operator]
            return 1, node
        if node not in known:
            known[node] = visit_arguments(node)
        return known[node]

    def visit_arguments(node: sp.Basic) -> tuple[int, sp.Basic]:
        signs, args = zip(*map(visit, node.args), strict=True)
        if isinstance(node, sp.Mul) and node.is_commutative:
            return math.prod(signs), sp.Mul(*args)
        if isinstance(node, sp.Pow) and isinstance(node.exp, sp.Integer):
            return signs[0] ** abs(int(node.exp)), args[0] ** node.exp
        args = [
            sp.Mul(sign, arg) if sign < 0 else arg
            for sign, arg in zip(signs, args, strict=True)
        ]
        result = rebuild_node(node, args)
        is_sum = isinstance(result, sp.Add) and result.is_commutative
        if is_sum and result.could_extract_minus_sign():
            return -1, sp.Add(*(-term for term in result.args))
        return 1, result

    sign, result = visit(expression)
    return sp.Mul(sign, result) if sign < 0 else result  # ty:ignore[invalid-argument-type,invalid-explicit-return]


def collect_common_factors(expression: sp.Expr) -> sp.Expr:
    """Factor out what several terms of a sum have in common.

    >>> a, b, c, x, y = sp.symbols("a b c x y")
    >>> collect_common_factors(a * x + b * x + c * y)
    c*y + x*(a + b)
    >>> collect_common_factors(sp.exp(a * x * y - b * x * y))
    exp(x*(y*(a - b)))
    """

    def factor_sum(node: sp.Basic) -> sp.Basic:
        if isinstance(node, sp.Add) and node.is_commutative:
            return _factor_terms([_split_factors(term) for term in node.args])
        return node

    return transform_nodes(expression, factor_sum)  # ty:ignore[invalid-explicit-return]


def _split_factors(term: sp.Expr) -> tuple[sp.Expr, tuple[sp.Expr, ...]]:
    coefficient, factors = term.as_coeff_mul()
    return coefficient, tuple(factors)


def _factor_terms(terms: list[tuple[sp.Expr, tuple[sp.Expr, ...]]]) -> sp.Expr:
    """Repeatedly factor out the factor that appears in most terms."""
    counts = Counter(factor for _, factors in terms for factor in factors)
    most_common = max(counts.values(), default=0)
    if most_common <= 1:
        return sp.Add(*(sp.Mul(c, *factors) for c, factors in terms))
    candidates = [factor for factor, count in counts.items() if count == most_common]
    common = min(candidates, key=sp.default_sort_key)
    inside = [
        (c, tuple(f for f in factors if f != common))
        for c, factors in terms
        if common in factors
    ]
    outside = [(c, factors) for c, factors in terms if common not in factors]
    collected = sp.Mul(common, _factor_terms(inside), evaluate=len(inside) == 1)
    return sp.Add(collected, _factor_terms(outside)) if outside else collected
