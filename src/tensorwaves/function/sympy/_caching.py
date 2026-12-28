"""Select the parts of an expression that can be cached during a fit."""

# cspell:ignore coeff
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sympy as sp

from ._complex import ImaginaryPart, RealPart, split_complex_numbers
from ._tree import (
    find_free_symbols,
    find_symbol_names,
    normalize_signs,
    rebuild_node,
    replace_symbols,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator


def separate_constants(
    expression: sp.Expr,
    free_symbols: Collection[sp.Basic],
    complex_symbols: Collection[sp.Basic] = (),
) -> tuple[sp.Expr, dict[sp.Symbol, sp.Expr]]:
    R"""Substitute the parts of an expression that do not depend on the free symbols.

    Every sum in the expression is written as

    .. math::

        \sum_j P_j K_j,

    where the :math:`K_j` do not depend on the free symbols. The following rules are
    applied from the innermost sums and products outwards:

    1. A term without free symbols is :math:`1 \cdot K`. A term with only free symbols
       is :math:`P \cdot 1`.
    2. Adding two sums adds the constants that belong to the same :math:`P_j`: :math:`P
       K + P K' = P (K + K')`.
    3. Multiplying a sum by one term multiplies each of its terms: :math:`P K \sum_j P_j
       K_j = \sum_j (P P_j) (K K_j)`.
    4. A product of several sums is not expanded, because sums of :math:`m` and
       :math:`n` terms would result in :math:`mn` terms. Each of these sums becomes a
       factor of :math:`P` instead.
    5. The arguments of other functions, such as :math:`\sin`, are rewritten separately.
       The function itself becomes a factor of :math:`P` if it depends on free symbols.
       A node with bound symbols, such as `~sympy.concrete.summations.Sum`, is not
       rewritten, but can be a constant as a whole.
    6. Terms with proportional constants are combined: :math:`P_1 K + P_2 (c K) = (P_1 +
       c P_2) K` for a number :math:`c`.
    7. A complex factor that several :math:`K_j` have in common, multiplied by different
       real constants, is split off and substituted separately.

    Each remaining :math:`K_j` is substituted by one new symbol, or by two for its real
    and imaginary part if it contains the imaginary unit. Numbers and single symbols are
    not substituted. By rules 4, 5, and 7, :math:`P_j` can contain new symbols as well.

    Rule 3 can also increase the number of constants. It is therefore not applied to
    sums that are multiplied by several constants if that has a lower estimated cost.

    :param complex_symbols: The free symbols that have a complex value. This is only
        used to estimate the cost.

    >>> a, b, x, y, z = sp.symbols("a b x y z")
    >>> expression = z * (a * x + b * y) + sp.sin(z) * (a * y + b * x)
    >>> top_expression, constants = separate_constants(expression, {a, b})
    >>> top_expression
    a*f0 + b*f1
    >>> constants
    {f0: x*z + y*sin(z), f1: x*sin(z) + y*z}
    """
    expression = normalize_signs(expression)
    options = [
        option
        for keep_shared_sums in (False, True)
        if (option := _separate(expression, free_symbols, keep_shared_sums))
    ]
    if len(options) == 1:
        return options[0]
    return min(
        options,
        key=lambda option: _estimate_cost(option[0], free_symbols, complex_symbols),
    )


def _separate(
    expression: sp.Expr, free_symbols: Collection[sp.Basic], keep_shared_sums: bool
) -> tuple[sp.Expr, dict[sp.Symbol, sp.Expr]] | None:
    """Separate the constants with or without expanding shared sums.

    If a sum of :math:`n` terms appears in products with :math:`m` different constants,
    expanding those products results in up to :math:`mn` different constants instead of
    :math:`m + n`.

    :param keep_shared_sums: Do not expand products with such a sum. The function
        returns `None` if there are no such sums, because the result would be the same
        as without this option.
    """
    used_names = find_symbol_names(expression)
    usage = _Usage()
    for _ in range(_N_USAGE_PASSES):
        counter = _ConstantSeparator(free_symbols, used_names, usage, keep_shared_sums)
        counter.rebuild(expression)
        usage = counter.found_usage
        if keep_shared_sums and not usage.has_shared_sums:
            return None
    separator = _ConstantSeparator(free_symbols, used_names, usage, keep_shared_sums)
    top_expression = separator.rebuild(expression)
    substitutions, constants = {}, {}
    remaining_symbols = find_free_symbols(top_expression)
    for constant, symbol in separator.constants.items():
        if symbol not in remaining_symbols:
            continue
        if not separator.is_complex(constant):
            constants[symbol] = constant
            continue
        re, im = (sp.Symbol(f"{symbol}_{part}") for part in ("re", "im"))
        substitutions[symbol] = re + sp.I * im
        constants[re] = RealPart(constant)
        constants[im] = ImaginaryPart(constant)
    return replace_symbols(top_expression, substitutions), constants  # ty:ignore[invalid-explicit-return]


_N_USAGE_PASSES = 2
"""Number of passes needed to find out how the constants are used.

The first pass finds the sums and factors that are shared. Splitting these off changes
the remaining constants, so a second pass is needed to find the numbers by which those
are multiplied.
"""


def _generate_symbols(used_names: Collection[str]) -> Iterator[sp.Symbol]:
    """Generate symbols that can also be split into a real and an imaginary part.

    Names are compared instead of symbols, because data columns are identified by name,
    whatever the assumptions of the symbol.

    >>> symbols = _generate_symbols(used_names={"f0", "f2_re"})
    >>> next(symbols), next(symbols)
    (f1, f3)
    """
    for i in itertools.count():
        name = f"f{i}"
        if not {name, f"{name}_re", f"{name}_im"} & set(used_names):
            yield sp.Symbol(name)


_COLUMN_COST = 2.5
"""Time to read one number from memory, relative to that of adding two numbers.

This is an empirical value. It selects the fastest option for most of the amplitude
models with which it was measured, on one and on several CPU cores. The `caching
benchmark <https://github.com/ComPWA/tensorwaves/pull/650/artifacts/1>`_ lists the
likelihood timings and numbers of columns that result from the selection.
"""


def _estimate_cost(
    expression: sp.Expr,
    scalar_symbols: Collection[sp.Basic],
    complex_symbols: Collection[sp.Basic] = (),
) -> float:
    """Estimate the time per event for an expression in which constants are separated.

    The estimate is only meant for ranking expressions that are mathematically equal. It
    is the number of operations on arrays plus `_COLUMN_COST` for each cached column.
    Operations on scalars are neglected, because they are computed once for all events.

    >>> a, b, x, y = sp.symbols("a b x y")
    >>> _estimate_cost(a * x + b * y, {a, b})
    8.0
    >>> _estimate_cost(a * x + b * y, {a, b}, complex_symbols={a})
    11.0
    """
    dummies = {symbol: sp.Dummy(f"p{i}") for i, symbol in enumerate(scalar_symbols)}
    expression = replace_symbols(expression, dummies)  # ty:ignore[invalid-assignment]
    scalars = set(dummies.values())
    n_columns = len(expression.free_symbols - scalars)
    assignments, result = split_complex_numbers(
        expression,
        complex_symbols=[dummies[symbol] for symbol in complex_symbols],
        scalar_symbols=scalars,
    )
    n_operations = 0
    for symbol, value in [*assignments, (sp.Dummy(), result)]:
        if value.free_symbols <= scalars:
            scalars.add(symbol)  # ty:ignore[invalid-argument-type]
        else:
            n_operations += sum(
                _count_operations(node)
                for node in sp.preorder_traversal(value)
                if not node.free_symbols <= scalars
            )
    return n_operations + _COLUMN_COST * n_columns


def _count_operations(node: sp.Basic) -> int:
    R"""Count the operations of a node itself, without its arguments.

    A function such as :math:`\exp` counts as one operation, although it takes longer
    than an addition. The options that are compared mostly contain the same functions of
    free symbols, so that their cost hardly affects the ranking.

    >>> x, y, z = sp.symbols("x y z")
    >>> _count_operations(x + y + z), _count_operations(sp.exp(x + y + z))
    (2, 1)
    """
    if isinstance(node, (sp.Add, sp.Mul)):
        return sum(arg != -1 for arg in node.args) - 1
    return int(bool(node.args))


@dataclass
class _Usage:
    """Where constants appear in an expression, which determines how to combine them."""

    sum_multipliers: defaultdict[sp.Basic, set[sp.Expr]] = field(
        default_factory=lambda: defaultdict(set)
    )
    """The constants by which each sum is multiplied."""
    real_factors: defaultdict[sp.Expr, set[sp.Expr]] = field(
        default_factory=lambda: defaultdict(set)
    )
    """The real constants by which each complex constant is multiplied."""
    numbers: defaultdict[sp.Expr, set[sp.Expr]] = field(
        default_factory=lambda: defaultdict(set)
    )
    """The numbers by which each constant is multiplied."""

    @property
    def has_shared_sums(self) -> bool:
        return any(map(self.is_shared_sum, self.sum_multipliers))

    def is_shared_sum(self, node: sp.Basic) -> bool:
        return len(self.sum_multipliers.get(node, ())) > 1

    def is_shared_factor(self, constant: sp.Expr) -> bool:
        return len(self.real_factors.get(constant, ())) > 1

    def has_one_number(self, constant: sp.Expr) -> bool:
        return len(self.numbers.get(constant, ())) == 1


class _ConstantSeparator:
    """Rebuild an expression with its constants substituted by symbols.

    :param usage: How the constants are used according to a previous pass. This decides
        which constants are combined.
    """

    def __init__(
        self,
        free_symbols: Collection[sp.Basic],
        used_names: Collection[str],
        usage: _Usage,
        keep_shared_sums: bool,
    ) -> None:
        self.constants: dict[sp.Basic, sp.Symbol] = {}
        """The symbol by which each constant is substituted."""
        self.found_usage = _Usage()
        """How the constants are used in this pass, as input for the next one."""
        self.__free_symbols = set(free_symbols)
        self.__usage = usage
        self.__keep_shared_sums = keep_shared_sums
        self.__kinds: dict[sp.Basic, tuple[bool, bool, bool]] = {}
        self.__symbols = _generate_symbols(used_names)
        self.__rebuilt: dict[sp.Basic, sp.Basic] = {}

    def rebuild(self, node: sp.Basic) -> sp.Basic:
        if node not in self.__rebuilt:
            self.__rebuilt[node] = self.__rebuild(node)
        return self.__rebuilt[node]

    def __rebuild(self, node: sp.Basic) -> sp.Basic:
        if self.__is_constant(node) and isinstance(node, sp.Expr):
            return self.__substitute(node)
        if not node.args or isinstance(node, sp.Indexed) or _binds_symbols(node):
            return node
        if isinstance(node, (sp.Add, sp.Mul)) and node.is_commutative:
            return self.__combine(self.__separate(node))
        return rebuild_node(node, [self.rebuild(arg) for arg in node.args])

    def __get_kind(self, node: sp.Basic) -> tuple[bool, bool, bool]:
        """Whether a node has free symbols, has other symbols, and is complex."""
        if node not in self.__kinds:
            if node in self.__free_symbols:
                kind = True, False, False
            elif _binds_symbols(node):
                symbols = node.free_symbols
                kind = (
                    not symbols.isdisjoint(self.__free_symbols),
                    not symbols <= self.__free_symbols,
                    node.has(sp.I),
                )
            elif not node.args:
                kind = False, isinstance(node, sp.Symbol), node is sp.I
            else:
                kinds = list(map(self.__get_kind, node.args))
                kind = tuple(map(any, zip(*kinds, strict=True)))
            self.__kinds[node] = kind  # ty:ignore[invalid-assignment]
        return self.__kinds[node]

    def is_complex(self, node: sp.Basic) -> bool:
        return self.__get_kind(node)[2]

    def __is_constant(self, node: sp.Basic) -> bool:
        return not self.__get_kind(node)[0]

    def __substitute(self, constant: sp.Basic) -> sp.Basic:
        if not constant.args or not self.__get_kind(constant)[1]:
            return constant
        if constant not in self.constants:
            self.constants[constant] = next(self.__symbols)
        return self.constants[constant]

    def __separate(self, node: sp.Expr) -> dict[sp.Expr, sp.Expr]:
        R"""Map each :math:`P_j` to its :math:`K_j` for a node :math:`\sum_j P_j K_j`."""
        if self.__is_constant(node):
            return {sp.S.One: node}
        if not self.__get_kind(node)[1]:
            return {node: sp.S.One}
        if isinstance(node, sp.Add):
            terms: dict[sp.Expr, list[sp.Expr]] = {}
            for arg in node.args:
                for free, constant in self.__separate(arg).items():
                    terms.setdefault(free, []).append(constant)
            return {free: _add_terms(constants) for free, constants in terms.items()}
        if isinstance(node, sp.Mul):
            factors = [self.__separate(arg) for arg in node.args]
            sums = [terms for terms in factors if len(terms) > 1]
            free = [f for terms in factors if len(terms) == 1 for f in terms]
            constant = [
                k for terms in factors if len(terms) == 1 for k in terms.values()
            ]
            if len(sums) != 1 or self.__is_shared(node, factors, sp.Mul(*constant)):
                # Expanding a product of sums increases the number of terms
                free += map(self.__combine, sums)
                return {sp.Mul(*free): sp.Mul(*constant)}
            return {sp.Mul(f, *free): sp.Mul(k, *constant) for f, k in sums[0].items()}
        return {self.rebuild(node): sp.S.One}  # ty:ignore[invalid-explicit-return]

    def __is_shared(
        self, node: sp.Mul, factors: list[dict[sp.Expr, sp.Expr]], constant: sp.Expr
    ) -> bool:
        """Whether the only sum in a product should not be multiplied by the constant."""
        if not (self.__keep_shared_sums and self.__get_kind(constant)[1]):
            return False
        i = next(i for i, terms in enumerate(factors) if len(terms) > 1)
        self.found_usage.sum_multipliers[node.args[i]].add(constant)
        return self.__usage.is_shared_sum(node.args[i])

    def __combine(self, terms: dict[sp.Expr, sp.Expr]) -> sp.Expr:
        R"""Compute :math:`\sum_j P_j K_j`, combining proportional :math:`K_j`."""
        grouped: dict[sp.Expr, list[tuple[sp.Expr, sp.Expr]]] = {}
        for free, constant in terms.items():
            coefficient, remainder = _split_coefficient(constant)
            factor, remainder = self.__split_shared_factor(remainder)
            pair = coefficient, sp.Mul(free, factor)
            grouped.setdefault(remainder, []).append(pair)
        return sp.Add(
            *(self.__multiply(constant, free) for constant, free in grouped.items())
        )

    def __split_shared_factor(self, constant: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        """Split off a complex constant that is multiplied by several real ones.

        It is cheaper to multiply such a constant, for instance a fixed line shape, by
        the free symbols once, and to multiply that by each of the real constants.
        """
        factors = sp.Mul.make_args(constant)
        complex_factor = sp.Mul(*filter(self.is_complex, factors))
        real_factor = sp.Mul(*(f for f in factors if not self.is_complex(f)))
        if complex_factor == 1:
            return sp.S.One, constant
        self.found_usage.real_factors[complex_factor].add(real_factor)
        if not self.__usage.is_shared_factor(complex_factor):
            return sp.S.One, constant
        return self.__substitute(complex_factor), real_factor  # ty:ignore[invalid-explicit-return]

    def __multiply(
        self, constant: sp.Expr, free: list[tuple[sp.Expr, sp.Expr]]
    ) -> sp.Expr:
        """Multiply a constant by a sum of terms, given as pairs of a number and a term.

        A single number is cached as part of the constant, but only if the constant is
        multiplied by that same number everywhere. Otherwise, the constant would be
        cached several times. For the same reason, signs and the imaginary unit are kept
        outside the constant.
        """
        if len(free) > 1:
            self.found_usage.numbers[constant].add(sp.S.One)
            factor = sp.Add(*(sp.Mul(number, term) for number, term in free))
            return sp.Mul(self.__substitute(constant), factor)  # ty:ignore[invalid-argument-type]
        ((number, term),) = free
        unit = sp.I if number.is_imaginary else sp.S.One
        size = number / unit
        sign = -1 if size.is_negative else 1
        if not self.__get_kind(constant)[1]:
            return sp.Mul(number, constant, term)
        size *= sign
        self.found_usage.numbers[constant].add(size)
        if self.__usage.has_one_number(constant):
            return sp.Mul(sign, unit, self.__substitute(size * constant), term)  # ty:ignore[invalid-argument-type]
        return sp.Mul(number, self.__substitute(constant), term)  # ty:ignore[invalid-argument-type]


def _binds_symbols(node: sp.Basic) -> bool:
    """Whether a node defines symbols that have no meaning outside that node.

    >>> i, x = sp.symbols("i x")
    >>> _binds_symbols(sp.Sum(i * x, (i, 0, 2))), _binds_symbols(i * x)
    (True, False)
    """
    return bool(getattr(node, "bound_symbols", ()))


def _add_terms(terms: list[sp.Expr]) -> sp.Expr:
    """Add terms and factor out what they all have in common.

    >>> x, y, z = sp.symbols("x y z")
    >>> _add_terms([x * z, 2 * y * z])
    z*(x + 2*y)
    """
    if len(terms) == 1:
        return terms[0]
    factors = [sp.Mul.make_args(term) for term in terms]
    common = set(factors[0]).intersection(*factors[1:])
    common = {factor for factor in common if not factor.is_number}
    if not common:
        return sp.Add(*terms)
    remainders = (sp.Mul(*(f for f in args if f not in common)) for args in factors)
    return sp.Mul(*common, sp.Add(*remainders))


def _split_coefficient(expression: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """Split off a numerical factor, such that proportional sums become equal.

    >>> x, y = sp.symbols("x y")
    >>> _split_coefficient(-2 * sp.I * x)
    (-2*I, x)
    >>> _split_coefficient(-2 * x + 2 * y)
    (-2, x - y)
    """
    coefficient, remainder = _split_number(expression)
    if not isinstance(remainder, sp.Add):
        return coefficient, remainder
    terms = [_split_number(term) for term in remainder.args]
    first, _ = min(terms, key=lambda pair: sp.default_sort_key(pair[1]))
    remainder = sp.Add(*(sp.Mul(number / first, term) for number, term in terms))
    return coefficient * first, remainder


def _split_number(expression: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """Split off a real or imaginary number.

    >>> x = sp.Symbol("x")
    >>> _split_number(3 * sp.I * x), _split_number(x)
    ((3*I, x), (1, x))
    """
    coefficient, remainder = expression.as_coeff_Mul()
    if isinstance(remainder, sp.Mul) and sp.I in remainder.args:
        others = [factor for factor in remainder.args if factor is not sp.I]
        return coefficient * sp.I, sp.Mul(*others)
    return coefficient, remainder
