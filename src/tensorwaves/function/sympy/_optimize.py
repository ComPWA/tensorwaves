"""Rewrite expressions so that they need fewer and cheaper operations.

The rewritten expressions are mathematically equal to the original ones.
"""

# cspell:ignore coeff torchcode
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import reduce
from typing import TYPE_CHECKING, Any, NamedTuple

import sympy as sp

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )

    from sympy.printing.printer import Printer

_REAL_FUNCTIONS = (
    sp.Abs,
    sp.Max,
    sp.Min,
    sp.acos,
    sp.asin,
    sp.atan,
    sp.atan2,
    sp.cos,
    sp.cosh,
    sp.exp,
    sp.log,
    sp.sin,
    sp.sinh,
    sp.tan,
    sp.tanh,
)
"""Functions that return a real number for real arguments, or NaN outside their domain.

This is how numerical backends define them. For SymPy, :math:`\\log(-1)` is complex.
"""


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
            result = _visit_arguments(node, visit)
        results[node] = result
        return result

    return visit(expression)


def _visit_arguments(node: sp.Basic, visit: Callable[[sp.Basic], sp.Basic]) -> sp.Basic:
    """Apply a function to each argument and only rebuild the node if one changes."""
    args = [visit(arg) if isinstance(arg, sp.Basic) else arg for arg in node.args]
    is_unchanged = all(new is old for new, old in zip(args, node.args, strict=True))
    return node if is_unchanged else _rebuild(node, args)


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
        result = _rebuild(node, args)
        is_sum = isinstance(result, sp.Add) and result.is_commutative
        if is_sum and result.could_extract_minus_sign():
            return -1, sp.Add(*(-term for term in result.args))
        return 1, result

    sign, result = visit(expression)
    return sp.Mul(sign, result) if sign < 0 else result  # ty:ignore[invalid-argument-type,invalid-explicit-return]


def _rebuild(node: sp.Basic, args: Sequence[sp.Basic]) -> sp.Basic:
    """Create a node with other arguments, but do not evaluate `~.Abs`.

    See `AbsoluteValue` for the reason. Evaluation is also slow for large arguments.
    """
    if isinstance(node, sp.Abs):
        return sp.Abs(*args, evaluate=False)
    return node.func(*args)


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
            known[node] = transform(_visit_arguments(node, visit))
        return known[node]

    return visit(expression)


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

    Each remaining :math:`K_j` is substituted by one new symbol, or by two for its real
    and imaginary part if it is complex. By rules 4 and 5, :math:`P_j` can contain such
    symbols as well.

    Rule 3 does not always save operations. If a sum of :math:`n` terms appears in
    products with :math:`m` different constants, it results in up to :math:`mn`
    different :math:`K_j` instead of :math:`m + n`. The expression is therefore also
    formulated without applying rule 3 to such sums, and the option with the lowest
    estimated cost is returned.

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
    used_names = _find_symbol_names(expression)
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


def _find_symbol_names(expression: sp.Basic) -> set[str]:
    """Find the names of all symbols, including bound symbols."""
    names: set[str] = set()
    visited: set[sp.Basic] = set()
    remaining = [expression]
    while remaining:
        node = remaining.pop()
        if node in visited:
            continue
        visited.add(node)
        if isinstance(node, sp.Symbol):
            names.add(node.name)
        remaining.extend(arg for arg in node.args if isinstance(arg, sp.Basic))
    return names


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


class _Unevaluated(sp.Function):
    """Function that SymPy does not simplify or expand.

    This is not a subclass of the original function, because code printers and
    :func:`~sympy.simplify.cse_main.cse` evaluate such subclasses.
    """

    _original: type[sp.Function]
    is_extended_real = True

    @classmethod
    def eval(cls, arg: sp.Expr) -> None:  # ty:ignore[incompatible-method-override]
        """Keep the argument as it is."""

    def _numpycode(self, printer: Printer, *args: Any) -> str:
        return printer._print(self._original(self.args[0], evaluate=False), *args)

    _tensorflow_code = _torchcode = _numpycode


class AbsoluteValue(_Unevaluated):
    """Absolute value from which SymPy does not take out factors.

    SymPy rewrites :math:`|xy|` as :math:`x|y|` if :math:`x` is declared nonnegative.
    The result is then complex if the data for :math:`x` has a complex data type.
    """

    _original = sp.Abs


class RealPart(_Unevaluated):
    """Real part that is not computed symbolically.

    SymPy expands the argument of `~sympy.functions.elementary.complexes.re` whenever
    the expression is rebuilt, for instance by :meth:`~sympy.core.basic.Basic.xreplace`
    or by unpickling. This takes minutes to hours for large expressions, such as the
    elements of an inverted matrix.
    """

    _original = sp.re


class ImaginaryPart(_Unevaluated):
    """Imaginary part that is not computed symbolically, see `RealPart`."""

    _original = sp.im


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
        return _rebuild(node, [self.rebuild(arg) for arg in node.args])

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


class _Parts(NamedTuple):
    """Real and imaginary part, and whether a backend would use a complex data type."""

    re: sp.Expr
    im: sp.Expr = sp.S.Zero
    is_complex: bool = False


def split_complex_numbers(
    expression: sp.Expr,
    complex_symbols: Collection[sp.Symbol] = (),
    scalar_symbols: Collection[sp.Symbol] = (),
) -> tuple[list[tuple[sp.Symbol, sp.Expr]], sp.Expr]:
    """Find common sub-expressions and write them in terms of real numbers.

    This is an alternative to :func:`~sympy.simplify.cse_main.cse` that can also be
    given to :func:`~sympy.utilities.lambdify.lambdify`. Most factors in an amplitude
    are real, so separating real and imaginary parts avoids many operations. Functions
    that cannot be split still get complex arguments.

    :param complex_symbols: Symbols that represent complex numbers. All other symbols
        are taken to be real.
    :param scalar_symbols: Symbols that represent one number instead of an array.
        Products and sums of these are computed first, because that is cheaper.

    >>> x, y, z = sp.symbols("x y z")
    >>> split_complex_numbers(sp.Abs(x + sp.I * y) ** 2)
    ([], x**2 + y**2)
    >>> split_complex_numbers(1 / (x + sp.I * y))
    ([(x0, 1/(x**2 + y**2)), (x1, x*x0), (x2, x0*y)], x1 - I*x2)
    """
    expression = collect_common_factors(normalize_signs(expression))
    expression = _protect_absolute_values(expression)
    replacements, reduced = sp.cse(expression, list=False)
    if not (complex_symbols or expression.has(sp.I)):
        return replacements, reduced
    used = find_free_symbols(expression) | {symbol for symbol, _ in replacements}
    program = _Program(complex_symbols, scalar_symbols, used)
    for symbol, value in replacements:
        program.define(symbol, value)
    result = program.compose(program.split(reduced))
    return program.get_assignments(result), result


def _protect_absolute_values(expression: sp.Expr) -> sp.Expr:
    def protect(node: sp.Basic) -> sp.Basic:
        return AbsoluteValue(*node.args) if isinstance(node, sp.Abs) else node

    return transform_nodes(expression, protect)  # ty:ignore[invalid-explicit-return]


class _Program:
    """Sequence of assignments of real numbers."""

    def __init__(
        self,
        complex_symbols: Collection[sp.Symbol],
        scalar_symbols: Collection[sp.Symbol],
        used_symbols: Collection[sp.Basic],
    ) -> None:
        self.__complex_symbols = set(complex_symbols)
        self.__scalars = set(scalar_symbols)
        self.__parts: dict[sp.Basic, _Parts] = {}
        self.__names: dict[sp.Expr, sp.Symbol] = {}
        self.__symbols = sp.numbered_symbols("x", exclude=used_symbols)

    def define(self, symbol: sp.Symbol, value: sp.Expr) -> None:
        self.__parts[symbol] = self.__name_parts(self.split(value))

    def get_assignments(self, result: sp.Expr) -> list[tuple[sp.Symbol, sp.Expr]]:
        """Get the assignments that are needed for the result."""
        needed = set(result.free_symbols)
        assignments = []
        for value, symbol in reversed(self.__names.items()):
            if symbol in needed:
                needed |= value.free_symbols
                assignments.append((symbol, value))
        return assignments[::-1]

    def split(self, node: sp.Basic) -> _Parts:  # ruff:ignore[complex-structure, too-many-branches, too-many-return-statements]
        if node in self.__parts:
            return self.__parts[node]
        if isinstance(node, sp.Symbol):
            if node in self.__complex_symbols:
                parts = _Parts(RealPart(node), ImaginaryPart(node), is_complex=True)
                parts = self.__parts[node] = self.__name_parts(parts)
                return parts
            return _Parts(node)
        if node is sp.I:
            return _Parts(sp.S.Zero, sp.S.One, is_complex=True)
        if not node.args:
            return _Parts(node)  # ty:ignore[invalid-argument-type]
        if isinstance(node, sp.Add):
            return self.__add([self.split(arg) for arg in node.args])
        if isinstance(node, sp.Mul):
            return self.__multiply([self.split(arg) for arg in node.args])
        if isinstance(node, sp.Pow):
            return self.__power(node)
        if isinstance(node, (*_REAL_FUNCTIONS, AbsoluteValue)):
            args = [self.split(arg) for arg in node.args]
            if not any(arg.is_complex for arg in args):
                return _Parts(node.func(*(self.__name(arg.re) for arg in args)))
            if isinstance(node, (sp.Abs, AbsoluteValue)):
                return _Parts(sp.sqrt(self.__absolute_square(args[0])))
            if isinstance(node, sp.exp):
                return self.__exponential(args[0])
        if isinstance(node, sp.conjugate):
            re, im, is_complex = self.split(node.args[0])
            return _Parts(re, -im, is_complex)
        if isinstance(node, (sp.re, sp.im, RealPart, ImaginaryPart)):
            re, im, _ = self.split(node.args[0])
            return _Parts(re if isinstance(node, (sp.re, RealPart)) else im)
        return self.__split_result(node)

    def compose(self, parts: _Parts) -> sp.Expr:
        parts = self.__name_parts(parts) if parts.is_complex else parts
        return parts.re + sp.I * parts.im

    def __split_result(self, node: sp.Basic) -> _Parts:
        """Evaluate a function with complex numbers and split its result."""
        arguments = {s: self.compose(self.split(s)) for s in node.free_symbols}
        result = self.__name(node.xreplace(arguments))
        parts = _Parts(RealPart(result), ImaginaryPart(result), is_complex=True)
        return self.__name_parts(parts)

    def __add(self, terms: list[_Parts]) -> _Parts:
        return _Parts(
            self.__combine(sp.Add, [term.re for term in terms]),
            self.__combine(sp.Add, [term.im for term in terms]),
            any(term.is_complex for term in terms),
        )

    def __multiply(self, factors: list[_Parts]) -> _Parts:
        real = [factor.re for factor in factors if not factor.is_complex]
        complex_factors = [factor for factor in factors if factor.is_complex]
        if not complex_factors:
            return _Parts(self.__combine(sp.Mul, real))
        complex_factors.sort(key=lambda parts: not self.__is_scalar(*parts[:2]))
        re, im, _ = reduce(self.__multiply_pair, complex_factors)
        if real:
            factor = self.__name(self.__combine(sp.Mul, real))
            re, im = (self.__combine(sp.Mul, [factor, part]) for part in (re, im))
        return _Parts(re, im, is_complex=True)

    def __multiply_pair(self, left: _Parts, right: _Parts) -> _Parts:
        a, b, _ = self.__name_parts(left)
        c, d, _ = self.__name_parts(right)
        return _Parts(a * c - b * d, a * d + b * c, is_complex=True)

    def __power(self, node: sp.Pow) -> _Parts:
        base, exponent = node.args
        if isinstance(base, (sp.Abs, AbsoluteValue)) and exponent == 2:  # ruff:ignore[magic-value-comparison]
            parts = self.split(base.args[0])
            return _Parts(self.__absolute_square(parts))
        base_parts, exponent_parts = self.split(base), self.split(exponent)
        if not (base_parts.is_complex or exponent_parts.is_complex):
            return _Parts(self.__name(base_parts.re) ** self.__name(exponent_parts.re))
        if not isinstance(exponent, sp.Integer):
            return self.__split_result(node)
        result = base_parts
        for bit in bin(abs(int(exponent)))[3:]:
            result = self.__multiply_pair(result, result)
            if bit == "1":
                result = self.__multiply_pair(result, base_parts)
        return self.__invert(result) if exponent < 0 else result

    def __invert(self, parts: _Parts) -> _Parts:
        parts = self.__name_parts(parts)
        norm = self.__name(1 / self.__absolute_square(parts))
        return _Parts(parts.re * norm, -parts.im * norm, is_complex=True)

    def __exponential(self, exponent: _Parts) -> _Parts:
        size, phase = self.__name(sp.exp(self.__name(exponent.re))), exponent.im
        phase = self.__name(phase)
        return _Parts(size * sp.cos(phase), size * sp.sin(phase), is_complex=True)

    def __absolute_square(self, parts: _Parts) -> sp.Expr:
        re, im, _ = self.__name_parts(parts)
        return re**2 + im**2

    def __combine(self, operation: type[sp.Expr], args: Iterable[sp.Expr]) -> sp.Expr:
        """Add or multiply, starting with the scalars."""
        args = list(operation.make_args(operation(*args)))  # ty:ignore[missing-attribute]
        scalars = [arg for arg in args if self.__is_scalar(arg)]
        if len(scalars) in {0, 1, len(args)}:
            return operation(*args)
        arrays = [arg for arg in args if not self.__is_scalar(arg)]
        if scalars[0] == -1 and len(scalars) == 2:  # ruff:ignore[magic-value-comparison]
            return operation(*args)
        return operation(self.__name(operation(*scalars)), *arrays)

    def __is_scalar(self, *expressions: sp.Expr) -> bool:
        return all(expr.free_symbols <= self.__scalars for expr in expressions)

    def __name_parts(self, parts: _Parts) -> _Parts:
        return _Parts(self.__name(parts.re), self.__name(parts.im), parts.is_complex)

    def __name(self, expression: sp.Expr) -> sp.Expr:
        """Assign an expression to a symbol, so that it is computed only once."""
        if not expression.args:
            return expression
        if expression.could_extract_minus_sign():
            return -self.__name(-expression)
        if expression not in self.__names:
            symbol = next(self.__symbols)
            if self.__is_scalar(expression):
                self.__scalars.add(symbol)
            self.__names[expression] = symbol
        return self.__names[expression]
