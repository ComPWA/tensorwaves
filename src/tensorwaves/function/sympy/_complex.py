"""Write expressions with complex numbers in terms of real numbers."""

# cspell:ignore torchcode
from __future__ import annotations

from functools import reduce
from typing import TYPE_CHECKING, Any, NamedTuple

import sympy as sp

from ._tree import (
    collect_common_factors,
    find_common_sub_expressions,
    find_free_symbols,
    normalize_signs,
    transform_nodes,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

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


REAL_VALUED_FUNCTIONS = (
    AbsoluteValue,
    ImaginaryPart,
    RealPart,
    sp.Abs,
    sp.arg,
    sp.im,
    sp.re,
)
"""Functions that return a real number for any argument."""


class _Parts(NamedTuple):
    """Real and imaginary part, and whether a backend would use a complex data type."""

    re: sp.Expr
    im: sp.Expr = sp.S.Zero
    is_complex: bool = False


def split_complex_numbers(
    expression: sp.Expr,
    complex_symbols: Collection[sp.Basic] = (),
    scalar_symbols: Collection[sp.Basic] = (),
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
    replacements, reduced = find_common_sub_expressions(expression)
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
        complex_symbols: Collection[sp.Basic],
        scalar_symbols: Collection[sp.Basic],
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
        if isinstance(node, sp.arg):
            return _Parts(self.__evaluate(node))
        if isinstance(node, sp.Piecewise):
            values, conditions = zip(*(pair.args for pair in node.args), strict=True)
            branches = [self.split(value) for value in values]
            if not any(branch.is_complex for branch in branches):
                pairs = [
                    (self.__name(branch.re), self.__compose_symbols(condition))
                    for branch, condition in zip(branches, conditions, strict=True)
                ]
                return _Parts(sp.Piecewise(*pairs))
        return self.__split_result(node)

    def compose(self, parts: _Parts) -> sp.Expr:
        parts = self.__name_parts(parts) if parts.is_complex else parts
        return parts.re + sp.I * parts.im

    def __split_result(self, node: sp.Basic) -> _Parts:
        """Evaluate a function with complex numbers and split its result."""
        result = self.__evaluate(node)
        parts = _Parts(RealPart(result), ImaginaryPart(result), is_complex=True)
        return self.__name_parts(parts)

    def __evaluate(self, node: sp.Basic) -> sp.Expr:
        return self.__name(self.__compose_symbols(node))  # ty:ignore[invalid-argument-type]

    def __compose_symbols(self, node: sp.Basic) -> sp.Basic:
        return node.xreplace({
            s: self.compose(self.split(s)) for s in node.free_symbols
        })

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
