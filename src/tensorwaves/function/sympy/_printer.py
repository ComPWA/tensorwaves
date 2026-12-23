from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, TypeVar

import sympy as sp
from sympy.printing.numpy import NumPyPrinter

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Iterable


def _replace_module(mapping: dict[str, str], old: str, new: str) -> dict[str, str]:
    return {k: re.sub(rf"^{old}\.(.*)$", rf"{new}.\1", v) for k, v in mapping.items()}


class CustomNumPyPrinter(NumPyPrinter):
    def __init__(self) -> None:
        # https://github.com/sympy/sympy/blob/f291f2d/sympy/utilities/lambdify.py#L821-L823
        super().__init__(
            settings={
                "fully_qualified_modules": False,
                "inline": True,
                "allow_unknown_functions": True,
            }
        )
        self._kc = _replace_module(NumPyPrinter._kc, "numpy", self._module)  # ruff:ignore[private-member-access]
        self._kf = _replace_module(NumPyPrinter._kf, "numpy", self._module)  # ruff:ignore[private-member-access]
        self.printmethod = "_numpycode"  # force using _numpycode methods


class JaxPrinter(CustomNumPyPrinter):
    module_imports = {"jax": {"numpy as jnp"}}
    _module = "jnp"


class NumbaPrinter(CustomNumPyPrinter):
    """Print an expression as a function of scalars that Numba can compile.

    The functions that are not available in NumPy are defined in
    `tensorwaves.function._numba.get_kernel_functions`.
    """

    def _print_Pow(self, expr: sp.Pow, rational: bool = False) -> str:  # ruff:ignore[non-lowercase-function-name]
        """Avoid the generic power function, which is slow for complex numbers."""
        base, exponent = expr.args
        if isinstance(base, sp.Abs) and exponent == 2:  # ruff:ignore[magic-value-comparison]
            return f"absolute_square({self._print(base.args[0])})"
        if exponent.is_Number and exponent.is_finite and exponent == int(exponent):
            power = abs(int(exponent))
            if power == 0:
                return "1.0"
            code = self._print(base)
            code = f"integer_power({code}, {power})" if power > 1 else f"({code})"
            return f"(1/{code})" if exponent < 0 else code
        return super()._print_Pow(expr, rational=rational)

    def _print_Piecewise(self, expr: sp.Piecewise) -> str:  # ruff:ignore[non-lowercase-function-name]
        code = "nan"
        for value, condition in reversed(expr.args):  # ty:ignore[not-iterable]
            value_code = self._print(value)
            if condition == True:  # ruff:ignore[true-false-comparison]
                code = value_code
            else:
                code = f"({value_code} if {self._print(condition)} else {code})"
        return f"({code})"

    def _print_And(self, expr: sp.And) -> str:  # ruff:ignore[non-lowercase-function-name]
        return self.__join(" and ", expr.args)

    def _print_Or(self, expr: sp.Or) -> str:  # ruff:ignore[non-lowercase-function-name]
        return self.__join(" or ", expr.args)

    def _print_Not(self, expr: sp.Not) -> str:  # ruff:ignore[non-lowercase-function-name]
        return f"(not {self._print(expr.args[0])})"

    def __join(self, operator: str, args: Iterable[sp.Basic]) -> str:
        return f"({operator.join(self._print(arg) for arg in args)})"

    def _print_Min(self, expr: sp.Min) -> str:  # ruff:ignore[non-lowercase-function-name]
        return self.__nest("minimum", expr.args)

    def _print_Max(self, expr: sp.Max) -> str:  # ruff:ignore[non-lowercase-function-name]
        return self.__nest("maximum", expr.args)

    def __nest(self, function: str, args: Iterable[sp.Basic]) -> str:
        code, *remainder = map(self._print, args)
        for arg in remainder:
            code = f"{function}({code}, {arg})"
        return code


_T = TypeVar("_T")


def _forward_to_numpy_printer(
    class_names: Iterable[str],
) -> Callable[[type[_T]], type[_T]]:
    """Decorator for a `~sympy.printing.printer.Printer` class.

    Args:
        class_names: The names of classes that should be printed with their
            ``_numpycode()`` method.
    """

    def decorator(decorated_class: type[_T]) -> type[_T]:
        def _get_numpy_code(self: _T, expr: sp.Expr, *args: Any) -> str:
            return expr._numpycode(self, *args)  # ty:ignore[missing-attribute]

        for class_name in class_names:
            method_name = f"_print_{class_name}"
            setattr(decorated_class, method_name, _get_numpy_code)
        return decorated_class

    return decorator


@_forward_to_numpy_printer([
    "ArrayAxisSum",
    "ArrayMultiplication",
    "BoostZ",
    "BoostZMatrix",
    "ComplexSqrt",
    "RotationY",
    "RotationYMatrix",
    "RotationZ",
    "RotationZMatrix",
    "_ArraySize",
    "_BoostZMatrixImplementation",
    "_OnesArray",
    "_RotationYMatrixImplementation",
    "_RotationZMatrixImplementation",
    "_ZerosArray",
])
class TensorflowPrinter(CustomNumPyPrinter):
    module_imports = {"tensorflow.experimental": {"numpy as tnp"}}
    _module = "tnp"

    def __init__(self) -> None:
        # https://docs.sympy.org/latest/modules/printing.html#sympy.printing.printer.Printer
        super().__init__()
        self.known_functions["ArraySize"] = "len"
        self.printmethod = "_tensorflow_code"
