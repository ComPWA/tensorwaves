from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, TypeVar

from sympy.printing.numpy import NumPyPrinter

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Iterable

    import sympy as sp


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

    def _print_Pow(self, expr: sp.Pow, rational: bool = False) -> str:  # ruff:ignore[non-lowercase-function-name]
        """Print integer powers as multiplications.

        TensorFlow otherwise computes powers of complex numbers with logarithms and
        trigonometric functions, also if they are compiled with XLA.
        """
        exponent = expr.exp
        if exponent.is_Number and exponent.is_finite and exponent == int(exponent):
            exponent = int(exponent)
            if exponent not in {0, 1}:
                return f"integer_power({self._print(expr.base)}, {exponent})"
        return super()._print_Pow(expr, rational=rational)


def integer_power(base: Any, exponent: int) -> Any:
    """Compute an integer power through repeated squaring.

    >>> integer_power(2.0, 5), integer_power(2.0, -2)
    (32.0, 0.25)
    """
    if exponent == 0:
        return base**0
    result = base
    remainder = abs(exponent) - 1
    while remainder:
        if remainder % 2:
            result = result * base  # ruff:ignore[non-augmented-assignment]
        base = base * base  # ruff:ignore[non-augmented-assignment]
        remainder //= 2
    return 1 / result if exponent < 0 else result
