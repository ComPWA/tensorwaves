"""Generate code that is optimized for the types of the arguments of a function."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._complex import split_complex_numbers
from ._generate import Program

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import sympy as sp


class SpecializedFunction:
    """Lambdified expression that is optimized for the types of its arguments.

    Whether an argument is complex or an array is only known once the function is
    called. An implementation is therefore generated for each combination of types that
    occurs. JAX and TensorFlow only do so when they trace the function.

    :param expression: The expression to evaluate. Its free symbols have to be contained
        in ``symbols``.
    :param symbols: The symbols that represent the arguments.
    :param generate: Creates an implementation from a program that is optimized for one
        combination of types. This has to be a function that can be pickled.
    """

    def __init__(
        self,
        expression: sp.Expr,
        symbols: Sequence[sp.Basic],
        generate: Callable[[Program], Callable],
    ) -> None:
        self.__name__ = self.__qualname__ = "_lambdifygenerated"
        self.__expression = expression
        self.__symbols = tuple(symbols)
        self.__generate = generate
        self.__implementations: dict[tuple[tuple[bool, bool], ...], Callable] = {}

    def __reduce__(self) -> tuple:
        """Leave out the implementations, because they cannot be pickled."""
        return type(self), (self.__expression, self.__symbols, self.__generate)

    def __call__(self, *args: Any) -> Any:
        kinds = tuple((_is_complex(x), _is_scalar(x)) for x in args)
        return self.__specialize(kinds)(*args)

    def create_default(self) -> Callable:
        """Get the implementation for arrays of real numbers."""
        return self.__specialize(((False, False),) * len(self.__symbols))

    def __specialize(self, kinds: tuple[tuple[bool, bool], ...]) -> Callable:
        if kinds not in self.__implementations:
            symbols = list(zip(self.__symbols, kinds, strict=True))
            assignments, result = split_complex_numbers(
                self.__expression,
                complex_symbols=[s for s, (is_complex, _) in symbols if is_complex],
                scalar_symbols=[s for s, (_, is_scalar) in symbols if is_scalar],
            )
            program = Program(self.__symbols, assignments, result)
            self.__implementations[kinds] = self.__generate(program)
        return self.__implementations[kinds]


def _is_complex(value: Any) -> bool:
    """Check the type of a number or of an array of any backend.

    >>> import numpy as np
    >>> _is_complex(1j), _is_complex(np.ones(2)), _is_complex(np.ones(2, "complex64"))
    (True, False, True)
    """
    return isinstance(value, complex) or "complex" in str(getattr(value, "dtype", ""))


def _is_scalar(value: Any) -> bool:
    shape = getattr(value, "shape", ())
    return getattr(shape, "rank", len(shape) if isinstance(shape, tuple) else None) == 0
