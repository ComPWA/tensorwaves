"""Generate code that is optimized for the types of the arguments of a function."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from ._complex import split_complex_numbers

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import sympy as sp


class SpecializedFunction:
    """Lambdified expression that is optimized for the types of its arguments.

    Whether an argument is complex or an array is only known once the function is
    called. An implementation is therefore generated for each combination of types that
    occurs. JAX and TensorFlow only do so when they trace the function.

    :param create: Creates an implementation, given a function that finds common
        sub-expressions.
    :param symbols: The symbols that represent the arguments.
    """

    def __init__(
        self, create: Callable[[Callable], Callable], symbols: Sequence[sp.Basic]
    ) -> None:
        self.__name__ = self.__qualname__ = "_lambdifygenerated"
        self.__create = create
        self.__symbols = tuple(symbols)
        self.__implementations: dict[tuple[tuple[bool, bool], ...], Callable] = {}

    def __reduce__(self) -> tuple:
        """Leave out the implementations, because they cannot be pickled."""
        return type(self), (self.__create, self.__symbols)

    def __call__(self, *args: Any) -> Any:
        kinds = tuple((_is_complex(x), _is_scalar(x)) for x in args)
        return self.__specialize(kinds)(*args)

    def create_default(self) -> Callable:
        """Get the implementation for arrays of real numbers."""
        return self.__specialize(((False, False),) * len(self.__symbols))

    def __specialize(self, kinds: tuple[tuple[bool, bool], ...]) -> Callable:
        if kinds not in self.__implementations:
            symbols = list(zip(self.__symbols, kinds, strict=True))
            self.__implementations[kinds] = self.__create(
                partial(
                    split_complex_numbers,
                    complex_symbols=[s for s, (is_complex, _) in symbols if is_complex],
                    scalar_symbols=[s for s, (_, is_scalar) in symbols if is_scalar],
                )
            )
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
