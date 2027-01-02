"""Express mathematical expressions in terms of computational functions."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import attrs
from attrs import field, frozen

from tensorwaves.function._parameters import validate_parameter_names
from tensorwaves.interface import (
    Array,
    Function,
    FunctionInput,
    ParameterType,
    ParameterValue,
    ParametrizedFunction,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Mapping


def _all_str(
    _: PositionalArgumentFunction, __: attrs.Attribute, value: Iterable[str]
) -> None:
    if not all(isinstance(s, str) for s in value):
        msg = f"Not all arguments are of type {str.__name__}"
        raise TypeError(msg)


def _all_unique(
    _: PositionalArgumentFunction, __: attrs.Attribute, value: Iterable[str]
) -> None:
    argument_names = list(value)
    if len(set(argument_names)) != len(argument_names):
        duplicate_arguments = []
        for arg_name in argument_names:
            n_occurrences = argument_names.count(arg_name)
            if n_occurrences > 1:
                duplicate_arguments.append(arg_name)
        msg = f"There are duplicate argument names: {sorted(set(duplicate_arguments))}"
        raise ValueError(msg)


def _validate_arguments(
    instance: PositionalArgumentFunction, _: attrs.Attribute, value: Callable
) -> None:
    if not callable(value):
        msg = "Function is not callable"
        raise TypeError(msg)
    n_args = len(instance.argument_order)
    signature = inspect.signature(value)
    if len(signature.parameters) != n_args:
        if len(signature.parameters) == 1:
            parameter = next(iter(signature.parameters.values()))
            if parameter.kind == parameter.VAR_POSITIONAL:
                return
        msg = (
            f"Lambdified function expects {len(signature.parameters)} arguments, but"
            f" {n_args} sorted arguments were provided."
        )
        raise ValueError(msg)


def _to_tuple(argument_order: Iterable[str]) -> tuple[str, ...]:
    return tuple(argument_order)


@frozen
class PositionalArgumentFunction(Function[FunctionInput, Array]):
    """Wrapper around a function with positional arguments.

    This class provides a :meth:`~.Function.__call__` that can take a `.DataSample` for
    a function with `positional arguments
    <https://docs.python.org/3/glossary.html#term-positional-argument>`_. Its
    :attr:`argument_order` redirect the keys in the `.DataSample` to the argument
    positions in its underlying :attr:`function`.

    .. seealso::

        :func:`.create_function`
    """

    function: Callable[..., Array] = field(validator=_validate_arguments)
    """A function with positional arguments only."""
    argument_order: tuple[str, ...] = field(
        converter=_to_tuple, validator=[_all_str, _all_unique]
    )
    """Ordered labels for each positional argument."""
    backend: str | None = None
    """Name of the computational backend that :attr:`function` was compiled for."""

    def __call__(self, data: FunctionInput, /) -> Array:
        args = [data[var_name] for var_name in self.argument_order]
        return self.function(*args)


class ParametrizedBackendFunction(ParametrizedFunction[FunctionInput, Array]):
    """Implements `.ParametrizedFunction` for a specific computational back-end.

    Arrays of parameter values need an additional axis, so that they broadcast against
    the events in the `.DataSample`. The result has one row per parameter value.

    >>> import numpy as np
    >>> function = ParametrizedBackendFunction(
    ...     lambda a, x: a * x,
    ...     argument_order=("a", "x"),
    ...     parameters={"a": 1.0},
    ... )
    >>> data = {"x": np.array([1.0, 2.0, 3.0])}
    >>> a_values = np.array([1.0, 10.0])
    >>> function(data, {"a": a_values[:, None]}).tolist()
    [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]

    .. seealso::

        :func:`.create_parametrized_function`
    """

    def __init__(
        self,
        function: Callable[..., Array],
        argument_order: Iterable[str],
        parameters: Mapping[str, ParameterValue],
        backend: str | None = None,
    ) -> None:
        self.__function = PositionalArgumentFunction(function, argument_order, backend)
        self.__parameters = dict(parameters)
        self._compilation_cache: dict[Hashable, Callable] = {}
        """JIT-compiled estimator derivatives for this function.

        Filled by the `.estimator` module and shared with functions created through
        :meth:`with_parameters`, so that new estimators do not trigger a recompilation.
        Stored per instance, so that the garbage collector can release the compiled code
        once these functions are no longer in use.
        """

    def __call__(
        self,
        data: FunctionInput,
        /,
        parameters: Mapping[str, ParameterType] | None = None,
    ) -> Array:
        extended_data: dict = {**data, **self.__parameters}
        if parameters is not None:
            self.__validate_parameters(parameters)
            extended_data.update(parameters)
        return self.__function(extended_data)

    @property
    def function(self) -> Callable[..., Array]:
        return self.__function.function

    @property
    def argument_order(self) -> tuple[str, ...]:
        return self.__function.argument_order

    @property
    def backend(self) -> str | None:
        return self.__function.backend

    @property
    def parameters(self) -> dict[str, ParameterValue]:
        return dict(self.__parameters)

    def with_parameters(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> ParametrizedBackendFunction:
        self.__validate_parameters(parameters)
        new_function = ParametrizedBackendFunction(
            function=self.function,
            argument_order=self.argument_order,
            parameters={**self.__parameters, **parameters},
            backend=self.backend,
        )
        new_function._compilation_cache = self._compilation_cache
        return new_function

    def __validate_parameters(self, parameters: Mapping[str, ParameterType]) -> None:
        validate_parameter_names(parameters)
        over_defined = set(parameters) - set(self.__parameters)
        if over_defined:
            sep = "\n    "
            parameter_listing = f"{sep}".join(sorted(self.__parameters))
            msg = (
                f"Parameters {over_defined} do not exist in function arguments."
                f" Expecting one of:{sep}{parameter_listing}"
            )
            raise ValueError(msg)


def get_source_code(function: Function) -> str:
    """Get the backend source code used to compile this function.

    If the code depends on the types of the arguments, this is the code for arrays of
    real numbers.

    >>> import sympy as sp
    >>> from tensorwaves.function.sympy import create_function
    >>> x, y = sp.symbols("x y")
    >>> expr = x**2 + y**2
    >>> func = create_function(expr, backend="jax", use_cse=False)
    >>> src = get_source_code(func)
    >>> print(src.strip())
    def _lambdifygenerated(x, y):
        return x**2 + y**2
    """
    if subfunction := getattr(function, "function", None):
        function = subfunction
    if callable(function):
        function = inspect.unwrap(function)
        create_default = getattr(function, "create_default", None)
        return inspect.getsource(create_default() if create_default else function)
    msg = (
        f"Cannot get source code for {Function.__name__} type {type(function).__name__}"
    )
    raise NotImplementedError(msg)
