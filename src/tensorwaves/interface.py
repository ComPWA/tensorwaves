"""Defines top-level interface of tensorwaves."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Generic, TypeAlias, overload

import attrs
import numpy as np
from attrs import field, frozen
from attrs.validators import instance_of, optional

if sys.version_info >= (3, 13):
    from typing import TypeVar
else:
    from typing_extensions import TypeVar  # https://peps.python.org/pep-0696

if TYPE_CHECKING:  # pragma: no cover
    from IPython.lib.pretty import PrettyPrinter


InputType = TypeVar("InputType", contravariant=True)  # ruff: ignore[type-name-incorrect-variance]
"""The argument type of a :meth:`.Function.__call__`."""
OutputType = TypeVar("OutputType")
"""The return type of a :meth:`.Function.__call__`."""


class Function(ABC, Generic[InputType, OutputType]):
    """Generic representation of a mathematical function.

    Representation of a `mathematical function
    <https://en.wikipedia.org/wiki/Function_(mathematics)>`_ that computes `.OutputType`
    values (co-domain) for a given set of `.InputType` values (domain). Examples of
    `Function` are `ParametrizedFunction`, `Estimator` and `DataTransformer`.

    .. automethod:: __call__
    """

    @abstractmethod
    def __call__(self, data: InputType, /) -> OutputType: ...


ScalarT = TypeVar("ScalarT", bound=np.generic, default=Any)
"""The scalar type (dtype) of an `Array`."""
Array: TypeAlias = np.ndarray[Any, np.dtype[ScalarT]]
"""Type representing numerical arrays.

The alias is generic in its scalar type, so `Array` is dtype-agnostic, while
`FloatArray` narrows to an array of floats.
"""
FloatArray: TypeAlias = Array[np.floating]
"""An `Array` of real-valued numbers."""
DataSample = dict[str, Array]
"""Mapping of variable names to a sequence of data points, used by `Function`."""
ParameterValue = complex | float
"""Allowed types for scalar parameter values."""
ParameterType = ParameterValue | Array
"""Types for parameter values in an evaluation, including arrays of values.

An array of parameter values represents several parameter points that are evaluated in
one call through `broadcasting
<https://numpy.org/doc/stable/user/basics.broadcasting.html>`_ against the event axis of
a `.DataSample`. This can be used to propagate fit uncertainties by evaluating over e.g.
bootstrapped parameter samples.

A single call avoids the overhead of a Python loop. This helps most on a GPU, or on a
CPU with small data samples. Memory use scales with the number of parameter points times
the number of events, so split sets of parameter points that do not fit in memory. On a
CPU, smaller chunks can also be faster for large data samples.
"""
FunctionInput: TypeAlias = Mapping[str, ParameterType]
"""Input for functions that are created from an expression.

This is a wider, read-only variant of `DataSample`: any `DataSample` is a valid input,
but values may also be scalars, which are broadcast against the arrays.
"""


class ParametrizedFunction(Function[InputType, OutputType]):
    """Interface of a callable function with parameters.

    A `ParametrizedFunction` identifies certain variables in a mathematical expression
    as **parameters**. Remaining variables are considered **domain variables**. Domain
    variables are the first argument of the evaluation (see
    :func:`~ParametrizedFunction.__call__`), while parameter values can be passed as the
    second argument. Parameter values that are not provided at the call fall back to the
    default values in :attr:`parameters`. A `ParametrizedFunction` is immutable: a call
    never affects later calls, which makes it thread-safe and safe to trace for JIT
    compilers like ``jax.jit``. Use :meth:`with_parameters` to create a new function
    with different default parameter values.

    .. automethod:: __call__
    """

    @abstractmethod
    def __call__(
        self,
        data: InputType,
        /,
        parameters: Mapping[str, ParameterType] | None = None,
    ) -> OutputType:
        """Evaluate the function over ``data`` for these parameter values.

        Given parameter values are merged with the defaults in :attr:`parameters` for
        this evaluation only. Parameter values may be arrays, as long as they broadcast
        against the event arrays in ``data`` (see `.ParameterType`). An array of ``p``
        parameter values therefore needs the shape ``(p, 1)``. An `Estimator` takes the
        shape ``(p,)`` instead and adds the event axis itself.
        """

    @property
    @abstractmethod
    def parameters(self) -> dict[str, ParameterValue]:
        """`dict` of default parameter values."""

    @abstractmethod
    def with_parameters(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> ParametrizedFunction[InputType, OutputType]:
        """Create a new function with updated default parameter values."""


class DataTransformer(Function[DataSample, DataSample]):
    """Transform one `.DataSample` into another `.DataSample`.

    This changes the keys and values of the input `.DataSample` to a specific output
    `.DataSample` structure.
    """


class Estimator(Function[Mapping[str, ParameterType], float | FloatArray]):
    """Estimator for discrepancy model and data.

    See the :mod:`.estimator` module for different implementations of this interface.

    .. automethod:: __call__
    """

    @overload
    def __call__(self, parameters: Mapping[str, ParameterValue], /) -> float: ...
    @overload
    def __call__(self, parameters: Mapping[str, Array], /) -> FloatArray: ...
    @overload
    def __call__(
        self, parameters: Mapping[str, ParameterType], /
    ) -> float | FloatArray: ...
    @abstractmethod
    def __call__(
        self, parameters: Mapping[str, ParameterType], /
    ) -> float | FloatArray:
        """Compute estimator value for this combination of parameter values.

        Parameter values may be one-dimensional arrays of shape ``(p,)``, in which case
        the estimator returns an array of ``p`` estimator values, one for each parameter
        point (see `.ParameterType`).
        """

    @abstractmethod
    def gradient(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> dict[str, ParameterValue]:
        """Calculate gradient for given parameter mapping.

        In contrast to :meth:`.Estimator.__call__`, parameter values have to be scalars.
        """

    def hessian(self, parameters: Mapping[str, ParameterValue], /) -> FloatArray:
        """Calculate the matrix of second derivatives for given parameter mapping.

        Rows and columns follow the order of ``parameters``. A complex parameter takes
        up two consecutive rows and columns, for its real and its imaginary part. As for
        :meth:`gradient`, parameter values have to be scalars.

        Implementing this method is optional.
        """
        msg = f"{type(self).__name__} does not implement a Hessian"
        raise NotImplementedError(msg)


_PARAMETER_DICT_VALIDATOR = attrs.validators.deep_mapping(
    key_validator=instance_of(str),
    mapping_validator=instance_of(dict),
    value_validator=instance_of(ParameterValue.__args__),
)


@frozen
class FitResult:
    minimum_valid: bool = field(validator=instance_of(bool))
    execution_time: float = field(validator=instance_of(float))
    function_calls: int = field(validator=instance_of(int))
    estimator_value: float = field(validator=instance_of(float))
    parameter_values: dict[str, ParameterValue] = field(
        default=None, validator=_PARAMETER_DICT_VALIDATOR
    )
    parameter_errors: dict[str, ParameterValue] | None = field(
        default=None, validator=optional(_PARAMETER_DICT_VALIDATOR)
    )
    iterations: int | None = field(default=None, validator=optional(instance_of(int)))
    specifics: Any | None = field(default=None)
    """Any additional info provided by the specific optimizer.

    An instance returned by one of the implemented optimizers under the
    :mod:`.optimizer` module. Currently one of:

    - `iminuit.Minuit`
    - `scipy.optimize.OptimizeResult`

    This way, you can for instance get the correlation matrix from
    `iminuit.Minuit.covariance`. See also :ref:`amplitude-analysis:Covariance matrix`.
    """
    initial_parameters: dict[str, ParameterValue] | None = field(
        default=None, validator=optional(_PARAMETER_DICT_VALIDATOR)
    )
    """Parameter values from which the optimization started."""
    covariance: FloatArray | None = field(
        default=None,
        eq=attrs.cmp_using(eq=np.array_equal),
        validator=optional(instance_of(np.ndarray)),
    )
    """Covariance matrix of the parameters, if the optimizer provides one.

    Rows and columns follow the order of :attr:`initial_parameters`. As in
    :meth:`.Estimator.hessian`, a complex parameter takes up two consecutive rows and
    columns, for its real and its imaginary part.
    """

    @parameter_errors.validator
    def _check_parameter_errors(
        self, _: attrs.Attribute, value: dict[str, ParameterValue] | None
    ) -> None:
        if value is None:
            return
        for par_name in value:
            if par_name not in self.parameter_values:
                msg = f'No parameter value exists for parameter error "{par_name}"'
                raise ValueError(msg)

    def _repr_pretty_(self, p: PrettyPrinter, cycle: bool) -> None:
        class_name = type(self).__name__
        if cycle:  # ruff:ignore[too-many-nested-blocks]
            p.text(f"{class_name}(...)")
        else:
            with p.group(indent=1, open=f"{class_name}("):
                for attribute in attrs.fields(type(self)):
                    if attribute.name in {"covariance", "specifics"}:
                        continue
                    value = getattr(self, attribute.name)
                    if value != attribute.default:
                        p.breakable()
                        p.text(f"{attribute.name}=")
                        if isinstance(value, dict):
                            with p.group(indent=1, open="{"):
                                for key, val in value.items():
                                    p.breakable()
                                    p.pretty(key)  # ty:ignore[missing-attribute]
                                    p.text(": ")
                                    p.pretty(val)  # ty:ignore[missing-attribute]
                                    p.text(",")
                            p.breakable()
                            p.text("}")
                        else:
                            p.pretty(value)  # ty:ignore[missing-attribute]
                        p.text(",")
            p.breakable()
            p.text(")")

    def count_number_of_parameters(self, complex_twice: bool = False) -> int:
        """Compute the number of free parameters in a `.FitResult`.

        Args:
            complex_twice (bool): Count complex-valued parameters twice.
        """
        n_parameters = len(self.parameter_values)
        if complex_twice:
            complex_values = filter(
                lambda v: isinstance(v, complex),
                self.parameter_values.values(),
            )
            n_parameters += len(list(complex_values))
        return n_parameters


class Optimizer(ABC):
    """Optimize a fit model to a data set.

    See the :mod:`.optimizer` module for different implementations of this interface.
    """

    @abstractmethod
    def optimize(
        self,
        estimator: Estimator,
        initial_parameters: Mapping[str, ParameterValue],
    ) -> FitResult:
        """Execute optimization."""


class RealNumberGenerator(ABC):
    """Abstract class for generating real numbers within a certain range.

    Implementations can be found in the `tensorwaves.data` module.

    .. automethod:: __call__
    """

    @abstractmethod
    def __call__(
        self, size: int, min_value: float = 0.0, max_value: float = 1.0
    ) -> Array:
        """Generate random floats in the range [min_value, max_value)."""

    @property
    @abstractmethod
    def seed(self) -> int | None:
        """Random seed; `None` if you want indeterministic behavior."""

    @seed.setter
    @abstractmethod
    def seed(self, value: int | None) -> None:
        """Set random seed.

        Use `None` for indeterministic behavior.
        """


class DataGenerator(ABC):
    """Abstract class for generating a `.DataSample`."""

    @abstractmethod
    def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
        r"""Generate a `.DataSample` with ``size`` events.

        Returns:
            A `tuple` of a `.DataSample` with an array of weights.
        """
