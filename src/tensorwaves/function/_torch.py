"""PyTorch functions that follow the conventions of NumPy.

Code that is printed for NumPy cannot be run with :mod:`torch` directly, because most of
its functions only accept tensors, whereas NumPy also accepts Python scalars. SymPy has
a PyTorch printer of its own, but that has the same limitation and does not support
classes that only define NumPy code, such as the Lorentz matrices of AmpForm.
"""

# cspell:ignore arccos arccosh arcsin arcsinh arctan arctanh jacrev logaddexp sinc
from __future__ import annotations

import math
import warnings
from functools import cache, reduce, wraps
from typing import TYPE_CHECKING, Any

import numpy as np

from tensorwaves.config import initialize

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import ParamSpec, TypeVar

    import torch

    P = ParamSpec("P")
    T = TypeVar("T")

_ELEMENT_WISE_FUNCTIONS = (
    "abs",
    "absolute",
    "angle",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "ceil",
    "cos",
    "cosh",
    "equal",
    "exp",
    "exp2",
    "expm1",
    "floor",
    "greater",
    "greater_equal",
    "heaviside",
    "hypot",
    "isfinite",
    "isnan",
    "less",
    "less_equal",
    "log",
    "log10",
    "log1p",
    "log2",
    "logaddexp",
    "logaddexp2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "maximum",
    "minimum",
    "not_equal",
    "real",
    "sin",
    "sinc",
    "sinh",
    "sqrt",
    "square",
    "tan",
    "tanh",
    "where",
)


@cache
def get_numpy_namespace() -> dict[str, Any]:
    """Collect the functions that can be used in a lambdified expression."""
    initialize("torch")
    import torch

    element_wise_functions = {
        **{
            name: getattr(torch.special, name)
            for name in torch.special.__all__
            if callable(getattr(torch.special, name))
        },
        **{name: getattr(torch, name) for name in _ELEMENT_WISE_FUNCTIONS},
        "conj": torch.conj_physical,
        "conjugate": torch.conj_physical,
        "imag": _imag,
        "mod": torch.remainder,
        "sign": torch.sgn,
    }
    return {
        **{name: accept_arrays(func) for name, func in element_wise_functions.items()},
        "array": array,
        "asarray": asarray,
        "e": math.e,
        "einsum": _einsum,
        "inf": math.inf,
        "linspace": torch.linspace,
        "mean": accept_arrays(torch.mean),
        "nan": math.nan,
        "ones": torch.ones,
        "pi": math.pi,
        "select": _select,
        "sum": accept_arrays(torch.sum),
        "zeros": torch.zeros,
    }


def accept_arrays(function: Callable[P, T]) -> Callable[P, T]:
    """Convert positional arguments to tensors before calling a function."""

    @wraps(function)
    def wrapped_function(*args: P.args, **kwargs: P.kwargs) -> T:
        return function(*map(asarray, args), **kwargs)

    return wrapped_function


class CompiledFunction:
    """Function that :func:`torch.compile` compiles once it is first called."""

    def __init__(self, function: Callable) -> None:
        import torch

        self.__function = function
        self.__compiled_function = torch.compile(function)

    def __reduce__(self) -> tuple:
        """Leave out the compiled code, because it cannot be pickled."""
        return type(self), (self.__function,)

    def __call__(self, *args: Any) -> Any:
        return self.__compiled_function(*map(asarray, args))


def asarray(value: Any) -> Any:
    """Convert a value to a tensor, sharing memory with NumPy arrays where possible.

    `None` and mappings, such as a `.DataSample`, are returned unchanged.

    >>> asarray(2)
    tensor(2)
    >>> asarray(np.arange(3)[::-1])
    tensor([2, 1, 0])
    """
    import torch

    if value is None or isinstance(value, (dict, torch.Tensor)):
        return value
    if isinstance(value, (bool, int, float, complex)):
        return torch.asarray(value)
    value = np.asarray(value)
    is_supported = value.flags.writeable and all(step >= 0 for step in value.strides)
    return torch.asarray(value if is_supported else value.copy())


def array(value: Any) -> torch.Tensor:
    """Copy a value to a new tensor, or stack a nested sequence of tensors.

    As opposed to NumPy, scalars are broadcast to the shape of the other elements.

    >>> array([[1.0, np.array([2.0, 3.0])]]).tolist()
    [[[1.0, 1.0], [2.0, 3.0]]]
    """
    import torch

    # Tensors that are created in inference mode cannot be used in a gradient
    with torch.inference_mode(mode=False):
        if isinstance(value, (list, tuple)):
            return torch.stack(torch.broadcast_tensors(*map(array, value)))
        return asarray(value).clone()


def differentiate(function: Callable[..., Any]) -> Callable[..., Any]:
    """Differentiate a real-valued function with respect to its first argument.

    PyTorch defines the gradient for a complex-valued parameter as ∂f/∂x + i∂f/∂y, so
    unlike with :func:`jax.grad`, it does not have to be conjugated.
    """
    import torch

    @torch.inference_mode(mode=False)
    def gradient(parameters: Mapping[str, Any], *args: Any) -> dict[str, Any]:
        tensors = {
            name: asarray(value).detach().requires_grad_()
            for name, value in parameters.items()
        }
        with torch.enable_grad():
            value = asarray(function(tensors, *args))
        if value.ndim != 0 or value.is_complex():
            msg = (
                "Gradient requires a function that returns a single real number, but"
                f" got shape {tuple(value.shape)} and data type {value.dtype}"
            )
            raise TypeError(msg)
        if not tensors or not value.requires_grad:
            return dict.fromkeys(tensors, 0.0)
        gradients = torch.autograd.grad(
            value, tuple(tensors.values()), allow_unused=True, materialize_grads=True
        )
        return {
            name: gradient.item()
            for name, gradient in zip(tensors, gradients, strict=True)
        }

    return gradient


def differentiate_along(
    function: Callable[[dict[str, Any]], Any],
    parameters: Mapping[str, Any],
    name: str,
    step: complex,
) -> torch.Tensor:
    """Compute the derivative of a function for a step in one of its parameters.

    This uses forward-mode differentiation, so the function can return an array.
    """
    import torch
    from torch.autograd import forward_ad

    _load_forward_mode()
    # Functions from torch.compile() do not support forward-mode differentiation
    with (
        torch.inference_mode(mode=False),
        torch.compiler.set_stance("force_eager"),
        forward_ad.dual_level(),
    ):
        tensors = {key: asarray(value).detach() for key, value in parameters.items()}
        tangent = torch.full_like(tensors[name], step)
        tensors[name] = forward_ad.make_dual(tensors[name], tangent)
        value, derivative = forward_ad.unpack_dual(asarray(function(tensors)))
        return torch.zeros_like(value) if derivative is None else derivative


@cache
def _load_forward_mode() -> None:
    """Hide a deprecation warning about the use of TorchScript within PyTorch itself.

    PyTorch emits it when it creates its first dual tensor.
    """
    import torch
    from torch.autograd import forward_ad

    with warnings.catch_warnings(), forward_ad.dual_level():
        warnings.filterwarnings("ignore", message=r"`torch\.jit\.script`")
        forward_ad.make_dual(torch.ones(1), torch.ones(1))


def create_hessian(
    function: Callable[..., Any], chunk_size: int | None
) -> Callable[..., np.ndarray]:
    """Create the Hessian of a function with respect to an array of coordinates.

    :param chunk_size: Number of rows to compute at a time. By default, this is one row
        on a CPU, which is faster for large data samples and needs much less memory. On
        other devices, all rows are computed at once by default.
    """
    import torch

    @torch.inference_mode(mode=False)
    def hessian(coordinates: np.ndarray, *args: Any) -> np.ndarray:
        tensor = asarray(coordinates)
        use_single_rows = chunk_size is None and tensor.device.type == "cpu"
        compute_hessian = torch.func.jacrev(
            torch.func.grad(lambda x: function(x, *args)),
            chunk_size=1 if use_single_rows else chunk_size,
        )
        # Functions from torch.compile() cannot be differentiated twice
        with torch.compiler.set_stance("force_eager"):
            return compute_hessian(tensor).detach().cpu().numpy()

    return hessian


def _einsum(subscripts: str, *operands: Any) -> torch.Tensor:
    import torch

    tensors = [asarray(operand) for operand in operands]
    dtype = reduce(torch.promote_types, (tensor.dtype for tensor in tensors))
    return torch.einsum(subscripts, *(tensor.to(dtype) for tensor in tensors))


def _imag(value: torch.Tensor) -> torch.Tensor:
    import torch

    return value.imag if value.is_complex() else torch.zeros_like(value)


def _select(
    conditions: Sequence[Any], choices: Sequence[Any], default: Any = 0
) -> torch.Tensor:
    import torch

    result = asarray(default)
    for condition, choice in reversed(list(zip(conditions, choices, strict=True))):
        result = torch.where(asarray(condition), asarray(choice), result)
    return result
