"""Configure optional computational backends."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

Precision = Literal["float32", "float64"]


def configure(
    *,
    jax_precision: Precision | None = None,
    tensorflow_precision: Precision | None = None,
    torch_precision: Precision | None = None,
) -> None:
    """Set the precision used by computational backends.

    Call this function before creating backend arrays or TensorWaves functions. By
    default, TensorWaves uses 64-bit precision for JAX, TensorFlow, and PyTorch.
    TensorWaves respects ``JAX_ENABLE_X64`` if ``jax_precision`` is not specified.
    """
    _validate_precision("jax_precision", jax_precision)
    _validate_precision("tensorflow_precision", tensorflow_precision)
    _validate_precision("torch_precision", torch_precision)
    if jax_precision is not None:
        _jax_config.precision = jax_precision
        _configure_imported_module("jax", _set_jax_precision, jax_precision)
    if tensorflow_precision is not None:
        _tensorflow_config.precision = tensorflow_precision
        _configure_imported_module(
            "tensorflow", _set_tensorflow_precision, tensorflow_precision
        )
    if torch_precision is not None:
        _torch_config.precision = torch_precision
        _configure_imported_module("torch", _set_torch_precision, torch_precision)


def _validate_precision(name: str, precision: object) -> None:
    if precision is not None and precision not in get_args(Precision):
        msg = f"{name} must be 'float32', 'float64', or None"
        raise ValueError(msg)


def initialize(backend: Literal["jax", "tensorflow", "torch"]) -> None:
    """Import a backend and apply the precision that TensorWaves uses for it.

    TensorWaves does this automatically when it first creates a function or estimator
    for a backend, but not when it only generates random numbers. Call this function
    before using a backend directly, for instance to create arrays or to inspect its
    precision, if TensorWaves may not have initialized it yet.

    Only the first initialization of each backend has an effect. It overrides a
    precision that was set through the backend itself, such as with
    ``jax.config.update()``. Use `configure` to select a different precision.
    """
    from tensorwaves.function._backend import raise_missing_module_error  # ruff:ignore[import-outside-top-level]

    if backend == "jax":
        try:
            _initialize_jax()
        except ImportError:
            raise_missing_module_error("jax", extras_require="jax")
    elif backend == "tensorflow":
        try:
            _initialize_tensorflow()
        except ImportError:
            raise_missing_module_error("tensorflow", extras_require="tf")
    elif backend == "torch":
        try:
            _initialize_torch()
        except ImportError:
            raise_missing_module_error("torch", extras_require="torch")
    else:
        msg = f"backend must be 'jax', 'tensorflow', or 'torch', not {backend!r}"
        raise ValueError(msg)


def _configure_imported_module(
    module_name: str,
    set_precision: Callable[[ModuleType, Precision], None],
    precision: Precision,
) -> None:
    """Set the precision on a backend that has already been imported.

    A backend that has not been imported yet is configured on first use, so that
    :func:`configure` never triggers a backend import itself.
    """
    module = sys.modules.get(module_name)
    if module is not None:
        set_precision(module, precision)


def _initialize_jax() -> ModuleType:
    jax = import_module("jax")

    if not _jax_config.initialized:
        precision = _jax_config.precision
        if precision is None:
            precision = _precision_from_flag(os.environ.get("JAX_ENABLE_X64", "1"))
        _set_jax_precision(jax, precision)
        os.environ["XLA_FLAGS"] = _raise_fusion_limit(os.environ.get("XLA_FLAGS", ""))
        _jax_config.initialized = True
    return jax


def _raise_fusion_limit(xla_flags: str) -> str:
    """Allow XLA to fuse functions with many parameters into one loop over the events.

    By default, XLA stops fusing operations on CPU if the resulting loop takes too many
    arguments. It then writes each intermediate result to memory, which makes amplitude
    models with tens of parameters more than ten times slower for large data samples.
    XLA reads these flags when JAX initializes its backend, so they have no effect if
    JAX has already been used for a computation. Existing backend options are respected.

    >>> _raise_fusion_limit("")
    '--xla_backend_extra_options=xla_cpu_max_fusion_operands=1000'
    >>> _raise_fusion_limit("--xla_dump_to=/tmp/xla")
    '--xla_dump_to=/tmp/xla --xla_backend_extra_options=xla_cpu_max_fusion_operands=1000'
    >>> _raise_fusion_limit("--xla_backend_extra_options=some_option=1")
    '--xla_backend_extra_options=some_option=1'
    """
    if "--xla_backend_extra_options" in xla_flags:
        return xla_flags
    option = "--xla_backend_extra_options=xla_cpu_max_fusion_operands=1000"
    return f"{xla_flags} {option}".strip()


def _set_jax_precision(jax: ModuleType, precision: Precision) -> None:
    jax.config.update("jax_enable_x64", precision == "float64")


def _precision_from_flag(value: str) -> Precision:
    """Interpret a JAX-style boolean environment variable value.

    >>> _precision_from_flag("1"), _precision_from_flag("false")
    ('float64', 'float32')
    """
    return "float64" if value.strip().lower() in {"1", "true", "yes"} else "float32"


def _initialize_tensorflow() -> ModuleType:
    tf = import_module("tensorflow")

    if not _tensorflow_config.initialized:
        _set_tensorflow_precision(tf, _tensorflow_precision())
        _tensorflow_config.initialized = True
    return tf


def _set_tensorflow_precision(tensorflow: ModuleType, precision: Precision) -> None:
    tensorflow.experimental.numpy.experimental_enable_numpy_behavior(
        prefer_float32=precision == "float32"
    )


def _tensorflow_precision() -> Precision:
    return _tensorflow_config.precision or "float64"


def _initialize_torch() -> ModuleType:
    torch = import_module("torch")

    if not _torch_config.initialized:
        _set_torch_precision(torch, _torch_config.precision or "float64")
        _torch_config.initialized = True
    return torch


def _set_torch_precision(torch: ModuleType, precision: Precision) -> None:
    torch.set_default_dtype(getattr(torch, precision))


@dataclass
class _JaxConfig:
    precision: Precision | None = None
    initialized: bool = False


@dataclass
class _TensorFlowConfig:
    precision: Precision | None = None
    initialized: bool = False


@dataclass
class _TorchConfig:
    precision: Precision | None = None
    initialized: bool = False


_jax_config = _JaxConfig()
_tensorflow_config = _TensorFlowConfig()
_torch_config = _TorchConfig()
