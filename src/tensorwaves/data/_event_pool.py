"""Hit-and-miss selection and accumulation of events for each type of array."""
# cspell:ignore argnums

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from ._data_sample import (
    get_number_of_events,
    merge_events,
    select_events,
    select_to_numpy,
    to_numpy,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from tensorwaves.interface import DataSample


def create_event_pool(domain: DataSample, weights: Any, size: int) -> EventPool:
    """Create a pool that keeps the array type if the domain and weights share it."""
    arrays = [*domain.values(), weights]
    jax = sys.modules.get("jax")
    if jax is not None and all(isinstance(array, jax.Array) for array in arrays):
        return JAXEventPool(size)
    tf = sys.modules.get("tensorflow")
    if tf is not None and all(tf.is_tensor(array) for array in arrays):
        return TensorFlowEventPool()
    return NumpyEventPool()


class EventPool(ABC):
    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def add(self, events: DataSample, thresholds: Any, *weights: Any) -> None:
        """Add the events for which the product of the weights exceeds the threshold."""

    @abstractmethod
    def clear(self) -> None: ...

    @abstractmethod
    def get_events(self, size: int) -> DataSample:
        """Get the first events in the pool."""


class NumpyEventPool(EventPool):
    """Converts to NumPy, but only converts the four-momenta of selected events."""

    def __init__(self) -> None:
        self.__events: DataSample = {}

    def __len__(self) -> int:
        return get_number_of_events(self.__events)

    def add(self, events: DataSample, thresholds: Any, *weights: Any) -> None:
        product = _multiply(to_numpy(weight) for weight in weights)
        selected = select_to_numpy(events, mask=product > to_numpy(thresholds))
        self.__events = merge_events(self.__events, selected)

    def clear(self) -> None:
        self.__events = {}

    def get_events(self, size: int) -> DataSample:
        return select_events(self.__events, selector=slice(None, size))


class JAXEventPool(EventPool):
    """Writes events to a buffer of fixed size, so that JAX compiles only once."""

    def __init__(self, size: int) -> None:
        self.__size = size
        self.__buffer: dict[str, Any] = {}
        self.__n_events = 0

    def __len__(self) -> int:
        return self.__n_events

    def add(self, events: DataSample, thresholds: Any, *weights: Any) -> None:
        import jax.numpy as jnp  # ruff:ignore[import-outside-top-level]

        if not self.__buffer:
            self.__buffer = {
                key: jnp.zeros(
                    (self.__size + len(array), *array.shape[1:]), array.dtype
                )
                for key, array in events.items()
            }
        self.__buffer, n_selected = _get_jax_append_function()(
            self.__buffer, self.__n_events, dict(events), thresholds, weights
        )
        self.__n_events += int(n_selected)

    def clear(self) -> None:
        self.__n_events = 0

    def get_events(self, size: int) -> DataSample:
        n_events = min(size, self.__n_events)
        return select_events(self.__buffer, selector=slice(None, n_events))


@cache
def _get_jax_append_function() -> Callable[..., tuple[dict[str, Any], Any]]:
    import jax  # ruff:ignore[import-outside-top-level]
    import jax.numpy as jnp  # ruff:ignore[import-outside-top-level]

    def append(
        buffer: dict[str, Any],
        offset: int,
        events: dict[str, Any],
        thresholds: Any,
        weights: tuple[Any, ...],
    ) -> tuple[dict[str, Any], Any]:
        mask = _multiply(weights) > thresholds
        (indices,) = jnp.nonzero(mask, size=len(mask), fill_value=0)
        buffer = {
            key: jax.lax.dynamic_update_slice_in_dim(
                array, events[key][indices], offset, axis=0
            )
            for key, array in buffer.items()
        }
        return buffer, mask.sum()

    return jax.jit(append, donate_argnums=0)


class TensorFlowEventPool(EventPool):
    def __init__(self) -> None:
        self.__bunches: list[DataSample] = []
        self.__n_events = 0

    def __len__(self) -> int:
        return self.__n_events

    def add(self, events: DataSample, thresholds: Any, *weights: Any) -> None:
        import tensorflow as tf  # ruff:ignore[import-outside-top-level]

        product = _multiply(tf.cast(weight, tf.float64) for weight in weights)
        (indices,) = tf.unstack(
            tf.where(product > tf.cast(thresholds, tf.float64)), axis=1
        )
        self.__bunches.append({
            key: tf.gather(array, indices) for key, array in events.items()
        })
        self.__n_events += len(indices)

    def clear(self) -> None:
        self.__bunches = []
        self.__n_events = 0

    def get_events(self, size: int) -> DataSample:
        import tensorflow as tf  # ruff:ignore[import-outside-top-level]

        if not self.__bunches:
            return {}
        merged_events: dict[str, Any] = {
            key: tf.concat([bunch[key] for bunch in self.__bunches], axis=0)
            for key in self.__bunches[0]
        }
        return select_events(merged_events, selector=slice(None, size))


def get_maximum(array: Any) -> float:
    """Get the maximum, computed on the device of the array where possible."""
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(array, jax.Array):
        return float(array.max())
    tf = sys.modules.get("tensorflow")
    if tf is not None and tf.is_tensor(array):
        return float(tf.reduce_max(array))
    return float(np.max(to_numpy(array)))


def get_real_part(intensities: Any) -> Any:
    """Drop the imaginary part, which is zero up to rounding errors.

    Intensities have a complex data type if the function computes them as a product of
    an amplitude and its complex conjugate.
    """
    tf = sys.modules.get("tensorflow")
    if tf is not None and tf.is_tensor(intensities):
        return tf.math.real(intensities)
    return np.real(intensities)


def _multiply(factors: Any) -> Any:
    product, *others = factors
    for factor in others:
        product = product * factor  # ruff:ignore[non-augmented-assignment]
    return product
