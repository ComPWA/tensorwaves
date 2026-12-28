"""The `.data` module takes care of data generation."""

from __future__ import annotations

import logging

import numpy as np
from tqdm.auto import tqdm

from tensorwaves.interface import (
    Array,
    DataGenerator,
    DataSample,
    DataTransformer,
    FloatArray,
    Function,
    RealNumberGenerator,
)

from ._data_sample import finalize_progress_bar
from ._event_pool import create_event_pool, get_maximum, get_real_part
from .phasespace import PhaseSpaceGenerator as PhaseSpaceGenerator
from .phasespace import WeightedPhaseSpaceGenerator as WeightedPhaseSpaceGenerator
from .rng import JAXUniformRNG as JAXUniformRNG
from .rng import NumpyUniformRNG as NumpyUniformRNG
from .rng import TFUniformRealNumberGenerator as TFUniformRealNumberGenerator
from .rng import UniformRNG as UniformRNG
from .transform import IdentityTransformer as IdentityTransformer
from .transform import SympyDataTransformer as SympyDataTransformer

_LOGGER = logging.getLogger(__name__)


class NumpyDomainGenerator(DataGenerator):
    """Generate a uniform `.DataSample` as a domain for a `.Function`.

    Args:
        boundaries: A mapping of the keys in the `.DataSample` that is to be
            generated. The boundaries have to be a `tuple` of a minimum and a maximum
            value that define the range for each key in the `.DataSample`.
    """

    def __init__(self, boundaries: dict[str, tuple[float, float]]) -> None:
        self.__boundaries = boundaries

    def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
        return {
            var_name: rng(size, min_value, max_value)
            for var_name, (min_value, max_value) in self.__boundaries.items()
        }


class IntensityDistributionGenerator(DataGenerator):
    """Generate an hit-and-miss `.DataSample` distribution for a `.Function`.

    Args:
        domain_generator: A `.DataGenerator` that can be used to generate a
            **domain** `.DataSample` over which to evaluate the ``function``.

        function: An **intensity** `.Function` with which the output
            distribution `.DataSample` is generated using a :ref:`hit-and-miss strategy
            <usage/basics:Hit & miss>`.

        domain_transformer: Optional `.DataTransformer` that can convert a generated
            **domain** `.DataSample` to a `.DataSample` that the ``function`` can take
            as input.

        bunch_size: Size of a bunch that is generated during a hit-and-miss
            iteration.

    If a `.PhaseSpaceGenerator` or `.WeightedPhaseSpaceGenerator` has the same backend
    as the ``domain_transformer``, or as the ``function`` if there is no transformer,
    the four-momenta are passed on as arrays of that backend. Otherwise, or if the
    backends are unknown, they are first converted to NumPy.

    The generated sample consists of JAX or TensorFlow arrays if both the four-momenta
    and the intensities that the ``function`` returns are arrays of that backend. The
    events then stay on the GPU if there is one. In all other cases, the generated
    sample consists of NumPy arrays.
    """

    def __init__(
        self,
        domain_generator: DataGenerator,
        function: Function[DataSample, FloatArray],
        domain_transformer: DataTransformer | None = None,
        bunch_size: int = 50_000,
    ) -> None:
        self.__domain_generator = domain_generator
        if domain_transformer is not None:
            self.__domain_transformer = domain_transformer
        else:
            self.__domain_transformer = IdentityTransformer()
        self.__function = function
        self.__bunch_size = bunch_size

    def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
        if size <= 0:
            return {}
        progress_bar = tqdm(
            total=size,
            desc="Generating intensity-based sample",
            disable=_LOGGER.level > logging.WARNING,
        )
        pool = None
        current_max_intensity = 0.0
        while pool is None or len(pool) < size:
            domain = self.__generate_domain(rng)
            intensities = get_real_part(
                self.__function(self.__domain_transformer(domain))
            )
            bunch_max = get_maximum(intensities)
            if pool is None:
                pool = create_event_pool(domain, intensities, size)
            if bunch_max > current_max_intensity:
                current_max_intensity = 1.05 * bunch_max
                if len(pool) > 0:
                    _LOGGER.info(
                        f"Processed bunch maximum of {bunch_max} is over"
                        f" current maximum {current_max_intensity}. Restarting"
                        " generation!"
                    )
                    pool.clear()
                    # reset progress bar
                    progress_bar.update(n=-progress_bar.n)
                    continue
            random_intensities = rng(
                size=self.__bunch_size, max_value=current_max_intensity
            )
            pool.add(domain, random_intensities, domain.get("weights", 1), intensities)
            progress_bar.update(n=len(pool) - progress_bar.n)
        finalize_progress_bar(progress_bar)
        return pool.get_events(size)

    def __generate_domain(self, rng: RealNumberGenerator) -> DataSample:
        """Keep the domain on a GPU if the next function uses the same backend."""
        generator = self.__domain_generator
        domain = _generate_without_progress_bar(generator, self.__bunch_size, rng)
        if (
            isinstance(generator, PhaseSpaceGenerator | WeightedPhaseSpaceGenerator)
            and generator.backend != self.__get_input_backend()
        ):
            return {key: _to_writable_columns(array) for key, array in domain.items()}
        return domain

    def __get_input_backend(self) -> str | None:
        """Get the backend of the functions that take the domain as input."""
        transformer = self.__domain_transformer
        if isinstance(transformer, IdentityTransformer):
            return getattr(self.__function, "backend", None)
        if isinstance(transformer, SympyDataTransformer):
            functions = transformer.functions.values()
            backends = {getattr(function, "backend", None) for function in functions}
            if len(backends) == 1:
                return backends.pop()
        return None


def _to_writable_columns(array: Array) -> np.ndarray:
    """Copy to a NumPy array that PyTorch can use without copying it for each function.

    JAX and TensorFlow expose their memory as read-only NumPy arrays, which PyTorch
    cannot share. Column-major order keeps each four-momentum component contiguous.
    """
    return np.array(array, order="F")


def _generate_without_progress_bar(
    domain_generator: DataGenerator, bunch_size: int, rng: RealNumberGenerator
) -> DataSample:
    # https://github.com/ComPWA/tensorwaves/issues/395
    show_progress = getattr(domain_generator, "show_progress", None)
    if show_progress is not None:
        domain_generator.show_progress = False  # ty:ignore[missing-attribute]
    domain = domain_generator.generate(bunch_size, rng)
    if show_progress is not None:
        domain_generator.show_progress = show_progress  # ty:ignore[missing-attribute]
    return domain
