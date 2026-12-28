"""The `.data` module takes care of data generation."""

from __future__ import annotations

import logging

from tqdm.auto import tqdm

from tensorwaves.interface import (
    DataGenerator,
    DataSample,
    DataTransformer,
    FloatArray,
    Function,
    RealNumberGenerator,
)

from ._data_sample import finalize_progress_bar
from ._event_pool import create_event_pool, get_maximum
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

        to_numpy: Set to `False` to select the events on the device where they were
            generated and to return them as arrays of the backend of the
            ``domain_generator``. This avoids copies if the sample is used on the same
            GPU, for instance in a fit. The backend has to be the same as that of the
            functions that take the domain as input.

    By default, the generated sample consists of NumPy arrays. If a
    `.WeightedPhaseSpaceGenerator` has the same backend as the ``domain_transformer``,
    or as the ``function`` if there is no transformer, its four-momenta stay on the GPU
    and only the selected events are converted to NumPy.
    """

    def __init__(
        self,
        domain_generator: DataGenerator,
        function: Function[DataSample, FloatArray],
        domain_transformer: DataTransformer | None = None,
        bunch_size: int = 50_000,
        *,
        to_numpy: bool = True,
    ) -> None:
        self.__domain_generator = domain_generator
        if domain_transformer is not None:
            self.__domain_transformer = domain_transformer
        else:
            self.__domain_transformer = IdentityTransformer()
        self.__function = function
        self.__bunch_size = bunch_size
        self.__to_numpy = to_numpy
        if not to_numpy:
            self.__check_backends()

    def __check_backends(self) -> None:
        generator_backend = getattr(self.__domain_generator, "backend", None)
        input_backend = self.__get_input_backend()
        if None in {generator_backend, input_backend}:
            return
        if generator_backend != input_backend:
            msg = (
                "Can only generate a sample without conversion to NumPy if the backends"
                f' are the same, but the domain generator uses "{generator_backend}" and'
                f' its output is passed to functions that use "{input_backend}"'
            )
            raise ValueError(msg)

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
            intensities = self.__function(self.__domain_transformer(domain))
            bunch_max = get_maximum(intensities)
            random_intensities = rng(size=self.__bunch_size, max_value=bunch_max)
            if pool is None:
                pool = create_event_pool(domain, size, to_numpy=self.__to_numpy)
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
            pool.add(domain, random_intensities, domain.get("weights", 1), intensities)
            progress_bar.update(n=len(pool) - progress_bar.n)
        finalize_progress_bar(progress_bar)
        return pool.get_events(size)

    def __generate_domain(self, rng: RealNumberGenerator) -> DataSample:
        """Keep the domain on a GPU if the next function uses the same backend."""
        generator = self.__domain_generator
        if not self.__to_numpy and isinstance(
            generator, PhaseSpaceGenerator | WeightedPhaseSpaceGenerator
        ):
            return generator._generate_on_device(self.__bunch_size, rng)  # ruff:ignore[private-member-access]
        if (
            isinstance(generator, WeightedPhaseSpaceGenerator)
            and generator.backend == self.__get_input_backend()
        ):
            return generator._generate_on_device(self.__bunch_size, rng)  # ruff:ignore[private-member-access]
        return _generate_without_progress_bar(generator, self.__bunch_size, rng)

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
