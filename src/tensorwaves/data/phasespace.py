"""Implementations of a `.DataGenerator` for four-momentum samples."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from tqdm.auto import tqdm

from tensorwaves.function._backend import raise_missing_module_error
from tensorwaves.interface import DataGenerator, DataSample, RealNumberGenerator

from ._data_sample import finalize_progress_bar
from ._event_pool import create_event_pool, get_maximum
from .rng import NumpyUniformRNG, TFUniformRealNumberGenerator, UniformRNG

if TYPE_CHECKING:
    from collections.abc import Mapping

    import tensorflow as tf

Backend = Literal["numpy", "tensorflow", "jax"]
"""Computational backend used by the phase space generators."""

_LOGGER = logging.getLogger(__name__)
_MAX_PHASESPACE_WEIGHT = 1.0
"""Upper bound of the normalized weights that `phasespace` generates."""

_BACKEND_EXTRAS: dict[str, tuple[str, str]] = {
    "numpy": ("numpy", ""),
    "tensorflow": ("tensorflow", "tf"),
    "jax": ("jax", "jax"),
}


class PhaseSpaceGenerator(DataGenerator):
    """Implements a phase space generator on top of `phasespace <https://phasespace.readthedocs.io>`_.

    :param initial_state_mass: Mass of the decaying state.
    :param final_state_masses: Masses keyed by final-state ID.
    :param bunch_size: Number of candidates generated per hit-and-miss iteration.
    :param adaptive_max_weight: Perform the hit-and-miss step against an estimate of the
        maximum weight instead of against the upper bound of the weights that
        ``phasespace`` guarantees. This bound is much larger than the weights that
        actually occur, especially for many final state particles, so the estimate
        accepts far more events per bunch. The maximum is estimated from the generated
        bunches with a margin of 5%. If a bunch contains a weight above the current
        estimate, the estimate is raised and the sample is generated anew, like in
        `.IntensityDistributionGenerator`. The generated distribution stays the same,
        but the events differ from those that are generated without this option for the
        same seed. See :doc:`/amplitude-analysis/phase-space`.
    :param backend: Computational backend used by `WeightedPhaseSpaceGenerator`.
    :param to_numpy: Set to `False` to select the events on the device of the
        ``backend`` and to return arrays of that ``backend``, which can be on a GPU.
    """

    def __init__(  # ruff:ignore[too-many-parameters]
        self,
        initial_state_mass: float,
        final_state_masses: Mapping[int, float],
        bunch_size: int = 50_000,
        *,
        adaptive_max_weight: bool = False,
        backend: Backend = "numpy",
        to_numpy: bool = True,
    ) -> None:
        self.__phsp_generator = WeightedPhaseSpaceGenerator(
            initial_state_mass, final_state_masses, backend=backend
        )
        self.__bunch_size = bunch_size
        self.__adaptive_max_weight = adaptive_max_weight
        self.__to_numpy = to_numpy
        # https://github.com/ComPWA/tensorwaves/issues/395
        self.show_progress = True

    @property
    def backend(self) -> Backend:
        return self.__phsp_generator.backend

    def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
        r"""Generate a `.DataSample` of phase space four-momenta.

        Returns:
            A `.DataSample` of **four-momenta** arrays of shape :math:`n \times 4`.

        .. seealso::

            :ref:`amplitude-analysis:2.1 Generate phase space sample` and
            :doc:`/amplitude-analysis/phase-space`
        """
        return self.__generate(
            size, rng, show_progress=self.show_progress, to_numpy=self.__to_numpy
        )

    def _generate_on_device(self, size: int, rng: RealNumberGenerator) -> DataSample:
        """Generate a sample as arrays of the backend, which can be on a GPU."""
        return self.__generate(size, rng, show_progress=False, to_numpy=False)

    def __generate(
        self,
        size: int,
        rng: RealNumberGenerator,
        *,
        show_progress: bool,
        to_numpy: bool,
    ) -> DataSample:
        if size <= 0:
            return {}
        progress_bar = tqdm(
            total=size,
            desc="Generating phase space sample",
            disable=not show_progress or _LOGGER.level > logging.WARNING,
        )
        pool = None
        max_weight = 0.0 if self.__adaptive_max_weight else _MAX_PHASESPACE_WEIGHT
        while pool is None or len(pool) < size:
            phsp_momenta = self.__phsp_generator._generate_on_device(  # ruff:ignore[private-member-access]
                self.__bunch_size, rng
            )
            weights = phsp_momenta.pop("weights")
            if pool is None:
                pool = create_event_pool(phsp_momenta, size, to_numpy=to_numpy)
            if self.__adaptive_max_weight:
                bunch_max = get_maximum(weights)
                if bunch_max > max_weight:
                    max_weight = min(1.05 * bunch_max, _MAX_PHASESPACE_WEIGHT)
                    if len(pool) > 0:
                        _LOGGER.info(
                            f"Bunch maximum weight {bunch_max} exceeds the estimated"
                            " maximum weight. Restarting generation!"
                        )
                        pool.clear()
                        progress_bar.update(n=-progress_bar.n)
            pool.add(
                phsp_momenta, rng(self.__bunch_size, max_value=max_weight), weights
            )
            progress_bar.update(n=len(pool) - progress_bar.n)
        finalize_progress_bar(progress_bar)
        return pool.get_events(size)


class WeightedPhaseSpaceGenerator(DataGenerator):
    """Implements a phase space generator **with weights** on top of `phasespace <https://phasespace.readthedocs.io>`_.

    The weights are provided in the returned `.DataSample` under the key ``"weights"``.

    :param initial_state_mass: Mass of the decaying state.
    :param final_state_masses: Masses keyed by final-state ID.
    :param backend: Computational backend used to generate the sample. The
        ``tensorflow`` and ``jax`` backends require the ``tf`` and ``jax`` extras. Any
        `.RealNumberGenerator` can be used. A foreign stream supplies a seed, keeping
        samples reproducible.
    :param to_numpy: Set to `False` to return arrays of the ``backend``, which can be on
        a GPU, instead of NumPy arrays.

    .. seealso::

        :ref:`amplitude-analysis:2.2 Generate intensity-based sample`
    """

    def __init__(
        self,
        initial_state_mass: float,
        final_state_masses: Mapping[int, float],
        *,
        backend: Backend = "numpy",
        to_numpy: bool = True,
    ) -> None:
        if backend not in _BACKEND_EXTRAS:
            msg = f'Backend must be one of {sorted(_BACKEND_EXTRAS)}, got "{backend}"'
            raise ValueError(msg)
        self.__backend = backend
        self.__to_numpy = to_numpy
        _activate_backend(backend)
        import phasespace  # ruff:ignore[import-outside-top-level]

        sorted_ids = sorted(final_state_masses)
        self.__phsp_gen = phasespace.nbody_decay(
            mass_top=initial_state_mass,
            masses=[final_state_masses[i] for i in sorted_ids],
            names=list(map(str, sorted_ids)),
        )

    @property
    def backend(self) -> Backend:
        return self.__backend

    def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
        r"""Generate a `.DataSample` of phase space four-momenta with weights.

        Returns:
            A `tuple` of a `.DataSample` (**four-momenta**) with an event-wise sequence
            of weights. The four-momenta are arrays of shape :math:`n \times 4`.
        """
        sample = self._generate_on_device(size, rng)
        if not self.__to_numpy:
            return sample
        return {key: np.asarray(array) for key, array in sample.items()}

    def _generate_on_device(
        self, size: int, rng: RealNumberGenerator
    ) -> dict[str, Any]:
        """Generate a sample as arrays of the backend, which can be on a GPU."""
        _activate_backend(self.__backend)
        from phasespace.backend import array_api  # ruff:ignore[import-outside-top-level]

        weights, particles = self.__phsp_gen.generate(
            n_events=size, seed=_get_seed(rng, self.__backend)
        )
        phsp_momenta = {
            f"p{label}": array_api.take(momenta, np.array([3, 0, 1, 2]), axis=1)
            for label, momenta in particles.items()
        }
        return {"weights": weights, **phsp_momenta}


def _activate_backend(backend: Backend) -> None:
    """Select the process-wide `phasespace` backend.

    The previous backend is deliberately not restored afterwards, because each switch
    makes `phasespace` recompile its functions, which would happen for every bunch.
    """
    try:
        import phasespace  # ruff:ignore[import-outside-top-level]
    except ImportError:  # pragma: no cover
        raise_missing_module_error("phasespace", extras_require="phsp")
    try:
        phasespace.set_backend(backend)
    except ImportError:  # pragma: no cover
        module_name, extra = _BACKEND_EXTRAS[backend]
        raise_missing_module_error(module_name, extras_require=extra)


def _get_seed(
    rng: RealNumberGenerator, backend: Backend
) -> int | np.random.Generator | tf.random.Generator:
    if isinstance(rng, UniformRNG):
        rng = rng.implementation
    if backend == "numpy" and isinstance(rng, NumpyUniformRNG):
        return rng.generator
    if backend == "tensorflow" and isinstance(rng, TFUniformRealNumberGenerator):
        return rng.generator
    return int(rng(1, min_value=0, max_value=2**31 - 1)[0])
