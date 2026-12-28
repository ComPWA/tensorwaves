from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tensorwaves.data import (
    IdentityTransformer,
    IntensityDistributionGenerator,
    NumpyDomainGenerator,
    NumpyUniformRNG,
    PhaseSpaceGenerator,
    SympyDataTransformer,
    TFUniformRealNumberGenerator,
    UniformRNG,
    WeightedPhaseSpaceGenerator,
    _generate_without_progress_bar,
    finalize_progress_bar,
)
from tensorwaves.function.sympy import create_function
from tensorwaves.interface import (
    Array,
    DataGenerator,
    DataSample,
    Function,
    RealNumberGenerator,
)

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture

    from tensorwaves.data.phasespace import Backend


class FlatDistribution(Function[DataSample, Array]):
    def __call__(self, data: DataSample) -> Array:
        some_key = next(iter(data))
        sample_size = len(data[some_key])
        return np.ones(sample_size)


def describe_NumpyDomainGenerator():
    def it_generates_a_uniform_sample_within_the_boundaries():
        rng = NumpyUniformRNG(seed=0)
        boundaries = {
            "x": (0.0, 5.0),
            "y": (2.0, 3.0),
            "z": (-1.0, 1.0),
        }
        domain_generator = NumpyDomainGenerator(boundaries)
        domain_sample = domain_generator.generate(10_000, rng)
        assert set(domain_sample) == set(boundaries)
        for variable_name, array in domain_sample.items():
            min_, max_ = boundaries[variable_name]
            assert pytest.approx(array.min(), rel=1) == min_
            assert pytest.approx(array.max(), rel=0.1) == max_
            bin_content, _ = np.histogram(array, bins=10)
            bin_percentage = bin_content / np.size(array)
            assert pytest.approx(bin_percentage.std(), rel=1) == 0


def describe_IntensityDistributionGenerator():
    def it_distributes_events_according_to_the_intensity():
        import sympy as sp

        x = sp.Symbol("x")
        heaviside_expr = sp.Piecewise((0, x < 0), (1, True))
        heaviside_func = create_function(heaviside_expr, backend="numpy")
        rng = NumpyUniformRNG(seed=0)
        domain_generator = NumpyDomainGenerator(boundaries={"x": (-1.0, +1.0)})
        data_generator = IntensityDistributionGenerator(
            domain_generator, heaviside_func, bunch_size=1_000
        )
        size = 10_000
        data = data_generator.generate(size, rng)
        assert set(data) == {"x"}
        x_data = data["x"]
        assert len(x_data) == size
        assert len(x_data[x_data < 0]) == 0
        assert len(x_data[x_data >= 0]) == size
        assert pytest.approx(len(x_data[x_data >= 0.5]) / size, abs=0.01) == 0.5

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def it_accepts_functions_that_return_torch_tensors(device: str):
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("Requires a GPU")

        class LinearDistribution(Function[DataSample, Any]):
            def __call__(self, data: DataSample) -> Any:
                x = torch.asarray(data["x"], device=device)
                return x.requires_grad_() * 2

        generator = IntensityDistributionGenerator(
            NumpyDomainGenerator({"x": (0.0, 1.0)}), LinearDistribution()
        )
        data = generator.generate(10_000, NumpyUniformRNG(seed=0))
        assert isinstance(data["x"], np.ndarray)
        assert pytest.approx(data["x"].mean(), abs=0.01) == 2 / 3

    @pytest.mark.tensorflow
    @pytest.mark.parametrize("function_backend", ["jax", "numpy", "tensorflow", None])
    @pytest.mark.parametrize("phsp_backend", ["jax", "numpy", "tensorflow"])
    def it_only_keeps_arrays_of_the_same_backend(
        phsp_backend: Backend, function_backend: str | None
    ):
        class EnergyDistribution(Function[DataSample, Array]):
            backend = function_backend

            def __call__(self, data: DataSample) -> Array:
                received_types.update(map(type, data.values()))
                return np.asarray(data["p0"])[:, 0]

        received_types = set()
        phsp_generator = WeightedPhaseSpaceGenerator(
            initial_state_mass=3.0,
            final_state_masses={0: 0.135, 1: 0.135, 2: 0.135},
            backend=phsp_backend,
        )
        generator = IntensityDistributionGenerator(
            domain_generator=phsp_generator,
            function=EnergyDistribution(),
        )
        data = generator.generate(1_000, NumpyUniformRNG(seed=0))
        assert {type(array) for array in data.values()} == {np.ndarray}
        assert data["p0"].shape == (1_000, 4)
        is_numpy = phsp_backend == "numpy" or phsp_backend != function_backend
        assert (received_types == {np.ndarray}) is is_numpy

    @pytest.mark.tensorflow
    def it_reproduces_the_phase_space_for_a_flat_intensity():
        sample_size = 5
        initial_state_mass = 3.0
        final_state_masses = {0: 0.135, 1: 0.135, 2: 0.135}
        phsp_generator = PhaseSpaceGenerator(initial_state_mass, final_state_masses)
        data_generator = IntensityDistributionGenerator(
            phsp_generator,
            function=FlatDistribution(),
            domain_transformer=IdentityTransformer(),
        )
        phsp = phsp_generator.generate(
            sample_size, rng=TFUniformRealNumberGenerator(seed=0)
        )
        data = data_generator.generate(
            sample_size, rng=TFUniformRealNumberGenerator(seed=0)
        )
        assert set(phsp) == {f"p{i}" for i in final_state_masses}
        assert set(phsp) == set(data)
        for i in phsp:
            assert pytest.approx(phsp[i]) == data[i]


def describe_generate_without_progress_bar():
    class SilentGenerator(DataGenerator):
        def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
            return {"x": 1}  # ty:ignore[invalid-explicit-return]

    class GeneratorWithProgressBar(DataGenerator):
        def __init__(self, show_progress: bool) -> None:
            self.show_progress = show_progress

        def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
            from tqdm.auto import tqdm

            progress_bar = tqdm(disable=not self.show_progress)
            for _ in range(5):
                progress_bar.update()
            finalize_progress_bar(progress_bar)
            return {"x": 1}  # ty:ignore[invalid-explicit-return]

    def it_hides_a_progress_bar_that_would_otherwise_be_shown(
        capsys: CaptureFixture,
    ):
        generator = GeneratorWithProgressBar(show_progress=True)
        rng = NumpyUniformRNG()

        sample = generator.generate(10, rng)
        assert sample == {"x": 1}
        assert capsys.readouterr().err

        sample = _generate_without_progress_bar(generator, 10, rng)
        assert sample == {"x": 1}
        assert not capsys.readouterr().err

    @pytest.mark.parametrize("show_progress", [False, True])
    def it_restores_the_show_progress_attribute(
        show_progress: bool, capsys: CaptureFixture
    ):
        generator = GeneratorWithProgressBar(show_progress)
        sample = _generate_without_progress_bar(generator, 10, NumpyUniformRNG())
        assert generator.show_progress is show_progress
        assert sample == {"x": 1}
        assert not capsys.readouterr().err

    def it_accepts_a_generator_without_a_progress_bar():
        generator = SilentGenerator()
        sample = _generate_without_progress_bar(generator, 10, NumpyUniformRNG())
        assert sample == {"x": 1}


def describe_to_numpy():
    masses = {0: 0.135, 1: 0.135, 2: 0.135}

    @pytest.mark.tensorflow
    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow"])
    @pytest.mark.parametrize("adaptive_max_weight", [False, True])
    def it_does_not_change_the_phase_space_sample(
        backend: Backend, adaptive_max_weight: bool
    ):
        samples = [
            PhaseSpaceGenerator(
                3.0,
                masses,
                bunch_size=1_000,
                adaptive_max_weight=adaptive_max_weight,
                backend=backend,
                to_numpy=to_numpy,
            ).generate(5_000, UniformRNG(seed=0, backend=backend))
            for to_numpy in [True, False]
        ]
        _check_samples(*samples, backend)

    @pytest.mark.tensorflow
    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow"])
    @pytest.mark.parametrize(
        "generator_type", [PhaseSpaceGenerator, WeightedPhaseSpaceGenerator]
    )
    def it_does_not_change_the_intensity_based_sample(
        backend: Backend,
        generator_type: type[PhaseSpaceGenerator | WeightedPhaseSpaceGenerator],
    ):
        import sympy as sp

        m = sp.Symbol("m")
        samples = [
            IntensityDistributionGenerator(
                generator_type(3.0, masses, backend=backend),
                create_function(1 / ((m - 1) ** 2 + 0.01), backend=backend),
                SympyDataTransformer({"m": _Energy(backend)}),
                bunch_size=1_000,
                to_numpy=to_numpy,
            ).generate(3_000, UniformRNG(seed=0, backend=backend))
            for to_numpy in [True, False]
        ]
        _check_samples(*samples, backend)

    def it_does_not_recompile_for_each_bunch():
        from tensorwaves.data._event_pool import _get_jax_append_function

        _get_jax_append_function.cache_clear()
        generator = PhaseSpaceGenerator(
            3.0, masses, bunch_size=1_000, backend="jax", to_numpy=False
        )
        generator.generate(5_000, UniformRNG(seed=0, backend="jax"))
        assert _get_jax_append_function()._cache_size() == 1  # ty:ignore[missing-attribute]

    def it_raises_if_backends_differ():
        generator = WeightedPhaseSpaceGenerator(3.0, masses, backend="numpy")
        transformer = SympyDataTransformer({"m": _Energy("jax")})
        with pytest.raises(ValueError, match=r'uses "numpy" and .* use "jax"'):
            IntensityDistributionGenerator(
                generator, FlatDistribution(), transformer, to_numpy=False
            )

    class _Energy(Function[DataSample, Array]):
        def __init__(self, backend: str) -> None:
            self.backend = backend

        def __call__(self, data: DataSample) -> Array:
            return data["p0"][:, 0]

    def _check_samples(expected: DataSample, sample: DataSample, backend: str) -> None:
        assert {type(array) for array in expected.values()} == {np.ndarray}
        assert set(sample) == set(expected)
        for key, array in sample.items():
            assert isinstance(array, np.ndarray) is (backend == "numpy")
            np.testing.assert_allclose(np.asarray(array), expected[key], rtol=1e-12)
