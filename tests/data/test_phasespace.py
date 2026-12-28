from __future__ import annotations

import logging
from pprint import pprint
from typing import TYPE_CHECKING

import numpy as np
import pytest

from tensorwaves.data import (
    EvtGenPhaseSpaceGenerator,
    IntensityDistributionGenerator,
    JAXUniformRNG,
    NumpyUniformRNG,
    PhaseSpaceGenerator,
    TFUniformRealNumberGenerator,
    UniformRNG,
    WeightedPhaseSpaceGenerator,
)
from tensorwaves.interface import DataSample, Function

if TYPE_CHECKING:
    from collections.abc import Sequence

    from qrules import ParticleCollection


def describe_PhaseSpaceGenerator():
    @pytest.mark.parametrize(
        ("initial_state", "final_state", "expected_sample"),
        [
            (
                "J/psi(1S)",
                ("pi0", "pi0", "pi0"),
                {
                    "p0": [
                        [0.841233472, 0.799667989, 0.159823862, 0.156340839],
                        [0.640234742, -0.364360112, -0.371962329, 0.347228344],
                        [0.631540320, 0.403805561, 0.417294074, -0.208401449],
                    ],
                    "p1": [
                        [1.09765205, -0.05378975, -0.53523771, -0.94723204],
                        [1.426564296, 1.168326711, -0.060296302, -0.805136016],
                        [1.243480165, 0.014812643, 0.081738919, 1.233338364],
                    ],
                    "p2": [
                        [1.158014477, -0.745878234, 0.375413844, 0.790891204],
                        [1.030100961, -0.803966599, 0.432258632, 0.457907671],
                        [1.22187951, -0.41861820, -0.49903210, -1.02493691],
                    ],
                },
            ),
            (
                "J/psi(1S)",
                ("pi0", "pi0", "pi0", "gamma"),
                {
                    "p0": [
                        [0.520913076, 0.037458949, 0.339629143, -0.369297399],
                        [1.180624927, -0.569078090, 0.687702756, -0.760836072],
                        [0.606831154, 0.543652274, 0.220242315, -0.077206475],
                    ],
                    "p1": [
                        [0.353305116, 0.130561009, 0.299006221, -0.012444727],
                        [0.194507152, 0.123009165, 0.057692537, 0.033979586],
                        [0.331482507, 0.224048290, -0.156048645, 0.130817046],
                    ],
                    "p2": [
                        [1.276779728, 0.236609937, -0.366594420, 1.192296945],
                        [1.339317905, 0.571746863, -0.586304492, 1.051145223],
                        [0.820720580, 0.402982692, -0.697161285, 0.083274400],
                    ],
                    "p3": [
                        [0.945902080, -0.40462990, -0.27204094, -0.81055482],
                        [0.38245001, -0.12567794, -0.15909080, -0.32428874],
                        [1.337865758, -1.170683257, 0.632967615, -0.136884971],
                    ],
                },
            ),
            (
                "J/psi(1S)",
                ("pi0", "pi0", "pi0", "pi0", "gamma"),
                {
                    "p0": [
                        [1.000150296, 0.715439409, -0.284844373, -0.623772405],
                        [0.353592342, 0.134562969, 0.189723778, 0.229578969],
                        [0.734241552, 0.655088513, -0.205095150, -0.222905673],
                    ],
                    "p1": [
                        [0.537685901, -0.062423993, 0.008278542, -0.516645045],
                        [0.440319420, -0.075102421, -0.215361523, 0.351626927],
                        [0.621720722, -0.569846157, -0.063070826, 0.199036046],
                    ],
                    "p2": [
                        [0.588463958, -0.190428491, -0.002167052, 0.540188288],
                        [0.77747437, -0.11485659, -0.55477746, -0.51505105],
                        [0.543908922, -0.120958419, 0.236101553, -0.455239823],
                    ],
                    "p3": [
                        [0.513251926, -0.286712460, -0.089479316, 0.393698133],
                        [0.593575359, 0.536198573, -0.215753382, -0.007385008],
                        [0.564116725, -0.442948181, -0.261969339, 0.187557768],
                    ],
                    "p4": [
                        [0.457347916, -0.175874464, 0.368212199, 0.206531028],
                        [0.931938511, -0.480802535, 0.796168585, -0.058769834],
                        [0.632912076, 0.478664245, 0.294033763, 0.291551681],
                    ],
                },
            ),
        ],
    )
    @pytest.mark.tensorflow
    def it_generates_deterministic_four_momenta(
        initial_state: str,
        final_state: Sequence[str],
        expected_sample: DataSample,
        pdg: ParticleCollection,
    ):
        sample_size = 3
        rng = TFUniformRealNumberGenerator(seed=0)
        phsp_generator = PhaseSpaceGenerator(
            initial_state_mass=pdg[initial_state].mass,
            final_state_masses={
                i: pdg[name].mass for i, name in enumerate(final_state)
            },
            backend="tensorflow",
        )
        phsp_momenta = phsp_generator.generate(sample_size, rng)
        assert set(phsp_momenta) == set(expected_sample)
        n_events = len(next(iter(expected_sample.values())))
        for i in expected_sample:
            expected_momenta = expected_sample[i]
            momenta = phsp_momenta[i]
            assert len(expected_momenta) == n_events
            assert len(momenta) == n_events
            assert pytest.approx(momenta, abs=1e-6) == expected_sample[i]

    def it_generates_an_empty_sample_for_zero_events(pdg: ParticleCollection):
        rng = NumpyUniformRNG()
        phsp_generator = PhaseSpaceGenerator(
            initial_state_mass=pdg["J/psi(1S)"].mass,
            final_state_masses={
                i: pdg[name].mass for i, name in enumerate(["gamma", "pi0", "pi0"])
            },
        )
        phsp_momenta = phsp_generator.generate(0, rng)
        assert len(phsp_momenta) == 0

    @pytest.mark.tensorflow
    def describe_adaptive_max_weight():
        masses = dict.fromkeys(range(4), 0.1396)

        @pytest.mark.parametrize("backend", ["numpy", "tensorflow", "jax"])
        def it_conserves_four_momentum_and_masses(backend):
            generator = PhaseSpaceGenerator(
                initial_state_mass=3.0,
                final_state_masses=masses,
                adaptive_max_weight=True,
                backend=backend,
            )
            phsp = generator.generate(1_000, TFUniformRealNumberGenerator(seed=0))
            assert set(phsp) == {"p0", "p1", "p2", "p3"}
            total = sum(phsp.values())
            assert pytest.approx(total) == np.broadcast_to([3.0, 0, 0, 0], (1_000, 4))
            for momenta in phsp.values():
                assert momenta.shape == (1_000, 4)
                mass_squared = momenta[:, 0] ** 2 - np.sum(momenta[:, 1:] ** 2, axis=1)
                assert pytest.approx(mass_squared, abs=1e-6) == np.full(
                    1_000, 0.1396**2
                )

        def it_is_reproducible():
            generator = PhaseSpaceGenerator(
                initial_state_mass=3.0,
                final_state_masses=masses,
                adaptive_max_weight=True,
            )
            sample1 = generator.generate(100, TFUniformRealNumberGenerator(seed=0))
            sample2 = generator.generate(100, TFUniformRealNumberGenerator(seed=0))
            for key, momenta in sample1.items():
                assert pytest.approx(momenta) == sample2[key]

        def it_needs_fewer_bunches(monkeypatch: pytest.MonkeyPatch):
            n_calls = []
            original_generate = WeightedPhaseSpaceGenerator.generate

            def counted_generate(self, size, rng):
                n_calls[-1] += 1
                return original_generate(self, size, rng)

            monkeypatch.setattr(
                WeightedPhaseSpaceGenerator, "generate", counted_generate
            )
            five_pions = dict.fromkeys(range(5), 0.1396)
            for adaptive_max_weight in [False, True]:
                n_calls.append(0)
                generator = PhaseSpaceGenerator(
                    initial_state_mass=3.0,
                    final_state_masses=five_pions,
                    bunch_size=10_000,
                    adaptive_max_weight=adaptive_max_weight,
                )
                generator.show_progress = False
                generator.generate(1_000, TFUniformRealNumberGenerator(seed=0))
            default_calls, adaptive_calls = n_calls
            assert 5 * adaptive_calls < default_calls

        @pytest.mark.parametrize("bunch_size", [500, 50_000])
        def it_reproduces_the_default_distribution(bunch_size: int):
            size = 100_000
            samples = []
            for adaptive_max_weight in [False, True]:
                generator = PhaseSpaceGenerator(
                    initial_state_mass=3.0,
                    final_state_masses=masses,
                    bunch_size=bunch_size,
                    adaptive_max_weight=adaptive_max_weight,
                )
                generator.show_progress = False
                rng = TFUniformRealNumberGenerator(seed=int(adaptive_max_weight))
                samples.append(generator.generate(size, rng))
            for i, j in [(0, 1), (0, 2), (1, 3), (2, 3)]:
                histograms = []
                for sample in samples:
                    p = sample[f"p{i}"] + sample[f"p{j}"]
                    mass = np.sqrt(p[:, 0] ** 2 - np.sum(p[:, 1:] ** 2, axis=1))
                    histograms.append(np.histogram(mass, bins=40, range=(0.2, 2.8))[0])
                default, adaptive = histograms
                mask = default + adaptive > 50
                chi2 = np.sum(
                    (default - adaptive)[mask] ** 2 / (default + adaptive)[mask]
                )
                assert chi2 / np.count_nonzero(mask) < 1.5

        def it_restarts_when_a_bunch_exceeds_the_estimate(
            caplog: pytest.LogCaptureFixture,
        ):
            generator = PhaseSpaceGenerator(
                initial_state_mass=3.0,
                final_state_masses=masses,
                bunch_size=1,
                adaptive_max_weight=True,
            )
            generator.show_progress = False
            with caplog.at_level(logging.INFO, logger="tensorwaves.data.phasespace"):
                sample = generator.generate(50, TFUniformRealNumberGenerator(seed=0))
            assert len(sample["p0"]) == 50
            assert "Restarting generation" in caplog.text


def describe_WeightedPhaseSpaceGenerator():
    @pytest.mark.tensorflow
    def it_generates_deterministic_four_momenta_and_weights(pdg: ParticleCollection):
        sample_size = 5
        initial_state_name = "J/psi(1S)"
        final_state_names = ["K0", "Sigma+", "p~"]
        rng = TFUniformRealNumberGenerator(seed=123)
        phsp_generator = WeightedPhaseSpaceGenerator(
            initial_state_mass=pdg[initial_state_name].mass,
            final_state_masses={
                i: pdg[name].mass for i, name in enumerate(final_state_names)
            },
            backend="tensorflow",
        )
        phsp_momenta = phsp_generator.generate(sample_size, rng)
        assert list(phsp_momenta) == ["weights", "p0", "p1", "p2"]
        weights = phsp_momenta.get("weights", [])
        del phsp_momenta["weights"]
        print("Expected values, get by running pytest with the -s flag")
        pprint({
            i: np.round(four_momenta, decimals=10).tolist()
            for i, four_momenta in phsp_momenta.items()
        })
        expected_sample: DataSample = {
            "p0": [
                [0.7059154068, 0.3572095625, 0.251997269, 0.2441281612],
                [0.6996310679, -0.3562654953, -0.1367339084, 0.3102348449],
                [0.7592776659, 0.0551489184, 0.3313621005, -0.4648049287],
                [0.7820530714, 0.4694971942, 0.2238765653, -0.3056827887],
                [0.6628957748, 0.1287045232, 0.1927256954, 0.3716262275],
            ],
            "p1": [
                [1.2268366211, 0.0530779071, 0.2808911915, -0.0938614524],
                [1.2983113985, 0.0580707314, -0.345843232, -0.3847489307],
                [1.3730435556, -0.264045346, -0.3231669721, 0.5445096619],
                [1.2694745247, -0.0510249037, -0.3895930085, 0.2063451448],
                [1.3387073694, -0.167841506, -0.5904119798, 0.0279167867],
            ],
            "p2": [
                [1.1641479721, -0.4102874697, -0.5328884605, -0.1502667089],
                [1.0989575336, 0.2981947639, 0.4825771404, 0.0745140857],
                [0.9645787786, 0.2088964277, -0.0081951284, -0.0797047333],
                [1.0453724039, -0.4184722905, 0.1657164432, 0.0993376439],
                [1.0952968558, 0.0391369828, 0.3976862844, -0.3995430142],
            ],
        }  # ty:ignore[invalid-assignment]
        n_events = len(next(iter(expected_sample.values())))
        assert set(phsp_momenta) == set(expected_sample)
        for i in expected_sample:
            expected_momenta = expected_sample[i]
            momenta = phsp_momenta[i]
        i, expected_momenta = next(reversed(expected_sample.items()))
        momenta = phsp_momenta[i]
        assert len(expected_momenta) == n_events
        assert len(momenta) == n_events
        assert pytest.approx(momenta) == expected_sample[i]

        assert len(weights) == sample_size
        assert pytest.approx(weights) == [
            0.403159552393528,
            0.474671812206617,
            0.267247150423739,
            0.456160360696799,
            0.475480297190723,
        ]


def describe_EvtGenPhaseSpaceGenerator():
    @pytest.fixture
    def _pyevtgen():
        pytest.importorskip("pyevtgen")

    @pytest.mark.usefixtures("_pyevtgen")
    def it_conserves_four_momentum_and_masses():
        masses = {2: 0.3, 0: 0.1, 1: 0.2}
        generator = EvtGenPhaseSpaceGenerator(3.0, masses)
        phsp = generator.generate(100, NumpyUniformRNG(seed=0))
        assert list(phsp) == ["p0", "p1", "p2"]
        total = sum(phsp.values())
        assert pytest.approx(total) == np.broadcast_to([3.0, 0, 0, 0], (100, 4))
        for i, mass in masses.items():
            momenta = phsp[f"p{i}"]
            assert momenta.shape == (100, 4)
            mass_squared = momenta[:, 0] ** 2 - np.sum(momenta[:, 1:] ** 2, axis=1)
            assert pytest.approx(mass_squared, abs=1e-8) == np.full(100, mass**2)

    @pytest.mark.usefixtures("_pyevtgen")
    def it_is_reproducible_and_extends_a_sample():
        generator = EvtGenPhaseSpaceGenerator(3.0, {0: 0.1, 1: 0.2})
        rng = NumpyUniformRNG(seed=0)
        first = generator.generate(5, rng)
        second = generator.generate(5, rng)
        assert not np.array_equal(first["p0"], second["p0"])
        rng.seed = 0
        assert np.array_equal(first["p0"], generator.generate(5, rng)["p0"])

    @pytest.mark.usefixtures("_pyevtgen")
    def it_supports_different_masses_in_one_process():
        for mass in [0.1, 0.5]:
            generator = EvtGenPhaseSpaceGenerator(3.0, {0: mass, 1: 0.2})
            momenta = generator.generate(5, NumpyUniformRNG(seed=0))["p0"]
            mass_squared = momenta[:, 0] ** 2 - np.sum(momenta[:, 1:] ** 2, axis=1)
            assert pytest.approx(mass_squared) == np.full(5, mass**2)

    @pytest.mark.usefixtures("_pyevtgen")
    @pytest.mark.parametrize("backend", ["numpy", "tensorflow", "jax"])
    def it_matches_phase_space_generator(backend):
        masses = {0: 0.135, 1: 0.14, 2: 0.14}
        size = 100_000
        evtgen = EvtGenPhaseSpaceGenerator(3.097, masses)
        phasespace_generator = PhaseSpaceGenerator(
            3.097, masses, bunch_size=size, backend=backend
        )
        phasespace_generator.show_progress = False
        evtgen_phsp = evtgen.generate(size, NumpyUniformRNG(seed=0))
        phasespace_phsp = phasespace_generator.generate(size, NumpyUniformRNG(seed=0))
        bins = np.linspace(0, 1.6, num=21)
        for key in masses:
            evtgen_hist, _ = np.histogram(evtgen_phsp[f"p{key}"][:, 0], bins=bins)
            phasespace_hist, _ = np.histogram(
                phasespace_phsp[f"p{key}"][:, 0], bins=bins
            )
            mask = evtgen_hist + phasespace_hist > 50
            difference = (evtgen_hist - phasespace_hist)[mask]
            chi2 = np.sum(difference**2 / (evtgen_hist + phasespace_hist)[mask])
            assert chi2 / np.count_nonzero(mask) < 2

    @pytest.mark.usefixtures("_pyevtgen")
    def it_serves_as_domain_generator_for_intensity_sampling():
        domain_generator = EvtGenPhaseSpaceGenerator(3.0, {0: 0.1, 1: 0.2})

        class FlatIntensity(Function[DataSample, np.ndarray]):
            def __call__(self, data: DataSample) -> np.ndarray:
                return np.ones(len(data["p0"]))

        generator = IntensityDistributionGenerator(domain_generator, FlatIntensity())
        sample = generator.generate(50, NumpyUniformRNG(seed=0))
        assert sample["p0"].shape == (50, 4)


def describe_backend():
    masses = {0: 0.135, 1: 0.135, 2: 0.135}

    @pytest.mark.parametrize("backend", ["numpy", "tensorflow", "jax"])
    @pytest.mark.parametrize(
        "rng_type", [NumpyUniformRNG, TFUniformRealNumberGenerator, JAXUniformRNG]
    )
    def it_returns_reproducible_numpy_arrays(backend, rng_type):
        generator = PhaseSpaceGenerator(
            initial_state_mass=3.0,
            final_state_masses=masses,
            backend=backend,
        )
        generator.show_progress = False
        sample1 = generator.generate(10, rng_type(seed=0))
        sample2 = generator.generate(10, rng_type(seed=0))
        assert set(sample1) == {"p0", "p1", "p2"}
        for key, momenta in sample1.items():
            assert isinstance(momenta, np.ndarray)
            assert momenta.shape == (10, 4)
            assert pytest.approx(momenta) == sample2[key]
        total_energy = sum(p[:, 0] for p in sample1.values())
        assert pytest.approx(total_energy) == np.full(10, 3.0)

    @pytest.mark.parametrize("backend", ["numpy", "tensorflow", "jax"])
    def it_generates_the_same_sample_with_a_uniform_rng_for_the_backend(backend):
        generator = PhaseSpaceGenerator(
            initial_state_mass=3.0,
            final_state_masses=masses,
            backend=backend,
        )
        generator.show_progress = False
        rng = UniformRNG(seed=0, backend=backend)
        reference_rng = type(rng.implementation)(seed=0)
        sample = generator.generate(10, rng)
        reference = generator.generate(10, reference_rng)
        for key, momenta in sample.items():
            np.testing.assert_array_equal(momenta, reference[key])

    def it_uses_numpy_by_default():
        import phasespace

        WeightedPhaseSpaceGenerator(3.0, masses)
        assert phasespace.get_backend().name == "NUMPY"

    @pytest.mark.tensorflow
    def it_advances_the_stream_of_an_rng_with_a_foreign_backend():
        generator = WeightedPhaseSpaceGenerator(3.0, masses)
        rng = TFUniformRealNumberGenerator(seed=0)
        sample1 = generator.generate(5, rng)
        sample2 = generator.generate(5, rng)
        with pytest.raises(AssertionError):
            assert pytest.approx(sample1["p0"]) == sample2["p0"]

    def it_rejects_unknown_backends():
        with pytest.raises(ValueError, match="Backend must be one of"):
            WeightedPhaseSpaceGenerator(
                initial_state_mass=3.0,
                final_state_masses=masses,
                backend="torch",  # ty:ignore[invalid-argument-type]
            )
