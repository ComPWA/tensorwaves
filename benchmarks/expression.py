from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from tensorwaves.estimator import UnbinnedNLL
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.optimizer.minuit import Minuit2
from tensorwaves.optimizer.scipy import ScipyMinimizer

if TYPE_CHECKING:
    from tensorwaves.estimator import EstimatorBackend
    from tensorwaves.interface import Array, DataSample, Function, ParametrizedFunction


def gaussian(x: sp.Symbol, mu: sp.Symbol, sigma: sp.Symbol) -> sp.Expr:
    return sp.exp(-(((x - mu) / sigma) ** 2) / 2)


def poisson(x: sp.Symbol, k) -> sp.Expr:
    return x**k * sp.exp(-x) / sp.factorial(k)


symbols = sp.symbols("x y (a:c) mu_(:2) sigma_(:2) omega")
x, y, a, b, c, mu1, mu2, sigma1, sigma2, omega = symbols
expression = (
    a**2 * gaussian(x, mu1, sigma1)
    + b**2 * gaussian(x, mu2, sigma2)
    + c**2 * poisson(x, k=2)
) * sp.cos(y * omega) ** 2

domain_boundaries = {"x": (0, 5), "y": (-np.pi, +np.pi)}
parameter_defaults = {
    a: np.sqrt(0.15),
    b: np.sqrt(0.05),
    c: np.sqrt(0.3),
    mu1: 1.0,
    mu2: 2.7,
    omega: 0.5,
    sigma1: 0.3,
    sigma2: 0.5,
}
initial_parameters = {
    "a": np.sqrt(0.2),
    "b": np.sqrt(0.1),
    "c": np.sqrt(0.2),
    "mu_0": 0.9,
    "sigma_0": 0.4,
    "sigma_1": 0.4,
}


def _generate_domain(
    size: int,
    rng: np.random.Generator,
) -> DataSample:
    return {
        var_name: rng.uniform(size=size, low=low, high=high)
        for var_name, (low, high) in domain_boundaries.items()
    }


def _generate_data(
    size: int,
    function: Function[DataSample, Array],
    rng: np.random.Generator,
    bunch_size: int = 10_000,
) -> DataSample:
    collected_sample = {var: np.array([]) for var in domain_boundaries}
    some_variable = next(iter(domain_boundaries))
    while len(collected_sample[some_variable]) < size:
        phsp = _generate_domain(bunch_size, rng)
        y_values = function(phsp)
        y_max = np.max(y_values)
        random_y_values = rng.uniform(size=bunch_size, high=y_max)
        hit_and_miss_sample = {
            var: phsp[var][random_y_values < y_values] for var in domain_boundaries
        }
        collected_sample = {
            var: np.concatenate([collected_sample[var], hit_and_miss_sample[var]])
            for var in domain_boundaries
        }
    return {var: collected_sample[var][:size] for var in domain_boundaries}


def _create_function(backend: str) -> ParametrizedFunction[DataSample, Array]:
    return create_parametrized_function(
        expression=expression,
        parameters=parameter_defaults,
        backend=backend,
    )


def _create_and_call_function(backend: str, data: DataSample) -> Array:
    function = _create_function(backend)
    return np.asarray(function(data))


def generate_data_and_domain(
    function: Function[DataSample, Array], n_domain: int, n_data: int
) -> tuple[DataSample, DataSample]:
    rng = np.random.default_rng(seed=0)
    domain = _generate_domain(n_domain, rng)
    data = _generate_data(n_data, function, rng)
    return domain, data


@pytest.mark.benchmark(group="compile-simple")
@pytest.mark.parametrize("backend", ["jax", "numba", "tensorflow"])
@pytest.mark.parametrize("size", [10_000])
def test_compile(backend, benchmark, size):
    """Measure function creation and the first call, which triggers JIT compilation."""
    domain = _generate_domain(size, rng=np.random.default_rng(seed=0))
    intensities = benchmark(_create_and_call_function, backend, domain)
    assert intensities.shape == (size,)


@pytest.mark.benchmark(group="data-simple")
@pytest.mark.parametrize("backend", ["jax", "numpy", "numba", "tensorflow"])
@pytest.mark.parametrize("size", [3_000])
def test_data(backend, benchmark, size):
    """Measure data generation without JIT compilation, see `test_compile`."""
    function = _create_function(backend)
    generate_data_and_domain(function, n_data=size, n_domain=10 * size)
    domain, data = benchmark(
        generate_data_and_domain, function, n_data=size, n_domain=10 * size
    )
    assert pytest.approx(domain["x"][0]) == 3.18481
    assert pytest.approx(data["x"][0]) == 3.46731


@pytest.mark.benchmark(group="fit-simple")
@pytest.mark.parametrize("backend", ["jax", "numpy", "numba", "tensorflow"])
@pytest.mark.parametrize("optimizer_type", [Minuit2, ScipyMinimizer])
@pytest.mark.parametrize("size", [1_000])
def test_fit(
    backend: EstimatorBackend,
    benchmark,
    optimizer_type: type[Minuit2 | ScipyMinimizer],
    size: int,
):
    function = _create_function(backend)
    domain, data = generate_data_and_domain(function, n_data=size, n_domain=10 * size)
    original_parameters = function.parameters
    estimator = UnbinnedNLL(function, data, domain, backend=backend)
    original_nll = estimator(function.parameters)
    optimizer = optimizer_type()
    result = benchmark(optimizer.optimize, estimator, function.parameters)

    assert pytest.approx(result.estimator_value, rel=1e-2) == original_nll
    if optimizer_type != ScipyMinimizer:
        assert result.minimum_valid
    for par in function.parameters:
        original_value = original_parameters[par]
        converged_value = result.parameter_values[par]
        assert pytest.approx(original_value, rel=0.3) == converged_value
