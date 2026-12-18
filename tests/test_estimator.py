from __future__ import annotations

import gc
import math
import weakref
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from tensorwaves.data import NumpyDomainGenerator, NumpyUniformRNG
from tensorwaves.data.transform import SympyDataTransformer
from tensorwaves.estimator import ChiSquared, UnbinnedNLL, create_cached_function
from tensorwaves.function import ParametrizedBackendFunction, PositionalArgumentFunction
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.interface import ParametrizedFunction
from tensorwaves.optimizer.minuit import Minuit2

if TYPE_CHECKING:
    from tensorwaves.interface import DataSample, ParameterValue

NUMPY_RNG = np.random.default_rng(12345)


def gaussian(mu_: float, sigma_: float) -> ParametrizedBackendFunction:
    x, mu, sigma = sp.symbols("x, mu, sigma")
    return create_parametrized_function(
        expression=sp.exp(-(((x - mu) / sigma) ** 2) / 2),
        parameters={
            mu: mu_,
            sigma: sigma_,
        },
        backend="numpy",
    )


def gaussian_sum(
    a_1: float,
    mu_1: float,
    sigma_1: float,
    a_2: float,
    mu_2: float,
    sigma_2: float,
) -> ParametrizedBackendFunction:
    x, a1, mu1, sigma1, a2, mu2, sigma2 = sp.symbols(
        "x, a1, mu1, sigma1, a2, mu2, sigma2"
    )
    gaussian1 = (
        a1
        / (sigma1 * sp.sqrt(2.0 * math.pi))
        * sp.exp(-(((x - mu1) / sigma1) ** 2) / 2)
    )
    gaussian2 = (
        a2
        / (sigma2 * sp.sqrt(2.0 * math.pi))
        * sp.exp(-(((x - mu2) / sigma2) ** 2) / 2)
    )

    return create_parametrized_function(
        expression=gaussian1 + gaussian2,
        parameters={
            a1: a_1,
            mu1: mu_1,
            sigma1: sigma_1,
            a2: a_2,
            mu2: mu_2,
            sigma2: sigma_2,
        },
        backend="numpy",
    )


@pytest.fixture(scope="module")
def phsp() -> DataSample:
    rng = np.random.default_rng(12345)
    return {
        "x": rng.uniform(low=-2.0, high=5.0, size=10000),
    }


def describe_ChiSquared():
    @pytest.fixture
    def linear_function() -> ParametrizedBackendFunction:
        return ParametrizedBackendFunction(
            function=lambda a, b, x: a + b * x,
            argument_order=("a", "b", "x"),
            parameters={"a": 0, "b": 1},
        )

    x_data = {"x": np.array([0, 1, 2])}
    y_data = np.array([0, 1, 2])

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow"])
    def it_sums_the_squared_residuals(backend: str, linear_function):
        estimator = ChiSquared(linear_function, x_data, y_data, backend=backend)
        assert estimator({}) == 0
        assert estimator({"b": 2}) == 5.0
        assert estimator({"a": 1, "b": 2}) == 14.0
        assert linear_function.parameters == {"a": 0, "b": 1}, (
            "estimator call is not pure"
        )

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow"])
    def it_scales_the_residuals_with_the_weights(backend: str, linear_function):
        estimator = ChiSquared(
            linear_function,
            x_data,
            y_data,
            weights=1 / (2 * np.ones(3)),
            backend=backend,
        )
        assert estimator({"a": 0, "b": 2}) == 2.5

    def it_broadcasts_array_valued_parameters(linear_function):
        estimator = ChiSquared(linear_function, x_data, y_data)
        b_values = np.array([1.0, 2.0])
        np.testing.assert_allclose(estimator({"b": b_values}), [0.0, 5.0])

    def it_traces_the_jax_function_only_once():
        import jax

        trace_count = 0

        def linear(a, b, x):
            nonlocal trace_count
            trace_count += 1
            return a + b * x

        function = ParametrizedBackendFunction(
            jax.jit(linear),  # like functions from create_parametrized_function()
            argument_order=("a", "b", "x"),
            parameters={"a": 0.0, "b": 1.0},
            backend="jax",
        )
        x_data = {"x": np.array([0.0, 1.0, 2.0])}
        y_data = np.array([0.0, 2.0, 4.0])
        estimator = ChiSquared(function, x_data, y_data)
        for b in [1.0, 2.0, 3.0]:
            estimator({"a": 0.0, "b": b})
        assert trace_count == 1, "estimator was re-traced during evaluation"
        assert estimator({"a": 0.0, "b": 2.0}) == 0.0

    def it_compiles_the_gradient_once_per_function():
        import jax

        trace_count = 0

        def linear(a, b, x):
            nonlocal trace_count
            trace_count += 1
            return a + b * x

        function = ParametrizedBackendFunction(
            jax.jit(linear),
            argument_order=("a", "b", "x"),
            parameters={"a": 0.0, "b": 1.0},
            backend="jax",
        )
        x_data = {"x": np.array([0.0, 1.0, 2.0])}
        y_data = np.array([0.0, 2.0, 4.0])
        estimator = ChiSquared(function, x_data, y_data)
        estimator.gradient({"a": 0.0, "b": 2.0})
        n_traces = trace_count
        new_estimator = ChiSquared(function, x_data, y_data)
        gradient = new_estimator.gradient({"a": 0.0, "b": 2.0})
        assert trace_count == n_traces, "gradient was recompiled for a new estimator"
        assert gradient == pytest.approx({"a": 0.0, "b": 0.0})
        shifted_function = function.with_parameters({"a": 1.0})
        shifted_estimator = ChiSquared(shifted_function, x_data, y_data)
        gradient = shifted_estimator.gradient({"b": 2.0})
        assert trace_count == n_traces, "kernel was re-traced for new defaults"
        assert gradient == pytest.approx({"b": 6.0})

    def it_shares_the_compiled_gradient_with_derived_functions():
        trace_count = 0

        def linear(a, b, x):
            nonlocal trace_count
            trace_count += 1
            return a + b * x

        function = ParametrizedBackendFunction(
            linear,
            argument_order=("a", "b", "x"),
            parameters={"a": 0.0, "b": 1.0},
            backend="jax",
        )
        x_data = {"x": np.array([0.0, 1.0, 2.0])}
        for default_value in [0.0, 1.0, 2.0]:
            new_function = function.with_parameters({"a": default_value})
            estimator = ChiSquared(new_function, x_data, np.zeros(3))
            gradient = estimator.gradient({"b": 1.0})
            assert gradient == pytest.approx({"b": 6 * default_value + 10})
        assert trace_count == 1, "gradient was recompiled for a derived function"

    def it_computes_the_hessian_in_parameter_order():
        x, z, a = sp.symbols("x z a")
        function = create_parametrized_function(
            sp.Abs(z) ** 2 * x + a * sp.re(z), {z: 1j, a: 1.0}, backend="jax"
        )
        estimator = ChiSquared(function, {"x": np.ones(1)}, np.zeros(1))

        def expected_hessian(re: float, im: float, a: float) -> np.ndarray:
            f = re**2 + im**2 + a * re
            gradient = np.array([2 * re + a, 2 * im, re])
            curvature = np.array([[2, 0, 1], [0, 2, 0], [1, 0, 0]])
            return 2 * np.outer(gradient, gradient) + 2 * f * curvature

        expected = expected_hessian(0.5, -2.0, 3.0)
        hessian = estimator.hessian({"z": 0.5 - 2j, "a": 3.0})
        np.testing.assert_allclose(hessian, expected)
        hessian = estimator.hessian({"a": 3.0, "z": 0.5 - 2j})
        order = [2, 0, 1]
        np.testing.assert_allclose(hessian, expected[np.ix_(order, order)])

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 5])
    def it_computes_the_same_hessian_in_chunks(chunk_size):
        x, z, a = sp.symbols("x z a")
        function = create_parametrized_function(
            sp.Abs(z) ** 2 * x + a * sp.re(z), {z: 1j, a: 1.0}, backend="jax"
        )
        data = {"x": np.linspace(1, 2, num=4)}
        parameters = {"z": 0.5 - 2j, "a": 3.0}
        expected = ChiSquared(function, data, np.zeros(4)).hessian(parameters)
        estimator = ChiSquared(
            function, data, np.zeros(4), hessian_chunk_size=chunk_size
        )
        np.testing.assert_allclose(estimator.hessian(parameters), expected)

    def it_rejects_a_chunk_size_below_one():
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="jax")
        with pytest.raises(ValueError, match="at least 1"):
            ChiSquared(function, {"x": np.ones(3)}, np.zeros(3), hessian_chunk_size=0)

    def it_has_no_hessian_for_numpy():
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="numpy")
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        with pytest.raises(NotImplementedError, match="back-end numpy"):
            estimator.hessian({"a": 1.0})

    def it_does_not_keep_the_function_alive():
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="jax")
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        estimator.gradient({"a": 1.0})
        reference = weakref.ref(function)
        del function, estimator
        gc.collect()
        assert reference() is None

    def it_rejects_unknown_parameters_in_the_gradient():
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="jax")
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        with pytest.raises(ValueError, match="do not exist in function arguments"):
            estimator.gradient({"c": 1.0})

    def it_computes_the_gradient_of_an_unhashable_function():
        class UnhashableFunction(ParametrizedFunction):
            def __eq__(self, other: object) -> bool:
                return isinstance(other, UnhashableFunction)

            __hash__ = None

            @property
            def parameters(self) -> dict[str, ParameterValue]:
                return {"a": 1.0}

            def with_parameters(self, parameters):
                return self

            def __call__(self, data, parameters=None):
                parameters = {**self.parameters, **(parameters or {})}
                return parameters["a"] * data["x"]

        x_data = {"x": np.array([0.0, 1.0, 2.0])}
        estimator = ChiSquared(UnhashableFunction(), x_data, np.zeros(3), backend="jax")
        gradient = estimator.gradient({"a": 1.0})
        assert gradient["a"] == pytest.approx(2 * (1.0 + 4.0))

    @pytest.mark.parametrize("backend", ["jax", "numpy"])
    def it_infers_the_backend_from_the_function(backend: str):
        x_data = {"x": np.array([0.0, 1.0, 2.0])}
        y_data = np.array([0.0, 1.0, 2.0])
        a, b, x = sp.symbols("a b x")
        function = create_parametrized_function(
            a + b * x,
            parameters={a: 0.0, b: 1.0},
            backend=backend,
        )
        estimator = ChiSquared(function, x_data, y_data)
        if backend == "jax":
            gradient = estimator.gradient({"a": 0.0, "b": 1.0})
            assert pytest.approx(gradient["a"]) == 0.0
            assert pytest.approx(gradient["b"]) == 0.0
        else:
            with pytest.raises(NotImplementedError):
                estimator.gradient({"a": 0.0, "b": 1.0})


def describe_create_cached_function():
    @pytest.fixture(params=["jax", "numba", "numpy", "tensorflow"], scope="module")
    def backend(request) -> str:
        return request.param

    @pytest.fixture(scope="module")
    def expression_and_parameters() -> tuple[sp.Expr, dict[sp.Basic, int | float]]:
        a, b, c, d, x, y = sp.symbols("a b c d x y")
        expression = a * x + b * (c * x + d * y**2)
        return expression, {a: -2.5, b: 1.4, c: 0.8, d: 3.7}

    @pytest.fixture(scope="module")
    def cached_function_and_transformer(expression_and_parameters, backend: str):
        expression, parameter_defaults = expression_and_parameters
        return create_cached_function(
            expression,
            parameter_defaults,
            backend,
            free_parameters={sp.Symbol("a"), sp.Symbol("c")},
        )

    def it_returns_a_function_and_a_transformer(cached_function_and_transformer):
        cached_function, cache_transformer = cached_function_and_transformer
        assert isinstance(cached_function, ParametrizedBackendFunction)
        assert isinstance(cache_transformer, SympyDataTransformer)

    def it_puts_data_arguments_before_the_free_parameters(
        cached_function_and_transformer,
    ):
        cached_function, cache_transformer = cached_function_and_transformer
        assert cached_function.argument_order == ("f0", "x", "a", "c")
        assert set(cached_function.parameters) == {"a", "c"}
        assert set(cache_transformer.functions) == {"f0", "x"}

    def it_creates_transformer_functions_over_the_domain_variables(
        cached_function_and_transformer, expression_and_parameters
    ):
        _, cache_transformer = cached_function_and_transformer
        expression, parameter_defaults = expression_and_parameters
        domain_variables = expression.free_symbols - set(parameter_defaults)
        for func in cache_transformer.functions.values():
            assert isinstance(func, PositionalArgumentFunction)
            assert set(func.argument_order) == set(map(str, domain_variables))

    def it_reproduces_the_intensities_of_the_uncached_function(
        cached_function_and_transformer, expression_and_parameters, backend: str
    ):
        cached_function, cache_transformer = cached_function_and_transformer
        expression, parameter_defaults = expression_and_parameters
        function = create_parametrized_function(expression, parameter_defaults, backend)

        domain_generator = NumpyDomainGenerator({"x": (-1, +1), "y": (-1, +1)})
        domain = domain_generator.generate(100, NumpyUniformRNG())
        cached_domain = cache_transformer(domain)

        intensities = function(domain)
        cached_intensities = cached_function(cached_domain)
        np.testing.assert_allclose(intensities, cached_intensities)


def describe_UnbinnedNLL():
    def it_computes_the_weighted_likelihood_and_its_gradient():
        x, a, b = sp.symbols("x a b")
        function = create_parametrized_function(
            a * x**2 + b, {a: 1.0, b: 0.5}, backend="jax"
        )
        data = {"x": np.array([0.1, 0.5, 0.9])}
        phsp = {"x": np.linspace(0, 1, num=5), "weights": np.array([1, 2, 1, 2, 1.0])}
        estimator = UnbinnedNLL(function, data, phsp, phsp_volume=2.0)

        def expected_nll(a: float, b: float) -> float:
            intensities = a * data["x"] ** 2 + b
            phsp_intensities = phsp["weights"] * (a * phsp["x"] ** 2 + b)
            normalization = 2.0 * np.mean(phsp_intensities)
            return len(intensities) * np.log(normalization) - np.sum(
                np.log(intensities)
            )

        assert estimator({"a": 1.0, "b": 0.5}) == pytest.approx(expected_nll(1.0, 0.5))
        gradient = estimator.gradient({"a": 1.0, "b": 0.5})
        step = 1e-6
        assert gradient["a"] == pytest.approx(
            (expected_nll(1.0 + step, 0.5) - expected_nll(1.0 - step, 0.5)) / (2 * step)
        )
        assert gradient["b"] == pytest.approx(
            (expected_nll(1.0, 0.5 + step) - expected_nll(1.0, 0.5 - step)) / (2 * step)
        )

    def it_does_not_modify_the_phase_space_sample():
        function = ParametrizedBackendFunction(
            lambda x: x, argument_order=("x",), parameters={}
        )
        phsp = {"x": np.ones(4), "weights": np.full(4, 2.0)}
        estimator = UnbinnedNLL(function, data={"x": np.ones(3)}, phsp=phsp)
        assert estimator({}) == pytest.approx(3 * np.log(2))
        assert estimator({}) == pytest.approx(3 * np.log(2))
        np.testing.assert_array_equal(phsp["x"], np.ones(4))

    @pytest.mark.parametrize(
        ("function", "data", "true_params"),
        [
            (
                gaussian(1.0, 0.1),
                {
                    "x": NUMPY_RNG.normal(0.5, 0.1, 1000),
                },
                {"mu": 0.5},
            ),
            (
                gaussian(1.0, 0.1),
                {
                    "x": NUMPY_RNG.normal(0.5, 0.3, 1000),
                },
                {"mu": 0.5, "sigma": 0.3},
            ),
            (
                gaussian_sum(1.0, 1.0, 0.1, 2.0, 2.0, 0.3),
                {
                    "x": np.append(
                        NUMPY_RNG.normal(
                            1.0,
                            0.1,
                            2000,
                        ),
                        NUMPY_RNG.normal(
                            2.0,
                            0.3,
                            1000,
                        ),
                    )
                },
                {"a2": 0.5},  # ratio should be A1/A2 = 2000/1000 -- A1=1 --> A2=0.5
            ),
            (
                gaussian_sum(1.0, 1.0, 0.1, 1.0, 2.0, 0.3),
                {
                    "x": np.append(
                        NUMPY_RNG.normal(
                            0.9,
                            0.3,
                            1000,
                        ),
                        NUMPY_RNG.normal(
                            2.5,
                            0.1,
                            1000,
                        ),
                    )
                },
                {"mu1": 0.9, "sigma1": 0.3, "mu2": 2.5, "sigma2": 0.1},
            ),
            (
                gaussian_sum(1.0, 1.0, 0.1, 2.0, 2.5, 0.3),
                {
                    "x": np.append(
                        NUMPY_RNG.normal(
                            0.9,
                            0.3,
                            2000,
                        ),
                        NUMPY_RNG.normal(
                            2.5,
                            0.1,
                            1000,
                        ),
                    )
                },
                {"mu1": 0.9, "sigma1": 0.3, "a2": 0.5, "sigma2": 0.1},
            ),
        ],
    )
    def it_recovers_the_parameters_that_generated_the_data(
        function,
        data: DataSample,
        true_params: dict[str, ParameterValue],
        phsp: DataSample,
    ):
        original_parameters = function.parameters
        estimator = UnbinnedNLL(
            function,
            data,
            phsp,
            phsp_volume=6.0,
        )
        minuit2 = Minuit2()
        fit_result = minuit2.optimize(
            estimator,
            initial_parameters=true_params,
        )
        assert function.parameters == original_parameters, "optimize() is not pure"

        par_values = fit_result.parameter_values
        par_errors = fit_result.parameter_errors
        assert par_errors is not None

        assert set(par_values) == set(true_params)
        for par_name, par_value in true_params.items():
            par_error = par_errors[par_name]
            assert isinstance(par_error, float)
            assert abs(par_values[par_name] - par_value) < 4.0 * par_error
            assert par_value == pytest.approx(par_values[par_name], rel=0.1)

    @pytest.mark.parametrize("backend", ["jax", "numba", "numpy", "tensorflow"])
    def it_broadcasts_array_valued_parameters(backend: str):
        x, mu, sigma = sp.symbols("x mu sigma")
        function = create_parametrized_function(
            expression=sp.exp(-(((x - mu) / sigma) ** 2) / 2),
            parameters={mu: 0.5, sigma: 0.1},
            backend=backend,
        )
        rng = np.random.default_rng(seed=0)
        data = {"x": rng.normal(0.5, 0.1, size=2_000)}
        phsp = {"x": rng.uniform(-2.0, 5.0, size=5_000)}
        estimator = UnbinnedNLL(function, data, phsp, phsp_volume=7.0)
        mu_values = np.array([0.4, 0.5, 0.6])
        batched_output = estimator({"mu": mu_values})
        scalar_outputs = [estimator({"mu": value}) for value in mu_values]
        assert batched_output.shape == mu_values.shape
        np.testing.assert_allclose(batched_output, scalar_outputs, rtol=1e-8)

    def it_matches_jax_vmap_for_batched_evaluation():
        jax = pytest.importorskip("jax")
        x, mu, sigma = sp.symbols("x mu sigma")
        function = create_parametrized_function(
            expression=sp.exp(-(((x - mu) / sigma) ** 2) / 2),
            parameters={mu: 0.5, sigma: 0.1},
            backend="jax",
        )
        rng = np.random.default_rng(seed=0)
        data = {"x": rng.normal(0.5, 0.1, size=2_000)}
        phsp = {"x": rng.uniform(-2.0, 5.0, size=5_000)}
        estimator = UnbinnedNLL(function, data, phsp, phsp_volume=7.0)
        mu_values = np.array([0.4, 0.5, 0.6])
        batched_output = estimator({"mu": mu_values})
        vmapped_output = jax.vmap(lambda value: estimator({"mu": value}))(mu_values)
        np.testing.assert_allclose(batched_output, vmapped_output, rtol=1e-8)
