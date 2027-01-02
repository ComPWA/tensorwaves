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
from tensorwaves.estimator import (
    ChiSquared,
    UnbinnedNLL,
    _chunk_backward_pass,
    _chunk_hessian,
    _pack_parameters,
    _separate_backward_pass,
    create_cached_function,
    gradient_creator,
)
from tensorwaves.function import ParametrizedBackendFunction, PositionalArgumentFunction
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.interface import ParametrizedFunction
from tensorwaves.optimizer.minuit import Minuit2

if TYPE_CHECKING:
    from collections.abc import Callable

    from tensorwaves.estimator import EstimatorBackend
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

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow", "torch"])
    def it_sums_the_squared_residuals(backend: EstimatorBackend, linear_function):
        estimator = ChiSquared(linear_function, x_data, y_data, backend=backend)
        assert estimator({}) == 0
        assert estimator({"b": 2}) == 5.0
        assert estimator({"a": 1, "b": 2}) == 14.0
        assert linear_function.parameters == {"a": 0, "b": 1}, (
            "estimator call is not pure"
        )

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow", "torch"])
    def it_scales_the_residuals_with_the_weights(
        backend: EstimatorBackend, linear_function
    ):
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

    @pytest.mark.parametrize("backend", ["jax", "tensorflow"])
    def it_shares_the_compiled_gradient_with_derived_functions(backend: str):
        trace_count = 0

        def linear(a, b, x):
            nonlocal trace_count
            trace_count += 1
            return a + b * x

        function = ParametrizedBackendFunction(
            linear,
            argument_order=("a", "b", "x"),
            parameters={"a": 0.0, "b": 1.0},
            backend=backend,
        )
        x_data = {"x": np.array([0.0, 1.0, 2.0])}
        for default_value in [0.0, 1.0, 2.0]:
            new_function = function.with_parameters({"a": default_value})
            estimator = ChiSquared(new_function, x_data, np.zeros(3))
            gradient = estimator.gradient({"b": 1.0})
            assert gradient == pytest.approx({"b": 6 * default_value + 10})
        assert trace_count == 1, "gradient was recompiled for a derived function"

    @pytest.mark.parametrize("backend", ["jax", "torch"])
    def it_computes_the_hessian_in_parameter_order(backend: str):
        x, z, a = sp.symbols("x z a")
        function = create_parametrized_function(
            expression=sp.Abs(z) ** 2 * x + a * sp.re(z),
            parameters={z: 1j, a: 1.0},
            backend=backend,
        )
        estimator = ChiSquared(
            function,
            domain={"x": np.ones(1)},
            observed_values=np.zeros(1),
        )

        def expected_hessian(re: float, im: float, a: float) -> np.ndarray:
            f = re**2 + im**2 + a * re
            gradient = np.array([2 * re + a, 2 * im, re])
            curvature = np.array([[2, 0, 1], [0, 2, 0], [1, 0, 0]])
            return 2 * np.outer(gradient, gradient) + 2 * f * curvature

        expected = expected_hessian(0.5, -2.0, 3.0)
        hessian = estimator.hessian({"z": 0.5 - 2j, "a": 3.0})
        np.testing.assert_allclose(hessian, expected)
        hessian = estimator.hessian({"z": np.array(0.5 - 2j), "a": np.array(3.0)})  # ty:ignore[invalid-argument-type]
        np.testing.assert_allclose(hessian, expected)
        hessian = estimator.hessian({"a": 3.0, "z": 0.5 - 2j})
        order = [2, 0, 1]
        np.testing.assert_allclose(hessian, expected[np.ix_(order, order)])

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 5])
    @pytest.mark.parametrize("backend", ["jax", "torch"])
    def it_computes_the_same_hessian_in_chunks(backend: str, chunk_size: int):
        x, z, a = sp.symbols("x z a")
        function = create_parametrized_function(
            expression=sp.Abs(z) ** 2 * x + a * sp.re(z),
            parameters={z: 1j, a: 1.0},
            backend=backend,
        )
        data = {"x": np.linspace(1, 2, num=4)}
        parameters = {"z": 0.5 - 2j, "a": 3.0}
        expected_estimator = ChiSquared(
            function,
            domain=data,
            observed_values=np.zeros(4),
        )
        expected = expected_estimator.hessian(parameters)
        estimator = ChiSquared(
            function,
            domain=data,
            observed_values=np.zeros(4),
            hessian_chunk_size=chunk_size,
        )
        np.testing.assert_allclose(estimator.hessian(parameters), expected)

    @pytest.mark.parametrize(
        ("device", "expected_chunk_sizes"), [("cpu", [1]), ("gpu", [])]
    )
    def it_chunks_the_hessian_by_default_on_cpu_only(
        device: str, expected_chunk_sizes: list[int], monkeypatch: pytest.MonkeyPatch
    ):
        chunk_sizes = []

        def chunk_hessian(objective: Callable, chunk_size: int) -> Callable:
            chunk_sizes.append(chunk_size)
            return _chunk_hessian(objective, chunk_size)

        monkeypatch.setattr("jax.default_backend", lambda: device)
        monkeypatch.setattr("tensorwaves.estimator._chunk_hessian", chunk_hessian)
        x, a, b = sp.symbols("x a b")
        function = create_parametrized_function(
            expression=a * b * x,
            parameters={a: 1.0, b: 1.0},
            backend="jax",
        )
        estimator = ChiSquared(
            function,
            domain={"x": np.ones(1)},
            observed_values=np.zeros(1),
        )
        hessian = estimator.hessian({"a": 2.0, "b": 3.0})
        np.testing.assert_allclose(hessian, [[18, 24], [24, 8]])
        assert chunk_sizes == expected_chunk_sizes

    @pytest.mark.parametrize("chunk_size", [None, 1, 2])
    @pytest.mark.parametrize(("device", "n_separated"), [("cpu", 1), ("gpu", 0)])
    def it_separates_the_passes_of_the_hessian_on_cpu_only(
        device: str,
        n_separated: int,
        chunk_size: int | None,
        monkeypatch: pytest.MonkeyPatch,
    ):
        separated = []

        def separate_backward_pass(function: Callable) -> Callable:
            separated.append(function)
            return _separate_backward_pass(function)

        monkeypatch.setattr("jax.default_backend", lambda: device)
        monkeypatch.setattr(
            "tensorwaves.estimator._separate_backward_pass", separate_backward_pass
        )
        monkeypatch.setattr(
            "tensorwaves.estimator._chunk_backward_pass",
            lambda function, _: function,  # only used by the gradient
        )
        x, a, b, n = sp.symbols("x a b n")
        function = create_parametrized_function(
            expression=n * a * b * x,
            parameters={a: 1.0, b: 1.0, n: 1},
            backend="jax",
        )
        estimator = ChiSquared(
            function,
            domain={"x": np.ones(1)},
            observed_values=np.zeros(1),
            hessian_chunk_size=chunk_size,
        )
        hessian = estimator.hessian({"a": 2.0, "b": 3.0})
        np.testing.assert_allclose(hessian, [[18, 24], [24, 8]])
        assert len(separated) == n_separated

    def it_rejects_a_chunk_size_below_one():
        x, a = sp.symbols("x a")
        function = create_parametrized_function(
            expression=a * x,
            parameters={a: 1.0},
            backend="jax",
        )
        with pytest.raises(ValueError, match="at least 1"):
            ChiSquared(
                function,
                domain={"x": np.ones(3)},
                observed_values=np.zeros(3),
                hessian_chunk_size=0,
            )

    def it_differentiates_functions_from_torch_compile():
        x, a, b = sp.symbols("x a b")
        expression = a**2 * sp.exp(-b * x) + a * x
        eager, compiled = (
            ChiSquared(
                create_parametrized_function(
                    expression, {a: 1.0, b: 1.0}, backend="torch", use_jit=use_jit
                ),
                domain={"x": np.linspace(1, 2, num=4)},
                observed_values=np.zeros(4),
            )
            for use_jit in [False, True]
        )
        parameters = {"a": 3.0, "b": 0.5}
        assert float(compiled(parameters)) == pytest.approx(float(eager(parameters)))
        gradient = eager.gradient(parameters)
        assert compiled.gradient(parameters) == pytest.approx(gradient)
        np.testing.assert_allclose(
            compiled.hessian(parameters), eager.hessian(parameters)
        )

    def it_is_not_affected_by_later_changes_to_the_data():
        pytest.importorskip("torch")
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="torch")
        domain = {"x": np.ones(3)}
        estimator = ChiSquared(function, domain, np.zeros(3))
        domain["x"][:] = 10
        assert float(estimator({"a": 2.0})) == pytest.approx(12)

    def it_has_no_hessian_for_numpy():
        x, a = sp.symbols("x a")
        function = create_parametrized_function(
            expression=a * x,
            parameters={a: 1.0},
            backend="numpy",
        )
        estimator = ChiSquared(
            function,
            domain={"x": np.ones(3)},
            observed_values=np.zeros(3),
        )
        with pytest.raises(NotImplementedError, match="back-end numpy"):
            estimator.hessian({"a": 1.0})

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_does_not_keep_the_function_alive(backend: str):
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend=backend)
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        estimator.gradient({"a": 1.0})
        reference = weakref.ref(function)
        del function, estimator
        gc.collect()
        assert reference() is None

    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_rejects_unknown_parameters_in_the_gradient(backend: str):
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend=backend)
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        with pytest.raises(ValueError, match="do not exist in function arguments"):
            estimator.gradient({"c": 1.0})

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow", "torch"])
    @pytest.mark.parametrize("method", ["__call__", "gradient", "hessian"])
    def it_rejects_symbolic_parameter_names(backend: str, method: str):
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend=backend)
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        with pytest.raises(TypeError, match=r"got a \(Symbol\)"):
            getattr(estimator, method)({a: 1.0})

    @pytest.mark.parametrize("backend", ["jax", "numpy", "torch"])
    @pytest.mark.parametrize("to_complex", [complex, np.complex64, np.array])
    def it_preserves_complex_parameter_values(backend: str, to_complex: Callable):
        x, a = sp.symbols("x a")
        function = create_parametrized_function(
            sp.Abs(a * x) ** 2, {a: 1.0}, backend=backend
        )
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        assert estimator({"a": to_complex(1 + 2j)}) == pytest.approx(3 * 5**2)

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow", "torch"])
    def it_ignores_unused_data_columns(backend: str):
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend=backend)
        domain = {
            "x": np.ones(3),
            "label": np.array(["a", "b", "c"]),
        }
        estimator = ChiSquared(function, domain, np.zeros(3))
        assert float(estimator({"a": 2.0})) == pytest.approx(12)
        if backend != "numpy":
            assert estimator.gradient({"a": 2.0}) == pytest.approx({"a": 12})

    def it_supports_jax_transformations():
        import jax

        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="jax")
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        parameters = {"a": 2.0}
        assert jax.jit(estimator)(parameters) == pytest.approx(12)
        assert jax.hessian(estimator)(parameters)["a"]["a"] == pytest.approx(6)
        gradient = gradient_creator(estimator, backend="jax")(parameters)
        assert gradient == pytest.approx({"a": 12})
        assert estimator.gradient(parameters) == pytest.approx({"a": 12})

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

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow", "torch"])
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
        if backend != "numpy":
            gradient = estimator.gradient({"a": 0.0, "b": 1.0})
            assert pytest.approx(gradient["a"]) == 0.0
            assert pytest.approx(gradient["b"]) == 0.0
        else:
            with pytest.raises(NotImplementedError):
                estimator.gradient({"a": 0.0, "b": 1.0})


def describe_create_cached_function():
    @pytest.fixture(
        params=["jax", "numba", "numpy", "tensorflow", "torch"], scope="module"
    )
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

    def it_accepts_matrix_elements_as_variables(backend: str):
        a = sp.Symbol("a")
        M = sp.MatrixSymbol("M", 2, 2)  # ruff:ignore[non-lowercase-variable-in-function]
        expression = a * M[0, 0] + sp.exp(M[1, 1])
        parameters: dict[sp.Basic, ParameterValue] = {a: 1.5}
        cached_function, cache_transformer = create_cached_function(
            expression, parameters, backend, free_parameters={a}
        )
        function = create_parametrized_function(expression, parameters, backend)
        domain = {"M[0, 0]": np.linspace(-1, +1, num=5), "M[1, 1]": np.ones(5)}
        np.testing.assert_allclose(
            cached_function(cache_transformer(domain)), function(domain)
        )

    def it_accepts_matrix_elements_as_parameters(backend: str):
        x = sp.Symbol("x")
        M = sp.MatrixSymbol("M", 2, 2)  # ruff:ignore[non-lowercase-variable-in-function]
        expression = M[0, 0] * sp.exp(x) + M[1, 1] * sp.cos(x) ** 2
        parameters: dict[sp.Basic, ParameterValue] = {M[0, 0]: 1.5, M[1, 1]: -0.7}
        cached_function, cache_transformer = create_cached_function(
            expression, parameters, backend, free_parameters={M[0, 0]}
        )
        assert set(cached_function.parameters) == {"M[0, 0]"}
        function = create_parametrized_function(expression, parameters, backend)
        domain = {"x": np.linspace(-1, +1, num=5)}
        np.testing.assert_allclose(
            cached_function(cache_transformer(domain)), function(domain)
        )
        new_parameters = {"M[0, 0]": 2.5}
        np.testing.assert_allclose(
            cached_function(cache_transformer(domain), new_parameters),
            function(domain, new_parameters),
        )

    def it_accepts_indexed_parameters(backend: str):
        x = sp.Symbol("x")
        p = sp.IndexedBase("p")
        expression = p[0] * sp.exp(x) + p[1] * sp.cos(x) ** 2
        parameters = {p[0]: 1.5, p[1]: -0.7}
        cached_function, cache_transformer = create_cached_function(
            expression, parameters, backend, free_parameters={p[0]}
        )
        assert set(cached_function.parameters) == {"p[0]"}
        function = create_parametrized_function(expression, parameters, backend)
        domain = {"x": np.linspace(-1, +1, num=5)}
        np.testing.assert_allclose(
            cached_function(cache_transformer(domain)), function(domain)
        )

    @pytest.mark.parametrize(
        "parameter",
        [sp.IndexedBase("p")[0], sp.MatrixSymbol("M", 2, 2)[0, 0]],
        ids=str,
    )
    def it_broadcasts_array_valued_parameters(backend: str, parameter: sp.Basic):
        x = sp.Symbol("x")
        expression = parameter * sp.exp(x) + sp.cos(x) ** 2
        cached_function, cache_transformer = create_cached_function(
            expression, {parameter: 1.5}, backend, free_parameters={parameter}
        )
        domain = cache_transformer({"x": np.linspace(-1, +1, num=5)})
        estimator = ChiSquared(cached_function, domain, observed_values=np.ones(5))
        name = str(parameter)
        values = np.array([0.5, 1.5, 2.5])
        np.testing.assert_allclose(
            estimator({name: values}), [estimator({name: value}) for value in values]
        )


def describe_UnbinnedNLL():
    @pytest.mark.parametrize("backend", ["jax", "tensorflow", "torch"])
    def it_computes_the_weighted_likelihood_and_its_gradient(backend: str):
        x, a, b = sp.symbols("x a b")
        function = create_parametrized_function(
            a * x**2 + b, {a: 1.0, b: 0.5}, backend=backend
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

        nll = float(estimator({"a": 1.0, "b": 0.5}))
        assert nll == pytest.approx(expected_nll(1.0, 0.5))
        gradient = estimator.gradient({"a": 1.0, "b": 0.5})
        step = 1e-6
        assert gradient["a"] == pytest.approx(
            (expected_nll(1.0 + step, 0.5) - expected_nll(1.0 - step, 0.5)) / (2 * step)
        )
        assert gradient["b"] == pytest.approx(
            (expected_nll(1.0, 0.5 + step) - expected_nll(1.0, 0.5 - step)) / (2 * step)
        )

    @pytest.mark.parametrize("backend", ["jax", "numpy", "tensorflow", "torch"])
    def it_ignores_unused_data_columns(backend: str):
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend=backend)
        data = {"x": np.ones(3), "label": np.array(["a", "b", "c"])}
        phsp = {**data, "weights": np.full(3, fill_value=2.0)}
        estimator = UnbinnedNLL(function, data, phsp)
        assert float(estimator({"a": 3.0})) == pytest.approx(3 * np.log(2))
        if backend != "numpy":
            assert estimator.gradient({"a": 3.0}) == pytest.approx({"a": 0}, abs=1e-6)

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

    @pytest.mark.parametrize(
        "backend", ["jax", "numba", "numpy", "tensorflow", "torch"]
    )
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

    @pytest.mark.parametrize(
        "backend", ["jax", "numba", "numpy", "tensorflow", "torch"]
    )
    def it_broadcasts_parameter_arrays_against_each_other(backend: str):
        x, mu, sigma = sp.symbols("x mu sigma")
        function = create_parametrized_function(
            expression=sp.exp(-(((x - mu) / sigma) ** 2) / 2),
            parameters={mu: 0.5, sigma: 0.1},
            backend=backend,
        )
        rng = np.random.default_rng(seed=0)
        data = {"x": rng.normal(0.5, 0.1, size=200)}
        phsp = {"x": rng.uniform(-2.0, 5.0, size=500), "weights": rng.uniform(size=500)}
        estimator = UnbinnedNLL(function, data, phsp, phsp_volume=7.0)
        mu_values = np.array([0.4, 0.5, 0.6])
        sigma_values = np.array([0.1, 0.2])
        grid = estimator({"mu": mu_values[:, None], "sigma": sigma_values[None, :]})
        expected = [
            [estimator({"mu": mu, "sigma": sigma}) for sigma in sigma_values]
            for mu in mu_values
        ]
        assert grid.shape == (3, 2)
        np.testing.assert_allclose(grid, expected, rtol=1e-8)

    @pytest.mark.parametrize(
        "backend", ["jax", "numba", "numpy", "tensorflow", "torch"]
    )
    def it_accepts_constant_columns_in_any_order(backend: str):
        """Cached sub-expressions that do not depend on the data are scalars."""
        a, x, y = sp.symbols("a x y")
        function = create_parametrized_function(a * x * y, {a: 1.0}, backend)
        array, constant = np.array([0.5, 1.0, 2.0]), np.array(3.0)
        expected = 3 * np.log(3.5) - np.log(27)
        for data in [{"x": constant, "y": array}, {"y": array, "x": constant}]:
            estimator = UnbinnedNLL(function, data, data)
            assert float(estimator({"a": 1.0})) == pytest.approx(expected)

    @pytest.mark.parametrize("hessian_chunk_size", [None, 1])
    @pytest.mark.parametrize("backend", ["jax", "torch"])
    def it_accepts_constant_columns_in_derivatives(
        backend: str, hessian_chunk_size: int | None
    ):
        a, b, x, y = sp.symbols("a b x y")
        function = create_parametrized_function(
            expression=a * x * y + b,
            parameters={a: 1.0, b: 0.5},
            backend=backend,
        )
        array, constant = np.array([0.5, 1.0, 2.0]), np.array(3.0)
        parameters = {"a": 1.5, "b": 0.7}
        estimator, expected = (
            UnbinnedNLL(
                function,
                data={"x": x_values, "y": array},
                phsp={"x": x_values, "y": array},
                hessian_chunk_size=hessian_chunk_size,
            )
            for x_values in (constant, np.full_like(array, constant))
        )
        expected_gradient = {
            name: complex(value)
            for name, value in expected.gradient(parameters).items()
        }
        assert estimator.gradient(parameters) == pytest.approx(expected_gradient)
        np.testing.assert_allclose(
            estimator.hessian(parameters), expected.hessian(parameters)
        )

    def it_rejects_data_without_arrays():
        a, x = sp.symbols("a x")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="numpy")
        data = {"x": np.array(3.0)}
        with pytest.raises(ValueError, match="all columns are scalars"):
            UnbinnedNLL(function, data, data)

    @pytest.mark.parametrize(
        "backend", ["jax", "numba", "numpy", "tensorflow", "torch"]
    )
    @pytest.mark.parametrize(
        "value", [2.0, np.array([1.0, 2.0])], ids=["scalar", "array"]
    )
    def it_rejects_a_function_that_does_not_depend_on_the_data(backend: str, value):
        a, b = sp.symbols("a b")
        function = create_parametrized_function(a + b, {a: 1.0, b: 0.5}, backend)
        estimator = UnbinnedNLL(function, {"x": np.ones(7)}, {"x": np.ones(50)})
        with pytest.raises(ValueError, match="Expected 7 intensities"):
            estimator({"a": value})

    def it_rejects_array_valued_parameters_in_derivatives():
        pytest.importorskip("jax")
        x, a, b = sp.symbols("x a b")
        function = create_parametrized_function(a * x + b, {a: 1.0, b: 0.5}, "jax")
        sample = {"x": np.ones(7)}
        parameters = {"a": np.array([1.0, 2.0]), "b": 0.5}
        for estimator in (
            UnbinnedNLL(function, sample, sample),
            ChiSquared(function, sample, np.ones(7)),
        ):
            with pytest.raises(ValueError, match=r"scalar parameter values.* for a$"):
                estimator.gradient(parameters)  # ty:ignore[invalid-argument-type]
            with pytest.raises(ValueError, match=r"scalar parameter values.* for a$"):
                estimator.hessian(parameters)  # ty:ignore[invalid-argument-type]

    def it_matches_jax_vmap_for_batched_evaluation():
        # cspell:ignore vmap vmapped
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


def describe_chunked_gradient():
    @pytest.mark.parametrize("n_events", [5, 20, 21, 29, 30])
    def it_agrees_with_the_gradient_over_all_events(n_events: int):
        x, a, b, c, n = sp.symbols("x a b c n")
        expression = sp.Abs(a * x + b) ** 2 + c * x**n + 1
        defaults = {a: 1 + 2j, b: 0.5, c: 0.3, n: 2}
        rng = np.random.default_rng(seed=0)
        data = {"x": rng.uniform(size=n_events)}
        phsp = {"x": rng.uniform(size=33), "weights": rng.uniform(size=33)}
        parameters = {"a": 0.5 - 1j, "c": 0.7}

        function = create_parametrized_function(expression, defaults, backend="jax")
        weights = np.linspace(1, 2, num=n_events)

        def compute_gradients(chunk_size: int) -> list[dict[str, ParameterValue]]:
            estimators = [
                UnbinnedNLL(function, data, phsp, gradient_chunk_size=chunk_size),
                ChiSquared(
                    function,
                    data,
                    np.ones(n_events),
                    weights,
                    gradient_chunk_size=chunk_size,
                ),
            ]
            return [estimator.gradient(parameters) for estimator in estimators]

        expected = compute_gradients(chunk_size=1_000)
        for gradient, expected_gradient in zip(
            compute_gradients(chunk_size=10), expected, strict=True
        ):
            assert set(gradient) == set(expected_gradient)
            for name, value in gradient.items():
                assert complex(value) == pytest.approx(complex(expected_gradient[name]))

    @pytest.mark.parametrize(
        ("device", "chunk_size", "expected_size"),
        [
            ("cpu", None, 9),
            ("cpu", 5, 5),
            ("cpu", 33, 33),
            ("gpu", None, 33),
            ("gpu", 5, 5),
        ],
    )
    def it_limits_the_number_of_events_in_the_backward_pass(
        device: str,
        chunk_size: int | None,
        expected_size: int,
        monkeypatch: pytest.MonkeyPatch,
    ):
        import jax

        monkeypatch.setattr("jax.default_backend", lambda: device)
        monkeypatch.setattr("tensorwaves.estimator._GRADIENT_CHUNK_SIZE", 10)
        differentiated_sizes = []

        # cspell:ignore defjvp primals
        @jax.custom_jvp
        def multiply(a, x):
            return a * x

        @multiply.defjvp
        def multiply_jvp(primals, tangents):
            a, x = primals
            differentiated_sizes.append(len(x))
            return a * x, tangents[0] * x

        function = ParametrizedBackendFunction(
            multiply, argument_order=("a", "x"), parameters={"a": 2.0}, backend="jax"
        )
        estimator = ChiSquared(
            function,
            domain={"x": np.ones(33)},
            observed_values=np.zeros(33),
            gradient_chunk_size=chunk_size,
        )
        assert estimator.gradient({"a": 2.0}) == pytest.approx({"a": 2 * 2 * 33})
        assert set(differentiated_sizes) == {expected_size}

    def it_separates_the_forward_pass_from_the_estimator():
        import jax

        def compute_sum(parameters: dict) -> jax.Array:
            function = _chunk_backward_pass(lambda data, p: p["a"] * data["x"], 10)
            return function({"x": np.ones(33)}, parameters).sum()

        # cspell:ignore eqns jaxpr
        program = jax.make_jaxpr(jax.grad(compute_sum))({"a": 2.0})
        operations = [equation.primitive.name for equation in program.eqns]
        assert "optimization_barrier" in operations[: operations.index("scan")]

    def it_supports_dependent_events_if_the_chunk_size_covers_the_sample():
        import jax.numpy as jnp

        function = ParametrizedBackendFunction(
            lambda a, x: x**a / jnp.mean(x**a),
            argument_order=("a", "x"),
            parameters={"a": 2.0},
            backend="jax",
        )
        x = np.linspace(1, 2, num=33)
        estimator = ChiSquared(function, {"x": x}, np.zeros(33), gradient_chunk_size=33)
        step = 1e-5
        difference = estimator({"a": 2 + step}) - estimator({"a": 2 - step})
        slope = float(difference) / (2 * step)
        gradient = estimator.gradient({"a": 2.0})
        assert gradient["a"] == pytest.approx(slope, rel=1e-6)

    def it_rejects_a_chunk_size_below_one():
        x, a = sp.symbols("x a")
        function = create_parametrized_function(a * x, {a: 1.0}, backend="jax")
        sample = {"x": np.ones(3)}
        with pytest.raises(ValueError, match=r"Gradient chunk size .* at least 1"):
            UnbinnedNLL(function, sample, sample, gradient_chunk_size=0)

    def it_supports_scalar_columns():
        x, y, a = sp.symbols("x y a")
        function = create_parametrized_function(a * x * y, {a: 1.0}, backend="jax")
        domain = {"x": np.ones(33), "y": np.array(2.0)}
        estimator = ChiSquared(function, domain, np.zeros(33), gradient_chunk_size=10)
        assert estimator.gradient({"a": 1.0}) == pytest.approx({"a": 2 * 4 * 33})

    def it_supports_functions_that_do_not_depend_on_the_data():
        function = ParametrizedBackendFunction(
            lambda a, x: a,  # ruff:ignore[unused-lambda-parameter]
            argument_order=("a", "x"),
            parameters={"a": 2.0},
            backend="jax",
        )
        estimator = ChiSquared(
            function, {"x": np.ones(33)}, np.zeros(33), gradient_chunk_size=10
        )
        assert estimator.gradient({"a": 2.0}) == pytest.approx({"a": 2 * 2 * 33})


def describe_packed_parameters():
    """On a GPU, JAX estimators get all parameter values in a single array."""

    @pytest.fixture
    def packed_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
        calls = []

        def pack_parameters(parameters, default_parameters):
            result = _pack_parameters(parameters, default_parameters)
            calls.append(result[0])
            return result

        monkeypatch.setattr("jax.default_backend", lambda: "gpu")
        monkeypatch.setattr("tensorwaves.estimator._pack_parameters", pack_parameters)
        return calls

    def _create_estimators(
        dtype: str = "float64",
    ) -> tuple[UnbinnedNLL, ChiSquared]:
        x, a, b, c, n = sp.symbols("x a b c n")
        function = create_parametrized_function(
            expression=sp.Abs(a * x + b) ** 2 + c * x**n + 1,
            parameters={a: 1 + 2j, b: 0.5, c: 0.3, n: 2},
            backend="jax",
        )
        rng = np.random.default_rng(seed=0)
        data = {"x": rng.uniform(size=20).astype(dtype)}
        phsp = {k: rng.uniform(size=33).astype(dtype) for k in ("x", "weights")}
        observed_values, weights = rng.uniform(size=(2, 20)).astype(dtype)
        return (
            UnbinnedNLL(function, data, phsp),
            ChiSquared(function, data, observed_values, weights),
        )

    @pytest.mark.parametrize(
        "parameters",
        [
            {"c": 0.7, "a": 0.5 - 1j},
            {"a": 0.5, "b": 1 + 1j, "c": 0.7},
            {"a": np.complex64(1j), "b": 1, "c": np.float32(0.5)},
            {},
        ],
    )
    def it_gives_the_same_results_as_separate_parameters(
        parameters: dict, packed_calls, monkeypatch: pytest.MonkeyPatch
    ):
        packed = [(f(parameters), f.gradient(parameters)) for f in _create_estimators()]
        assert len(packed_calls) == 4
        monkeypatch.setattr("jax.default_backend", lambda: "cpu")
        expected = [
            (f(parameters), f.gradient(parameters)) for f in _create_estimators()
        ]
        assert len(packed_calls) == 4
        for (value, gradient), (expected_value, expected_gradient) in zip(
            packed, expected, strict=True
        ):
            assert float(value) == pytest.approx(float(expected_value))
            assert set(gradient) == set(expected_gradient) == set(parameters)
            for name, derivative in gradient.items():
                expected_derivative = expected_gradient[name]
                assert np.isrealobj(derivative) == np.isrealobj(expected_derivative)
                assert complex(derivative) == pytest.approx(
                    complex(expected_derivative)
                )

    def it_keeps_single_precision(packed_calls):
        for estimator in _create_estimators("float32"):
            assert np.asarray(estimator({"c": 0.7})).dtype == np.float32
            estimator.gradient({"c": 0.7})
        assert not packed_calls

    def it_still_accepts_arrays_and_jax_transformations(packed_calls):
        import jax

        for estimator in _create_estimators():
            values = estimator({"c": np.array([0.3, 0.7])})
            assert not packed_calls
            assert values[1] == pytest.approx(float(estimator({"c": 0.7})))
            gradient = jax.grad(lambda c, f=estimator: f({"c": c}))(0.7)
            assert gradient == pytest.approx(estimator.gradient({"c": 0.7})["c"])
            packed_calls.clear()

    def it_uses_the_defaults_of_derived_functions(packed_calls):
        x, a, b = sp.symbols("x a b")
        function = create_parametrized_function(a * x + b, {a: 1.0, b: 0.0}, "jax")
        derived_function = function.with_parameters({"b": 1.0})
        values = [
            float(ChiSquared(f, {"x": np.ones(3)}, np.zeros(3))({"a": 2.0}))
            for f in (function, derived_function)
        ]
        assert values == [12, 27]
        assert len(packed_calls) == 2

    def it_compiles_once_per_function(packed_calls):
        jax = pytest.importorskip("jax")
        n_traces = 0

        def linear(a, x):
            nonlocal n_traces
            n_traces += 1
            return a * x

        function = ParametrizedBackendFunction(
            jax.jit(linear), ("a", "x"), {"a": 1.0}, backend="jax"
        )
        for observed_value in (0.0, 1.0):
            estimator = ChiSquared(
                function, {"x": np.ones(3)}, np.full(3, observed_value)
            )
            for a in (1, 2.0, np.float64(3.0)):
                estimator({"a": a})
        estimator({})
        assert n_traces == 1
        assert len(packed_calls) == 7

    def it_does_not_compile_functions_without_jit(packed_calls):
        function = ParametrizedBackendFunction(
            lambda a, x: a * np.asarray(x),  # cannot be traced
            argument_order=("a", "x"),
            parameters={"a": 1.0},
            backend="jax",
        )
        estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
        assert estimator({"a": 2.0}) == pytest.approx(12)
        assert not packed_calls

    def it_rejects_a_function_that_does_not_depend_on_the_data(packed_calls):
        a, b = sp.symbols("a b")
        function = create_parametrized_function(a + b, {a: 1.0, b: 0.5}, "jax")
        estimator = UnbinnedNLL(function, {"x": np.ones(7)}, {"x": np.ones(50)})
        with pytest.raises(ValueError, match="Expected 7 intensities"):
            estimator({"a": 2.0})
        assert len(packed_calls) == 1
