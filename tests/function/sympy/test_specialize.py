# ruff: file-ignore[suspicious-pickle-import, suspicious-pickle-usage]
import pickle

import cloudpickle
import numpy as np
import pytest
import sympy as sp

from tensorwaves.function import get_source_code
from tensorwaves.function.sympy import create_function
from tensorwaves.function.sympy._specialize import SpecializedFunction

from . import BACKENDS

x, y = sp.symbols("x y")
EXPRESSION = sp.Abs(x + sp.I * y) ** 2
DATA = {"x": np.array([1.0, 2.0]), "y": np.array([0.5, 1.5])}


def describe_SpecializedFunction():
    def it_generates_code_once_per_combination_of_argument_types():
        n_calls = 0

        def generate(_):
            nonlocal n_calls
            n_calls += 1
            return lambda x: x

        function = SpecializedFunction(x, [x], generate)
        for value in (1.0, 2.0, 1j, np.ones(2), np.ones(3), np.ones(2, "complex64")):
            function(value)
        assert n_calls == 4


@pytest.mark.parametrize("is_called", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_cloudpickle(backend: str, is_called: bool):
    function = create_function(EXPRESSION, backend)
    if is_called:
        function(DATA)
    imported_function = cloudpickle.loads(cloudpickle.dumps(function))
    np.testing.assert_allclose(imported_function(DATA), [1.25, 6.25])


@pytest.mark.parametrize("is_called", [False, True])
@pytest.mark.parametrize("backend", ["numba", "numpy", "torch"])
def test_pickle(backend: str, is_called: bool):
    """The functions that JAX and TensorFlow compile require :mod:`!cloudpickle`."""
    function = create_function(EXPRESSION, backend)
    if is_called:
        function(DATA)
    imported_function = pickle.loads(pickle.dumps(function))
    np.testing.assert_allclose(imported_function(DATA), [1.25, 6.25])


def test_unpickle_without_initialized_jax():
    """A new process does not enable double precision before it calls the function."""
    jax = pytest.importorskip("jax")
    pickled_function = cloudpickle.dumps(create_function(EXPRESSION, "jax"))
    jax.config.update("jax_enable_x64", False)
    try:
        result = cloudpickle.loads(pickled_function)(DATA)
    finally:
        jax.config.update("jax_enable_x64", True)
    np.testing.assert_allclose(result, [1.25, 6.25], rtol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_source_code_contains_only_real_numbers(backend: str):
    src = get_source_code(create_function(EXPRESSION, backend))
    assert "1j" not in src
    assert "abs" not in src


@pytest.mark.parametrize("exponent", [-1, -2])
@pytest.mark.parametrize("use_cse", [False, True])
def test_jax_differentiates_negative_powers_without_generic_power(
    exponent: int, use_cse: bool
):
    jax = pytest.importorskip("jax")
    function = create_function(
        (x + 1) ** exponent, "jax", use_cse=use_cse, use_jit=False
    )
    derivative = jax.grad(lambda value: function({"x": value}))
    assert derivative(1.0) == pytest.approx(exponent * 2.0 ** (exponent - 1))
    # cspell:ignore eqns jaxpr
    program = jax.make_jaxpr(derivative)(1.0)
    assert "pow" not in {equation.primitive.name for equation in program.eqns}
