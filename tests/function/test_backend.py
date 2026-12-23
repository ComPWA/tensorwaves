# ruff: file-ignore[suspicious-pickle-import, suspicious-pickle-usage]
import operator
import pickle

import numpy as np
import pytest
import sympy as sp

from tensorwaves.function._backend import (
    _TensorFlowFunction,
    find_function,
    get_jit_compile_decorator,
)
from tensorwaves.function.sympy import create_parametrized_function


def describe_find_function():
    def it_finds_jax_numpy_functions():
        import jax.numpy as jnp

        assert find_function("array", backend="jax") is jnp.array
        assert find_function("linspace", backend="jax") is jnp.linspace
        assert find_function("mean", backend="jax") is jnp.mean

    def it_finds_numpy_functions():
        assert find_function("array", backend="numpy") is np.array
        assert find_function("linspace", backend="numpy") is np.linspace
        assert find_function("log", backend="numpy") is np.log
        assert find_function("mean", backend="numpy") is np.mean

    def it_falls_back_to_numpy_for_numba():
        assert find_function("mean", backend="numba") is np.mean

    @pytest.mark.tensorflow
    def it_finds_tensorflow_functions():
        import tensorflow as tf
        import tensorflow.experimental.numpy as tnp  # ty:ignore[import-not-found]

        assert find_function("array", backend="tensorflow") is tnp.array
        assert find_function("linspace", backend="tensorflow") is tnp.linspace
        assert find_function("mean", backend="tensorflow") is tnp.mean
        assert find_function("Tensor", backend="tensorflow") is tf.Tensor

    def it_rejects_the_removed_tensorflow_alias():
        with pytest.raises(ValueError, match='Could not find function "array"'):
            find_function("array", backend="tf")


@pytest.mark.tensorflow
def describe_tensorflow_compilation():
    @pytest.fixture
    def unsupported_function():
        """Create a function with string operations, which XLA cannot compile."""
        import tensorflow as tf

        def function(x):
            return tf.strings.to_number(tf.strings.as_string(x), tf.float64)

        return function

    def it_falls_back_to_graph_mode_if_xla_does_not_support_an_operation(
        unsupported_function,
    ):
        compiled = get_jit_compile_decorator("tensorflow", use_jit=None)(
            unsupported_function
        )
        x = np.array([1.0, 2.0])
        with pytest.warns(UserWarning, match="without XLA"):
            result = compiled(x)
        np.testing.assert_allclose(result, x)
        np.testing.assert_allclose(compiled(x), x)

    def it_raises_if_xla_is_requested_explicitly(unsupported_function):
        import tensorflow as tf

        compiled = get_jit_compile_decorator("tensorflow", use_jit=True)(
            unsupported_function
        )
        with pytest.raises(tf.errors.InvalidArgumentError, match="unsupported"):
            compiled(np.array([1.0, 2.0]))

    def it_does_not_retrace_for_new_parameter_values():
        n_traces = 0

        def function(x, a):
            nonlocal n_traces
            n_traces += 1
            return a * x

        compiled = get_jit_compile_decorator("tensorflow", use_jit=None)(function)
        x = np.array([1.0, 2.0])
        for a in [1.0, 2.0, 3.0]:
            np.testing.assert_allclose(compiled(x, a), a * x)
        assert n_traces == 1

    @pytest.mark.parametrize("dtype", ["complex64", "complex128", "float32", "float64"])
    @pytest.mark.parametrize("parameter", [2, 1.5, 1 + 0.5j])
    def it_evaluates_like_eager_mode(dtype: str, parameter: complex):
        a, x = sp.symbols("a x")
        expression = a * x**2 + sp.sqrt(x + 1) + x**-3 + x**5
        data = {"x": np.array([0.5, 1.0, 2.0], dtype)}
        eager, compiled = (
            create_parametrized_function(
                expression, {a: parameter}, backend="tensorflow", use_jit=use_jit
            )(data)
            for use_jit in [False, None]
        )
        assert compiled.dtype == eager.dtype
        np.testing.assert_allclose(compiled, eager, rtol=1e-5)

    def it_can_be_pickled_after_compilation():
        """Downstream packages cache functions to disk with :mod:`!cloudpickle`."""
        function = _TensorFlowFunction(operator.pos, allow_fallback=True)
        x = np.array([1.0, 2.0])
        function(x)
        np.testing.assert_allclose(pickle.loads(pickle.dumps(function))(x), x)
