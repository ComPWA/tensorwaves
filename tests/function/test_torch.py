# ruff: file-ignore[suspicious-pickle-import, suspicious-pickle-usage]
# cspell:ignore sinc
import operator
import pickle

import numpy as np
import pytest
import sympy as sp

from tensorwaves.estimator import (
    ChiSquared,
    UnbinnedNLL,
    gradient_creator,
    jacobian_creator,
)
from tensorwaves.function._backend import find_function
from tensorwaves.function._torch import CompiledFunction, array, asarray, create_hessian
from tensorwaves.function.sympy import create_function, create_parametrized_function

torch = pytest.importorskip("torch")

x, y = sp.symbols("x y")


def describe_CompiledFunction():
    def it_can_be_pickled_after_compilation():
        """Downstream packages cache functions to disk with :mod:`!cloudpickle`."""
        function = CompiledFunction(operator.neg)
        values = np.array([1.0, 2.0])
        function(values)
        unpickled_function = pickle.loads(pickle.dumps(function))
        np.testing.assert_allclose(unpickled_function(values), -values)


def describe_array():
    def it_copies_the_data():
        values = np.ones(3)
        tensor = array(values)
        values[:] = 0
        assert tensor.tolist() == [1, 1, 1]


def describe_asarray():
    def it_accepts_read_only_arrays():
        values = np.ones(3)
        values.flags.writeable = False
        assert asarray(values).tolist() == [1, 1, 1]

    def it_accepts_jax_arrays():
        import jax.numpy as jnp

        assert asarray(jnp.ones(3)).tolist() == [1, 1, 1]


def describe_create_hessian():
    @pytest.mark.parametrize(("chunk_size", "expected"), [(None, 1), (2, 2)])
    def it_computes_one_row_at_a_time_by_default_on_cpu(
        chunk_size: int | None, expected: int, monkeypatch: pytest.MonkeyPatch
    ):
        chunk_sizes = []
        jacrev = torch.func.jacrev  # cspell:ignore jacrev

        def spy(function, chunk_size):
            chunk_sizes.append(chunk_size)
            return jacrev(function, chunk_size=chunk_size)

        monkeypatch.setattr(torch.func, "jacrev", spy)
        hessian = create_hessian(lambda x: x[0] ** 2 * x[1], chunk_size)
        np.testing.assert_allclose(hessian(np.array([2.0, 3.0])), [[6, 4], [4, 0]])
        assert chunk_sizes == [expected]


def describe_jacobian_creator():
    def it_differentiates_functions_from_torch_compile():
        function = create_function(x**2 * sp.exp(y), backend="torch", use_jit=True)
        values = np.array([1.0, 2.0])
        jacobian = jacobian_creator(
            lambda parameters: function({"x": values, **parameters}), backend="torch"
        )
        expected = values**2 * np.exp(0.5)
        np.testing.assert_allclose(jacobian({"y": 0.5})["y"], expected)


def describe_find_function():
    @pytest.mark.parametrize("name", ["mean", "sum"])
    def it_reduces_numpy_arrays(name: str):
        values = np.array([[1.0, 2.0], [3.0, 5.0]])
        torch_function = find_function(name, "torch")
        numpy_function = find_function(name, "numpy")
        assert torch_function(values).item() == numpy_function(values)
        np.testing.assert_allclose(
            torch_function(values, axis=-1), numpy_function(values, axis=-1)
        )


def describe_inference_mode():
    """PyTorch does not record operations for differentiation in this mode."""

    @pytest.mark.parametrize("create_in_inference_mode", [False, True])
    @pytest.mark.parametrize("estimator_type", ["ChiSquared", "UnbinnedNLL"])
    def it_does_not_affect_estimator_derivatives(
        estimator_type: str, create_in_inference_mode: bool
    ):
        function = create_parametrized_function(
            sp.exp(-((x * y) ** 2)), {y: 1.0}, backend="torch"
        )
        data = {"x": np.array([0.1, 0.5, 0.8])}
        parameters = {"y": 0.7}

        def create_estimator() -> ChiSquared | UnbinnedNLL:
            if estimator_type == "ChiSquared":
                return ChiSquared(function, data, observed_values=np.ones(3))
            return UnbinnedNLL(function, data, phsp={"x": np.ones(3)})

        reference = create_estimator()
        expected_gradient = reference.gradient(parameters)
        assert expected_gradient["y"] != 0
        with torch.inference_mode(create_in_inference_mode):
            estimator = create_estimator()
        with torch.inference_mode():
            gradient = estimator.gradient(parameters)
            hessian = estimator.hessian(parameters)
        assert gradient == pytest.approx(expected_gradient)
        np.testing.assert_allclose(hessian, reference.hessian(parameters))

    def it_does_not_affect_derivatives_of_functions():
        def function(parameters):
            return parameters["y"] ** 2

        with torch.inference_mode():
            gradient = gradient_creator(function, backend="torch")({"y": 3.0})
            jacobian = jacobian_creator(function, backend="torch")({"y": 3.0})
        assert gradient == {"y": 6}
        assert jacobian == {"y": 6}


def describe_create_function():
    @pytest.mark.parametrize(
        "expression",
        [
            sp.sqrt(2) * x,
            sp.exp(y) * x,
            x**-3 + (x + sp.I * y) ** 5,
            sp.Piecewise((x, x < 0), (x**2, x < 1), (1, True)),
            sp.Piecewise((x, (x > 0) & (x < 1) & (y > 0)), (y, True)),
            sp.Piecewise((x, (x < 0) | (x > 1)), (y, True)),
            sp.Max(x, y, 1) + sp.Min(x, y, 1),
            sp.im(x) + sp.im(x * sp.I),
            sp.conjugate(x + sp.I * y),
            sp.arg(x + sp.I),
            sp.atan2(y, x),
            sp.sign(x),
            sp.sign(x + sp.I * y),
            sp.Mod(x, 2),
            sp.Heaviside(x),
            sp.sinc(x),
        ],
        ids=str,
    )
    @pytest.mark.parametrize("use_cse", [False, True])
    def it_evaluates_like_numpy(expression: sp.Expr, use_cse: bool):
        values = np.array([-0.5, 0.5, 2.0])
        torch_function, numpy_function = (
            create_function(expression, backend, use_cse=use_cse)
            for backend in ["torch", "numpy"]
        )
        result = torch_function({"x": values, "y": 0.7})
        assert isinstance(result, torch.Tensor)
        expected = numpy_function({"x": values, "y": np.full(3, 0.7)})
        np.testing.assert_allclose(result, expected)

    def it_boosts_four_momenta_like_numpy():
        from ampform.kinematics.lorentz import (
            ArrayMultiplication,
            ArraySize,
            BoostMatrix,
            BoostZMatrix,
            FourMomentumSymbol,
            RotationYMatrix,
            RotationZMatrix,
        )

        p = FourMomentumSymbol("p", shape=[])
        expression = ArrayMultiplication(
            BoostZMatrix(x, ArraySize(x)),
            RotationYMatrix(x, ArraySize(x)),
            RotationZMatrix(x, ArraySize(x)),
            BoostMatrix(p),
            p,
        )
        data = {
            "p": np.array([[3.0, 0.1, 0.2, 0.5], [4.0, 1.0, 0.2, 0.7]]),
            "x": np.array([0.1, 0.2]),
        }
        torch_function, numpy_function = (
            create_function(expression.doit(), backend)
            for backend in ["torch", "numpy"]
        )
        np.testing.assert_allclose(
            torch_function(data), numpy_function(data), atol=1e-12
        )

    @pytest.mark.parametrize("dtype", ["complex64", "float32"])
    def it_preserves_single_precision(dtype: str):
        function = create_function(sp.sqrt(2) * x**2 * y, backend="torch")
        result = function({"x": np.ones(3, dtype), "y": 1.5})
        assert str(result.dtype) == f"torch.{dtype}"
