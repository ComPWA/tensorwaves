import numpy as np
import pytest
import sympy as sp

from tensorwaves.estimator import ChiSquared
from tensorwaves.function.sympy import create_parametrized_function
from tensorwaves.interface import Optimizer
from tensorwaves.optimizer.minuit import Minuit2
from tensorwaves.optimizer.parameter import ParameterFlattener
from tensorwaves.optimizer.scipy import ScipyMinimizer


def describe_ParameterFlattener():
    @pytest.fixture(scope="module")
    def parameter_flattener() -> ParameterFlattener:
        return ParameterFlattener({"var1": 1 + 0j, "var2": 2})

    @pytest.mark.parametrize(
        ("unflattened_parameters", "expected_flattened_parameters"),
        [
            (
                {"var1": 0.5 + 2j, "var2": -1.2},
                {"real_var1": 0.5, "imag_var1": 2.0, "var2": -1.2},
            ),
            (
                {"var1": 0.5 - 6.4j, "var2": -1.2},
                {"real_var1": 0.5, "imag_var1": -6.4, "var2": -1.2},
            ),
        ],
    )
    def it_splits_a_complex_parameter_into_a_real_and_imaginary_part(
        parameter_flattener, unflattened_parameters, expected_flattened_parameters
    ):
        assert (
            parameter_flattener.flatten(unflattened_parameters)
            == expected_flattened_parameters
        )

    @pytest.mark.parametrize(
        ("flattened_parameters", "expected_unflattened_parameters"),
        [
            (
                {"real_var1": 0.5, "imag_var1": 2.0, "var2": -1.2},
                {"var1": 0.5 + 2j, "var2": -1.2},
            ),
            (
                {"real_var1": 0.5, "imag_var1": -6.4, "var2": -1.2},
                {"var1": 0.5 - 6.4j, "var2": -1.2},
            ),
        ],
    )
    def it_recombines_a_real_and_imaginary_part_into_a_complex_parameter(
        parameter_flattener, flattened_parameters, expected_unflattened_parameters
    ):
        assert (
            parameter_flattener.unflatten(flattened_parameters)
            == expected_unflattened_parameters
        )


@pytest.mark.parametrize("optimizer", [Minuit2(), ScipyMinimizer()])
def test_optimizers_reject_symbolic_parameter_names(optimizer: Optimizer):
    a, x = sp.symbols("a x")
    function = create_parametrized_function(a * x, {a: 1.0}, backend="numpy")
    estimator = ChiSquared(function, {"x": np.ones(3)}, np.zeros(3))
    with pytest.raises(TypeError, match=r"got a \(Symbol\)"):
        optimizer.optimize(estimator, {a: 1.0})
