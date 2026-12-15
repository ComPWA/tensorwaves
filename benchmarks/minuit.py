# cspell: ignore nfcn ngrad nhessian
"""Run python benchmarks/minuit.py MODE for numerical, grad, g2 or hessian.

Reports first MIGRAD seconds, median seconds over 31 resets, then counts for objective,
gradient, diagonal and full Hessian evaluations.
"""

from statistics import median
from sys import argv
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from tensorwaves.estimator import ChiSquared
from tensorwaves.function import ParametrizedBackendFunction
from tensorwaves.optimizer.minuit import Minuit2


@jax.jit
def gaussian(x, amplitude, center, width):
    return amplitude * jnp.exp(-0.5 * ((x - center) / width) ** 2)


def main(mode: str) -> None:
    initial = {"amplitude": 1.5, "center": -0.2, "width": 1.3}
    model = ParametrizedBackendFunction(
        function=gaussian, argument_order=("x", *initial), parameters=initial
    )
    x = np.linspace(-5, 5, 10000)
    estimator = ChiSquared(
        model, {"x": x}, 2 * np.exp(-0.5 * (x - 0.3) ** 2), backend="jax"
    )
    optimizer = Minuit2(
        use_analytic_gradient=mode == "grad",
        second_derivative=mode if mode in {"g2", "hessian"} else None,
    )
    result = optimizer.optimize(estimator, initial)
    m = result.specifics
    assert m is not None
    times = []
    for _ in range(31):
        m.reset()
        start = perf_counter()
        m.migrad()
        times.append(perf_counter() - start)
        assert m.valid
        np.testing.assert_allclose(list(m.values), [2, 0.3, 1], atol=0.001)
    print(
        mode, result.execution_time, median(times), m.nfcn, m.ngrad, m.ng2, m.nhessian
    )


if __name__ == "__main__":
    main(argv[1])
