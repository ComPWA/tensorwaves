from __future__ import annotations

import sympy as sp

BACKENDS = ["jax", "numba", "numpy", "tensorflow", "torch"]


def create_breit_wigner(s: sp.Expr, mass: sp.Expr, width: sp.Expr) -> sp.Expr:
    return mass * width / (mass**2 - s - sp.I * mass * width * sp.sqrt(s))
