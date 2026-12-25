import numpy as np
import pytest

from tensorwaves.data._data_sample import select_to_numpy


def describe_select_to_numpy():
    @pytest.mark.parametrize("n_selected", [0, 1, 3, 4, 5, 10])
    def it_selects_events_from_jax_arrays(n_selected: int):
        import jax.numpy as jnp

        values = np.arange(20, dtype="float32").reshape(10, 2)
        mask = np.arange(10) >= 10 - n_selected
        selected = select_to_numpy({"p0": jnp.asarray(values)}, mask)  # ty:ignore[invalid-argument-type]
        assert isinstance(selected["p0"], np.ndarray)
        np.testing.assert_array_equal(selected["p0"], values[mask])
