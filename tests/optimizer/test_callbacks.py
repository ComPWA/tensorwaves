from __future__ import annotations

from textwrap import dedent
from typing import TYPE_CHECKING

import numpy as np
import pytest
from yaml.constructor import ConstructorError

from tensorwaves.optimizer.callbacks import CallbackList, YAMLSummary

if TYPE_CHECKING:
    from pathlib import Path


def describe_CallbackList():
    def it_compares_equal_when_it_wraps_the_same_callbacks():
        assert CallbackList([]) == CallbackList([])


def describe_YAMLSummary():
    def it_loads_the_real_and_complex_parameters_it_writes(tmp_path: Path):
        filename = tmp_path / "fit.yml"
        parameters = {"a": np.float64(1.5), "b": np.complex128(1 - 2j), "c": 3}
        summary = YAMLSummary(filename)
        summary.on_optimize_start()
        summary.on_optimize_end({"parameters": parameters})
        assert YAMLSummary.load_latest_parameters(filename) == parameters
        expected = """
            parameters:
              a: 1.5
              b: 1-2j
              c: 3.0
            """
        assert filename.read_text().strip() == dedent(expected).strip()

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("1e-7", 1e-7),
            ("1.5+2e-3j", 1.5 + 2e-3j),
            ("-2j", -2j),
            ("inf-1j", complex("inf-1j")),
            ("!!python/complex '1.0+2.0j'", 1 + 2j),
        ],
    )
    def it_loads_numbers_in_python_notation(
        value: str, expected: complex, tmp_path: Path
    ):
        filename = tmp_path / "fit.yml"
        filename.write_text(f"parameters:\n  a: {value}\n")
        loaded = YAMLSummary.load_latest_parameters(filename)["a"]
        assert loaded == expected
        assert type(loaded) is type(expected)

    def it_rejects_a_string_that_is_not_a_number(tmp_path: Path):
        filename = tmp_path / "fit.yml"
        filename.write_text("parameters:\n  a: 1 + 2j\n")
        with pytest.raises(ValueError, match="complex"):
            YAMLSummary.load_latest_parameters(filename)

    def it_does_not_execute_code_from_a_log(tmp_path: Path):
        filename = tmp_path / "fit.yml"
        created_directory = tmp_path / "created"
        content = f"""\
            parameters:
              a: !!python/object/apply:os.mkdir ["{created_directory}"]
            """
        filename.write_text(dedent(content))
        with pytest.raises(ConstructorError, match=r"python/object/apply:os\.mkdir"):
            YAMLSummary.load_latest_parameters(filename)
        assert not created_directory.exists()
