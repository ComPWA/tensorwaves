from __future__ import annotations

import math
from textwrap import dedent
from typing import TYPE_CHECKING

import attrs
import numpy as np
import pytest
from yaml.constructor import ConstructorError

from tensorwaves.interface import Estimator
from tensorwaves.optimizer.callbacks import CallbackList, CSVSummary, YAMLSummary
from tensorwaves.optimizer.minuit import Minuit2
from tensorwaves.optimizer.scipy import ScipyMinimizer

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from tensorwaves.interface import ParameterValue


class ComplexParabola(Estimator):
    def __call__(self, parameters: Mapping[str, ParameterValue], /) -> float:  # ty:ignore[incompatible-method-override]
        return abs(parameters["z"] - (1 - 2j)) ** 2 + abs(parameters["a"] - 3) ** 2

    def gradient(
        self, parameters: Mapping[str, ParameterValue], /
    ) -> dict[str, ParameterValue]:
        raise NotImplementedError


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

    def describe_load_fit_result():
        @pytest.mark.parametrize("optimizer_type", [Minuit2, ScipyMinimizer])
        def it_restores_everything_except_the_specifics(
            optimizer_type: type[Minuit2 | ScipyMinimizer], tmp_path: Path
        ):
            filename = tmp_path / "fit.yml"
            callback = CallbackList([
                CSVSummary(tmp_path / "fit.csv"),
                YAMLSummary(filename),
            ])
            initial_parameters = {"z": 0.5 + 0j, "a": 1}
            result = optimizer_type(callback=callback).optimize(
                ComplexParabola(), initial_parameters
            )
            assert result.initial_parameters == initial_parameters
            assert result.specifics is not None
            loaded = YAMLSummary.load_fit_result(filename)
            assert loaded == attrs.evolve(result, specifics=None)
            assert loaded.initial_parameters is not None
            assert isinstance(loaded.initial_parameters["z"], complex)

        def it_has_no_execution_time_if_git_friendly(tmp_path: Path):
            filename = tmp_path / "fit.yml"
            optimizer = Minuit2(callback=YAMLSummary(filename, git_friendly=True))
            result = optimizer.optimize(ComplexParabola(), {"z": 0j, "a": 1.0})
            assert "time" not in filename.read_text()
            loaded = YAMLSummary.load_fit_result(filename)
            assert math.isnan(loaded.execution_time)
            assert loaded.parameter_errors == result.parameter_errors

        def it_rejects_the_log_of_an_unfinished_fit(tmp_path: Path):
            filename = tmp_path / "fit.yml"
            filename.write_text("function_call: 10\nparameters:\n  a: 1.0\n")
            with pytest.raises(ValueError, match="finished optimization"):
                YAMLSummary.load_fit_result(filename)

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
