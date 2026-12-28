from __future__ import annotations

import csv
import math
from textwrap import dedent
from typing import IO, TYPE_CHECKING, Any

import attrs
import numpy as np
import pytest
import yaml
from yaml.constructor import ConstructorError

from tensorwaves.interface import Estimator
from tensorwaves.optimizer.callbacks import CallbackList, CSVSummary, YAMLSummary
from tensorwaves.optimizer.minuit import Minuit2, MinuitSpecifics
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


def describe_CSVSummary():
    def it_logs_the_fit_status_and_errors_in_the_last_row(tmp_path: Path):
        filename = tmp_path / "fit.csv"
        optimizer = Minuit2(callback=CSVSummary(filename))
        result = optimizer.optimize(ComplexParabola(), {"z": 0j, "a": 1.0})
        assert result.parameter_errors is not None

        first_row, *_, last_row = csv.DictReader(filename.read_text().splitlines())
        assert not first_row["minimum_valid"]
        assert not first_row["a_error"]
        assert last_row["minimum_valid"] == "True"

        loaded = CSVSummary.load_latest_parameters(filename)
        assert loaded["minimum_valid"] is True
        assert loaded["execution_time"] == result.execution_time
        assert loaded["a_error"] == result.parameter_errors["a"]
        assert loaded["z_error"] == result.parameter_errors["z"]

    def it_omits_unknown_values_when_the_fit_was_aborted(tmp_path: Path):
        filename = tmp_path / "fit.csv"
        summary = CSVSummary(filename)
        logs = {
            "time": 0,
            "optimizer": "Minuit2",
            "estimator": {"type": "ChiSquared", "value": 1.0},
            "parameters": {"a": 1.5},
        }
        summary.on_optimize_start(logs)
        summary.on_function_call_end(1, logs)
        del summary
        loaded = CSVSummary.load_latest_parameters(filename)
        assert loaded["a"] == 1.5
        assert not {"a_error", "execution_time", "minimum_valid"} & set(loaded)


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
            assert attrs.evolve(loaded, specifics=None) == attrs.evolve(
                result, specifics=None
            )
            assert (loaded.specifics is None) == (optimizer_type is ScipyMinimizer)
            assert loaded.initial_parameters is not None
            assert isinstance(loaded.initial_parameters["z"], complex)

        def it_restores_the_covariance_matrix_of_minuit(tmp_path: Path):
            filename = tmp_path / "fit.yml"
            optimizer = Minuit2(callback=YAMLSummary(filename))
            result = optimizer.optimize(ComplexParabola(), {"z": 0j, "a": 1.0})
            assert result.specifics is not None
            expected = result.specifics.covariance
            loaded = YAMLSummary.load_fit_result(filename)
            assert isinstance(loaded.specifics, MinuitSpecifics)
            covariance = loaded.specifics.covariance
            assert covariance is not None
            assert covariance.shape == (3, 3)
            assert covariance.to_dict() == expected.to_dict()
            np.testing.assert_array_equal(
                covariance.correlation(), expected.correlation()
            )
            _, matrix = filename.read_text().split("covariance:\n")
            assert len(matrix.splitlines()) == 3

        def it_ignores_specifics_without_a_registered_serializer(tmp_path: Path):
            filename = tmp_path / "fit.yml"
            optimizer = Minuit2(callback=YAMLSummary(filename))
            optimizer.optimize(ComplexParabola(), {"z": 0j, "a": 1.0})
            content = filename.read_text()
            filename.write_text(content.replace("iminuit.Minuit", "unknown"))
            assert YAMLSummary.load_fit_result(filename).specifics is None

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

        def it_rejects_a_log_that_is_cut_off_at_any_position(tmp_path: Path):
            filename = tmp_path / "fit.yml"
            content = dedent("""\
                time: 2026-12-29 10:11:12.131415
                optimizer: Minuit2
                estimator:
                  type: "ChiSquared"
                  value: 1.0
                function_call: 10
                parameters:
                  a: 1.0
                  b: 1+2j
                """)
            for size in range(len(content) + 1):
                filename.write_text(content[:size])
                with pytest.raises(ValueError, match="finished optimization"):
                    YAMLSummary.load_fit_result(filename)

        def it_never_leaves_a_part_of_the_result(
            tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ):
            class InterruptionError(Exception): ...

            def dump_half(logs: dict, stream: IO, **kwargs: Any) -> None:
                content = dump(logs, **kwargs)
                is_result = "minimum_valid" in logs
                stream.write(content[: len(content) // 2] if is_result else content)
                stream.flush()
                if is_result:
                    raise InterruptionError

            dump = yaml.dump
            monkeypatch.setattr(yaml, "dump", dump_half)
            filename = tmp_path / "fit.yml"
            optimizer = Minuit2(callback=YAMLSummary(filename, step_size=1))
            with pytest.raises(InterruptionError):
                optimizer.optimize(ComplexParabola(), {"z": 0j, "a": 1.0})
            assert set(YAMLSummary.load_latest_parameters(filename)) == {"z", "a"}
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
