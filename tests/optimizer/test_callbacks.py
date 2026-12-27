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
