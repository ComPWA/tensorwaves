"""Collection of loggers that can be inserted into an optimizer as callback."""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from collections import UserList
from datetime import datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np
import yaml
from yaml.parser import ParserError
from yaml.scanner import ScannerError

from tensorwaves.function._backend import raise_missing_module_error
from tensorwaves.interface import FitResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from rich.progress import Progress as RichProgress
    from rich.progress import ProgressColumn
    from tqdm import tqdm as TqdmType  # ruff:ignore[lowercase-imported-as-non-lowercase]

    from tensorwaves.interface import Estimator, Optimizer, ParameterValue


class Loadable(ABC):
    @staticmethod
    @abstractmethod
    def load_latest_parameters(filename: Path | str) -> dict: ...


class Callback(ABC):
    """Interface for callbacks such as `.CSVSummary`.

    .. seealso::

        :ref:`usage/basics:Callbacks`
    """

    @abstractmethod
    def on_optimize_start(self, logs: dict[str, Any] | None = None) -> None: ...

    @abstractmethod
    def on_optimize_end(self, logs: dict[str, Any] | None = None) -> None:
        """Called after the optimization has finished.

        The optimizers in :mod:`.optimizer` provide the complete `.FitResult` under the
        key ``"fit_result"``.
        """

    @abstractmethod
    def on_iteration_end(
        self, iteration: int, logs: dict[str, Any] | None = None
    ) -> None: ...

    @abstractmethod
    def on_function_call_end(
        self, function_call: int, logs: dict[str, Any] | None = None
    ) -> None: ...


class CallbackList(Callback):  # ruff:ignore[eq-without-hash]
    """Class for combining `Callback` s.

    Combine different `Callback` classes in to a chain as follows:

    >>> from tensorwaves.optimizer import Minuit2
    >>> optimizer = Minuit2(
    ...     callback=CallbackList([TFSummary(), YAMLSummary("fit_result.yml")])
    ... )
    """

    def __init__(self, callbacks: Iterable[Callback]) -> None:
        self.__callbacks: list[Callback] = []
        for callback in callbacks:
            self.__callbacks.append(callback)

    @property
    def callbacks(self) -> list[Callback]:
        return list(self.__callbacks)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CallbackList):
            return self.callbacks == other.callbacks
        return False

    def on_optimize_start(self, logs: dict[str, Any] | None = None) -> None:
        for callback in self.__callbacks:
            callback.on_optimize_start(logs)

    def on_optimize_end(self, logs: dict[str, Any] | None = None) -> None:
        for callback in self.__callbacks:
            callback.on_optimize_end(logs)

    def on_iteration_end(
        self, iteration: int, logs: dict[str, Any] | None = None
    ) -> None:
        for callback in self.__callbacks:
            callback.on_iteration_end(iteration, logs)

    def on_function_call_end(
        self, function_call: int, logs: dict[str, Any] | None = None
    ) -> None:
        for callback in self.__callbacks:
            callback.on_function_call_end(function_call, logs)


class RichProgressBar(Callback):
    """Display a `rich` progress bar during optimization.

    :param columns: The :ref:`columns <rich:columns>` to display in the progress bar. If
        not provided, a default set of columns will be used.
    :param progress_kwargs: Keyword arguments forwarded to `rich.progress.Progress`.
    :param total: The expected total number of function calls to be made during
        optimization in order to get a time estimate.
    """

    def __init__(
        self,
        *columns: str | ProgressColumn,
        total: int | None = None,
        **progress_kwargs: Any,
    ) -> None:
        if columns:
            self.__progress_columns = columns
        else:
            from rich.progress import (  # ruff:ignore[import-outside-top-level]
                MofNCompleteColumn,
                SpinnerColumn,
                TextColumn,
                TimeElapsedColumn,
            )

            self.__progress_columns = (
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
            )
        self.__progress_kwargs = progress_kwargs
        self.__progress: RichProgress | None = None
        self.__task_id: Any = None
        self.__total = total

    def on_optimize_start(self, logs: dict[str, Any] | None = None) -> None:
        from rich.progress import Progress  # ruff:ignore[import-outside-top-level]

        self.__progress = Progress(
            *self.__progress_columns,
            **self.__progress_kwargs,
        )
        self.__progress.start()
        self.__task_id = self.__progress.add_task("Optimizing", total=self.__total)

    def on_optimize_end(self, logs: dict[str, Any] | None = None) -> None:
        if self.__progress is not None:
            self.__progress.stop()
            self.__progress = None
            self.__task_id = None

    def on_iteration_end(
        self, iteration: int, logs: dict[str, Any] | None = None
    ) -> None:
        pass

    def on_function_call_end(
        self, function_call: int, logs: dict[str, Any] | None = None
    ) -> None:
        if self.__progress is None or self.__task_id is None:
            return
        description = "Optimizing"
        if logs is not None:
            estimator_value = logs.get("estimator", {}).get("value")
            if estimator_value is not None:
                description = f"estimator={estimator_value:.6g}"
        self.__progress.update(self.__task_id, description=description, advance=1)


class TqdmProgressBar(Callback):
    """Display a ``tqdm`` progress bar during optimization.

    :param tqdm_kwargs: Keyword arguments forwarded to `tqdm
        <https://tqdm.github.io/docs/tqdm/>`_.
    """

    def __init__(self, **tqdm_kwargs: Any) -> None:
        self.__tqdm_kwargs = tqdm_kwargs
        self.__progress_bar: TqdmType | None = None

    def on_optimize_start(self, logs: dict[str, Any] | None = None) -> None:
        from tqdm.auto import tqdm  # ruff:ignore[import-outside-top-level]

        self.__progress_bar = tqdm(**self.__tqdm_kwargs)

    def on_optimize_end(self, logs: dict[str, Any] | None = None) -> None:
        if self.__progress_bar is not None:
            self.__progress_bar.close()
            self.__progress_bar = None

    def on_iteration_end(
        self, iteration: int, logs: dict[str, Any] | None = None
    ) -> None:
        pass

    def on_function_call_end(
        self, function_call: int, logs: dict[str, Any] | None = None
    ) -> None:
        if self.__progress_bar is None:
            return
        if logs is not None:
            estimator_value = logs.get("estimator", {}).get("value")
            if estimator_value is not None:
                self.__progress_bar.set_postfix({"estimator": estimator_value})
        self.__progress_bar.update()


class CSVSummary(Callback, Loadable):
    """Log fit parameters and the estimator value to a CSV file.

    The last row is written once the optimization has finished. Only this row has values
    in the columns ``minimum_valid``, ``execution_time``, and ``<parameter>_error``. Use
    `YAMLSummary` to store a complete `.FitResult`.
    """

    def __init__(
        self,
        filename: Path | str,
        function_call_step_size: int = 1,
        iteration_step_size: int = 1,
    ) -> None:
        if function_call_step_size <= 0 and iteration_step_size <= 0:
            msg = "either function call or interaction step size should > 0."
            raise ValueError(msg)
        self.__function_call_step_size = function_call_step_size
        self.__iteration_step_size = iteration_step_size
        self.__latest_function_call: int | None = None
        self.__latest_iteration: int | None = None
        self.__writer: csv.DictWriter | None = None
        self.__filename = filename
        self.__stream: IO | None = None

    def __del__(self) -> None:
        _close_stream(self.__stream)

    def on_optimize_start(self, logs: dict[str, Any] | None = None) -> None:
        if logs is None:
            msg = (
                f"{type(self).__name__} requires logs on optimize start to determine"
                " header names"
            )
            raise ValueError(msg)
        if self.__function_call_step_size > 0:
            self.__latest_function_call = 0
        if self.__iteration_step_size > 0:
            self.__latest_iteration = 0
        _close_stream(self.__stream)
        self.__stream = open(self.__filename, "w", newline="")  # ruff:ignore[open-file-without-context-manager]
        self.__writer = csv.DictWriter(
            self.__stream,
            fieldnames=[
                *self.__log_to_rowdict(logs),
                "minimum_valid",
                "execution_time",
                *map(_to_error_name, logs["parameters"]),
            ],
            quoting=csv.QUOTE_NONNUMERIC,
        )
        self.__writer.writeheader()

    def on_optimize_end(self, logs: dict[str, Any] | None = None) -> None:
        if logs is not None:
            self.__latest_function_call = None
            self.__latest_iteration = None
            self.__write(logs)
        _close_stream(self.__stream)
        self.__stream = None
        self.__writer = None

    def on_iteration_end(
        self, iteration: int, logs: dict[str, Any] | None = None
    ) -> None:
        self.__latest_iteration = iteration
        if logs is None:
            return
        if self.__latest_iteration % self.__iteration_step_size != 0:
            return
        self.__write(logs)

    def on_function_call_end(
        self, function_call: int, logs: dict[str, Any] | None = None
    ) -> None:
        self.__latest_function_call = function_call
        if logs is None:
            return
        if self.__latest_function_call % self.__function_call_step_size != 0:
            return
        self.__write(logs)

    def __write(self, logs: dict[str, Any]) -> None:
        if self.__writer is None:
            return
        row_dict = self.__log_to_rowdict(logs)
        self.__writer.writerow(row_dict)

    def __log_to_rowdict(self, logs: dict[str, Any]) -> dict[str, Any]:
        output = {
            "time": logs["time"],
            "optimizer": logs["optimizer"],
            "estimator_type": logs["estimator"]["type"],
            "estimator_value": logs["estimator"]["value"],
            **logs["parameters"],
        }
        function_call = logs.get("function_call", self.__latest_function_call)
        if function_call is not None:
            output = {
                "function_call": function_call,
                **output,
            }
        if self.__latest_iteration is not None:
            output = {
                "iteration": self.__latest_iteration,
                **output,
            }
        fit_result: FitResult | None = logs.get("fit_result")
        if fit_result is not None:
            output["minimum_valid"] = fit_result.minimum_valid
            output["execution_time"] = fit_result.execution_time
            for name, error in (fit_result.parameter_errors or {}).items():
                output[_to_error_name(name)] = error
        return output

    @staticmethod
    def load_latest_parameters(filename: Path | str) -> dict:
        def cast_non_numeric(value: str) -> complex | float | int | str:
            if value in {"False", "True"}:
                return value == "True"
            # https://docs.python.org/3/library/csv.html#csv.QUOTE_NONNUMERIC
            # does not work well for complex numbers
            try:
                complex_value = complex(value)
                if not complex_value.imag:
                    float_value = float(complex_value.real)
                    if float_value.is_integer():
                        return int(float_value)
                    return float_value
                return complex_value  # ruff:ignore[try-consider-else]
            except ValueError:
                return value

        with open(filename) as stream:
            reader = csv.DictReader(stream)
            last_line = list(reader)[-1]
        return {
            name: cast_non_numeric(value) for name, value in last_line.items() if value
        }


def _to_error_name(parameter_name: str) -> str:
    return f"{parameter_name}_error"


class TFSummary(Callback):
    """Log fit parameters and the estimator value to a `tf.summary`.

    The logs can be viewed with `TensorBoard <https://www.tensorflow.org/tensorboard>`_
    via:

    .. code-block:: shell

        tensorboard --logdir logs
    """

    def __init__(
        self,
        logdir: str = "logs",
        step_size: int = 10,
        subdir: str | None = None,
    ) -> None:
        self.__logdir = logdir
        self.__subdir = subdir
        self.__step_size = step_size
        self.__stream: Any | None = None

    def on_optimize_start(self, logs: dict[str, Any] | None = None) -> None:
        try:
            import tensorflow as tf  # ruff:ignore[import-outside-top-level]
        except ImportError:  # pragma: no cover
            raise_missing_module_error("tensorflow", extras_require="tf")
        output_dir = self.__logdir + "/" + datetime.now().strftime("%Y%m%d-%H%M%S")
        if self.__subdir is not None:
            output_dir += "/" + self.__subdir
        self.__stream = tf.summary.create_file_writer(output_dir)
        self.__stream.set_as_default()

    def on_optimize_end(self, logs: dict[str, Any] | None = None) -> None:
        if self.__stream:
            self.__stream.close()

    def on_iteration_end(
        self, iteration: int, logs: dict[str, Any] | None = None
    ) -> None:
        pass

    def on_function_call_end(
        self, function_call: int, logs: dict[str, Any] | None = None
    ) -> None:
        try:
            import tensorflow as tf  # ruff:ignore[import-outside-top-level]
        except ImportError:  # pragma: no cover
            raise_missing_module_error("tensorflow", extras_require="tf")

        if logs is None:
            return
        if function_call % self.__step_size != 0:
            return
        parameters = logs["parameters"]
        for par_name, value in parameters.items():
            tf.summary.scalar(par_name, value, step=function_call)
        estimator_value = logs.get("estimator", {}).get("value", None)
        if estimator_value is not None:
            tf.summary.scalar("estimator", estimator_value, step=function_call)
        if self.__stream is not None:
            self.__stream.flush()


_SPECIFICS_SERIALIZERS: dict[
    str,
    tuple[type, Callable[[Any], dict[str, Any]], Callable[[dict[str, Any]], Any]],
] = {}


def register_specifics_serializer(
    name: str,
    specifics_type: type,
    dump: Callable[[Any], dict[str, Any]],
    load: Callable[[dict[str, Any]], Any],
) -> None:
    """Let `.YAMLSummary` write and load a type of `.FitResult.specifics`.

    :param name: Identifier of the type in the YAML file.
    :param specifics_type: Type of the `.FitResult.specifics` to serialize.
    :param dump: Convert the specifics to a mapping of plain Python objects. The key
        ``"type"`` is reserved.
    :param load: Create an object from the mapping that was returned by ``dump``. This
        does not have to be an instance of ``specifics_type``.
    """
    _SPECIFICS_SERIALIZERS[name] = (specifics_type, dump, load)


class YAMLSummary(Callback, Loadable):
    """Write current fit parameters and the estimator value to a YAML file.

    Once the optimization has finished, the file contains the complete `.FitResult`. Its
    `~.FitResult.specifics` are only written if a serializer is registered for them with
    `.register_specifics_serializer`. Use :meth:`load_fit_result` to load the result
    again. Complex-valued parameters are written as Python-like strings, such as
    ``1+2j``.

    :param filename: The name of output YAML file to write the logs to.
    :param step_size: The number of function calls between each log entry.
    :param git_friendly: If `True`, entries that are differ per run in reproducible
        fits, such as ``time`` and ``execution_time``, are omitted from the log.
    """

    def __init__(
        self,
        filename: Path | str,
        step_size: int = 10,
        git_friendly: bool = False,
    ) -> None:
        self.__step_size = step_size
        self.__filename = filename
        self.__stream: IO | None = None
        self.__git_friendly = git_friendly

    def __del__(self) -> None:
        _close_stream(self.__stream)

    def on_optimize_start(self, logs: dict[str, Any] | None = None) -> None:
        _close_stream(self.__stream)
        self.__stream = open(self.__filename, "w")  # ruff:ignore[open-file-without-context-manager]

    def on_optimize_end(self, logs: dict[str, Any] | None = None) -> None:
        if logs is None or self.__stream is None:
            return
        _close_stream(self.__stream)
        # Replace the file at once, so that it never contains a part of the fit result
        output_path = Path(self.__filename).resolve()
        temporary_path = output_path.with_name(f"{output_path.name}.tmp")
        with open(temporary_path, "w") as self.__stream:
            self.__dump_to_yaml(logs)
        temporary_path.replace(output_path)
        self.__stream = None

    def on_iteration_end(
        self, iteration: int, logs: dict[str, Any] | None = None
    ) -> None:
        pass

    def on_function_call_end(
        self, function_call: int, logs: dict[str, Any] | None = None
    ) -> None:
        if logs is None:
            return
        if function_call % self.__step_size != 0:
            return
        self.__dump_to_yaml(logs)

    def __dump_to_yaml(self, logs: dict[str, Any]) -> None:
        _empty_file(self.__stream)
        cast_logs = dict(logs)
        cast_logs["parameters"] = _cast_parameters(logs["parameters"])
        fit_result = cast_logs.pop("fit_result", None)
        if fit_result is not None:
            cast_logs.update(_create_fit_result_entries(fit_result))
        if self.__git_friendly:
            cast_logs.pop("time", None)
            cast_logs.pop("execution_time", None)
        yaml.dump(
            cast_logs,
            self.__stream,
            sort_keys=False,
            Dumper=_IncreasedIndent,
            default_flow_style=False,
            width=float("inf"),
        )

    @staticmethod
    def load_latest_parameters(filename: Path | str) -> dict:
        return _parse_parameters(_load_summary(filename)["parameters"])

    @staticmethod
    def load_fit_result(filename: Path | str) -> FitResult:
        """Load the `.FitResult` of a finished optimization.

        The `~.FitResult.specifics` are what the registered serializer makes of them, or
        `None` if there is no serializer for them.

        The `~.FitResult.execution_time` is NaN if the file was written with
        ``git_friendly=True``.

        Raises:
            ValueError: If the file does not contain a complete fit result, for instance
                because the optimization was aborted. Use :meth:`load_latest_parameters`
                in that case.
        """
        try:
            summary = _load_summary(filename)
        except (ParserError, ScannerError):  # aborted while writing an iteration
            summary = None
        if summary is None or "minimum_valid" not in summary:
            msg = (
                f"{filename} does not contain the result of a finished optimization. Use"
                " load_latest_parameters() to get the latest parameter values."
            )
            raise ValueError(msg)
        optional_parameters = {
            key: _parse_parameters(summary[key])
            for key in ("parameter_errors", "initial_parameters")
            if key in summary
        }
        return FitResult(
            minimum_valid=summary["minimum_valid"],
            execution_time=summary.get("execution_time", float("nan")),
            function_calls=summary["function_call"],
            estimator_value=summary["estimator"]["value"],
            parameter_values=_parse_parameters(summary["parameters"]),
            iterations=summary.get("iterations"),
            specifics=_load_specifics(summary.get("specifics")),
            **optional_parameters,
        )


def _create_fit_result_entries(fit_result: FitResult) -> dict[str, Any]:
    """Create the log entries that are only known once the optimization has finished."""
    entries: dict[str, Any] = {
        "minimum_valid": fit_result.minimum_valid,
        "execution_time": fit_result.execution_time,
    }
    if fit_result.iterations is not None:
        entries["iterations"] = fit_result.iterations
    if fit_result.parameter_errors is not None:
        entries["parameter_errors"] = _cast_parameters(fit_result.parameter_errors)
    if fit_result.initial_parameters is not None:
        entries["initial_parameters"] = _cast_parameters(fit_result.initial_parameters)
    specifics = _dump_specifics(fit_result.specifics)
    if specifics is not None:
        entries["specifics"] = specifics
    return entries


def _dump_specifics(specifics: Any) -> dict[str, Any] | None:
    for name, (specifics_type, dump, _) in _SPECIFICS_SERIALIZERS.items():
        if isinstance(specifics, specifics_type):
            return {"type": name, **dump(specifics)}
    return None


def _load_specifics(entries: Mapping[str, Any] | None) -> Any | None:
    if entries is None or entries["type"] not in _SPECIFICS_SERIALIZERS:
        return None
    _, _, load = _SPECIFICS_SERIALIZERS[entries["type"]]
    return load({key: value for key, value in entries.items() if key != "type"})


def _load_summary(filename: Path | str) -> dict[str, Any]:
    with open(filename) as stream:
        return yaml.load(stream, Loader=_SummaryLoader)  # ruff:ignore[unsafe-yaml-load]


def _parse_parameters(parameters: Mapping[str, Any], /) -> dict[str, ParameterValue]:
    return {
        name: _parse_number(value) if isinstance(value, str) else value
        for name, value in parameters.items()
    }


def _cast_parameters(parameters: Mapping[str, Any], /) -> dict[str, ParameterValue]:
    return {name: _cast_value(value) for name, value in parameters.items()}


def _cast_value(value: Any, /) -> ParameterValue:
    # cspell:ignore iscomplex
    if np.iscomplex(value) or isinstance(value, complex):
        return complex(value)
    return float(value)


def _parse_number(value: str, /) -> ParameterValue:
    """Convert a string to a real number if possible and to a complex one otherwise.

    >>> _parse_number("1e-7")
    1e-07
    >>> _parse_number("1.5-2j")
    (1.5-2j)
    """
    try:
        return float(value)
    except ValueError:
        return complex(value)


class _SummaryLoader(yaml.SafeLoader):
    """Safe loader that also reads the complex tag from TensorWaves v0.5 and older."""


_SummaryLoader.add_constructor(
    tag="tag:yaml.org,2002:python/complex",
    constructor=lambda loader, node: complex(loader.construct_scalar(node)),
)


class _IncreasedIndent(yaml.Dumper):
    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        return super().increase_indent(flow, False)


class _MatrixRow(UserList):
    """Row of a matrix that is written on a single line."""


def _represent_matrix_row(dumper: yaml.Dumper, row: _MatrixRow) -> yaml.SequenceNode:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", row, flow_style=True)


_IncreasedIndent.add_representer(_MatrixRow, _represent_matrix_row)


def _represent_complex(dumper: yaml.Dumper, value: complex) -> yaml.ScalarNode:
    return dumper.represent_str(str(value).strip("()"))


_IncreasedIndent.add_representer(complex, _represent_complex)


def _close_stream(stream: IO | None) -> None:
    if stream is not None:
        stream.close()


def _empty_file(stream: IO | None) -> None:
    if stream is None:
        return
    stream.seek(0)
    stream.truncate()


def _create_log(
    optimizer: type[Optimizer],
    estimator_value: float,
    estimator_type: type[Estimator],
    parameters: dict[str, Any],
    function_call: int,
) -> dict[str, Any]:
    return {
        "time": datetime.now(),
        "optimizer": optimizer.__name__,
        "estimator": {
            "type": estimator_type.__name__,
            "value": float(estimator_value),
        },
        "function_call": function_call,
        "parameters": parameters,
    }
