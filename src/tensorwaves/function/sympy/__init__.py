"""Lambdify `sympy` expression trees to a `.Function`."""

from __future__ import annotations

import itertools
import logging
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar

from tqdm.auto import tqdm

from tensorwaves.config import _initialize_tensorflow, initialize
from tensorwaves.function import ParametrizedBackendFunction, PositionalArgumentFunction
from tensorwaves.function._backend import (
    get_backend_modules,
    get_jit_compile_decorator,
    raise_missing_module_error,
)

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence

    import sympy as sp
    from sympy.printing.printer import Printer

    from tensorwaves.interface import ParameterValue

    Symbolic = TypeVar("Symbolic", bound=sp.Basic)
    _CSE = bool | Callable[[sp.Expr], tuple[list[tuple[sp.Symbol, sp.Expr]], sp.Expr]]

_LOGGER = logging.getLogger(__name__)


def create_function(
    expression: sp.Expr,
    backend: str,
    *,
    use_cse: bool = True,
    use_jit: bool | None = None,
    max_complexity: int | None = None,
) -> PositionalArgumentFunction:
    """Convert a SymPy expression to a computational function.

    :param expression: The SymPy expression that you want to
        `~sympy.utilities.lambdify.lambdify`. Its `~sympy.core.basic.Basic.free_symbols`
        become arguments to the resulting `.PositionalArgumentFunction`.
    :param backend: The computational backend in which to express the function.
    :param use_cse: Identify common sub-expressions in the function. This usually makes
        the function faster and speeds up lambdification. Complex numbers are also
        written in terms of real numbers. The code is then generated when the function
        is first called, because it depends on which arguments are complex and which are
        scalar.
    :param use_jit: Decorate the numerical function with a Just-in-Time decorator for
        the selected ``backend``. By default (`None`), functions are JIT-compiled if the
        backend supports JIT compilation. TensorFlow functions are compiled with XLA. By
        default, they run as a TensorFlow graph if XLA does not support them, while
        `True` raises an error in that case. Use `False` for eager execution. PyTorch
        functions are only compiled if this argument is `True`, because
        :func:`torch.compile` requires a C++ compiler at runtime and does not generate
        code for complex numbers. Numba functions are compiled for a single event and
        evaluated in a parallel loop over all events. Functions that Numba cannot
        compile this way run with NumPy.
    :param max_complexity: See :ref:`usage/faster-lambdify:Specifying complexity` and
        :doc:`compwa-report:002/index`.

    Example:
        >>> import numpy as np
        >>> import sympy as sp
        >>> from tensorwaves.function.sympy import create_function
        >>> x, y = sp.symbols("x y")
        >>> expression = x**2 + y**2
        >>> function = create_function(expression, backend="jax")
        >>> array = np.linspace(0, 3, num=4)
        >>> data = {"x": array, "y": array}
        >>> function(data).tolist()
        [0.0, 2.0, 8.0, 18.0]
    """
    expression = _substitute_matrix_elements(expression)
    free_symbols = _get_free_symbols(expression)
    sorted_symbols = sorted(free_symbols, key=str)
    lambdified_function = _lambdify_normal_or_fast(
        expression=expression,
        symbols=sorted_symbols,
        backend=backend,
        use_cse=use_cse,
        use_jit=use_jit,
        max_complexity=max_complexity,
    )
    return PositionalArgumentFunction(
        function=lambdified_function,
        argument_order=tuple(map(str, sorted_symbols)),
        backend=backend,
    )


def create_parametrized_function(  # ruff:ignore[too-many-parameters]
    expression: sp.Expr,
    parameters: Mapping[sp.Basic, ParameterValue],
    backend: str,
    *,
    max_complexity: int | None = None,
    use_cse: bool = True,
    use_jit: bool | None = None,
) -> ParametrizedBackendFunction:
    """Convert a SymPy expression to a parametrized function.

    This is an extended version of :func:`create_function`, which allows one to identify
    certain symbols in the expression as parameters.

    :param expression: See :func:`create_function`.
    :param parameters: The symbols in the expression that are be identified as
        `~.ParametrizedFunction.parameters` in the returned
        `.ParametrizedBackendFunction`.
    :param backend: See :func:`create_function`.
    :param use_cse: See :func:`create_function`.
    :param use_jit: See :func:`create_function`.
    :param max_complexity: See :func:`create_function`.

    Example:
        >>> import numpy as np
        >>> import sympy as sp
        >>> from tensorwaves.function.sympy import create_parametrized_function
        >>> a, b, x, y = sp.symbols("a b x y")
        >>> expression = a * x**2 + b * y**2
        >>> function = create_parametrized_function(
        ...     expression,
        ...     parameters={a: -1, b: 2.5},
        ...     backend="jax",
        ... )
        >>> array = np.linspace(0, 1, num=5)
        >>> data = {"x": array, "y": array}
        >>> function(data).tolist()
        [0.0, 0.09375, 0.375, 0.84375, 1.5]
        >>> function(data, {"b": 1}).tolist()
        [0.0, 0.0, 0.0, 0.0, 0.0]
        >>> function_b1 = function.with_parameters({"b": 1})
        >>> function_b1(data).tolist()
        [0.0, 0.0, 0.0, 0.0, 0.0]
    """
    expression = _substitute_matrix_elements(expression)
    free_symbols = _get_free_symbols(expression)
    parameter_set = set(parameters)
    parameter_symbols = sorted(free_symbols & parameter_set, key=str)
    data_symbols = sorted(free_symbols - parameter_set, key=str)
    sorted_symbols = tuple(data_symbols + parameter_symbols)  # for partial+gradient
    lambdified_function = _lambdify_normal_or_fast(
        expression=expression,
        symbols=sorted_symbols,
        backend=backend,
        use_cse=use_cse,
        use_jit=use_jit,
        max_complexity=max_complexity,
    )
    return ParametrizedBackendFunction(
        function=lambdified_function,
        argument_order=tuple(map(str, sorted_symbols)),
        parameters={str(symbol): value for symbol, value in parameters.items()},
        backend=backend,
    )


def _substitute_matrix_elements(expression: Symbolic) -> Symbolic:
    """Substitute elements of matrix symbols with actual symbol objects.

    This is a workaround for the fact that the `~sympy.core.basic.Basic.free_symbols` of
    an expression containing `~sympy.matrices.expressions.MatrixSymbol` objects does not
    contain the individual elements of these matrix symbols, but only the matrix symbols
    themselves.

    >>> import sympy as sp
    >>> M = sp.MatrixSymbol("M", 2, 2)
    >>> expr = M[0, 0] ** 2 + M[1, 1] ** 2
    >>> expr.free_symbols
    {M}
    >>> new_expr = _substitute_matrix_elements(expr)
    >>> sorted(new_expr.free_symbols, key=str)
    [M[0, 0], M[1, 1]]
    """
    import sympy as sp

    from ._tree import find_free_symbols

    replacements = {
        element: sp.Symbol(str(element), **element.assumptions0)
        for matrix in find_free_symbols(expression)
        if isinstance(matrix, sp.MatrixSymbol)
        for row in matrix.as_explicit().tolist()
        for element in row
    }
    return expression.xreplace(replacements) if replacements else expression


def _get_free_symbols(expression: sp.Basic) -> set[sp.Basic]:
    """Get free symbols in an expression, excluding IndexedBase.

    >>> import sympy as sp
    >>> A = sp.IndexedBase("A")
    >>> expr = A[0] ** 2 + A[1] ** 2
    >>> sorted(expr.free_symbols, key=str)
    [A, A[0], A[1]]
    >>> sorted(_get_free_symbols(expr), key=str)
    [A[0], A[1]]
    """
    import sympy as sp

    from ._tree import find_free_symbols

    free_symbols = find_free_symbols(expression)
    index_bases = {
        sp.Symbol(str(s.base), **s.assumptions0)
        for s in free_symbols
        if isinstance(s, sp.Indexed)
    }
    return free_symbols - index_bases


def _lambdify_normal_or_fast(  # ruff:ignore[too-many-parameters, too-many-positional-parameters]
    expression: sp.Expr,
    symbols: Sequence[sp.Basic],
    backend: str,
    use_cse: bool,
    use_jit: bool | None,
    max_complexity: int | None,
) -> Callable:
    """Switch between `.lambdify` and `.fast_lambdify`."""
    if max_complexity is None:
        return lambdify(
            expression=expression,
            symbols=symbols,
            backend=backend,
            use_cse=use_cse,
            use_jit=use_jit,
        )
    return fast_lambdify(
        expression=expression,
        symbols=symbols,
        backend=backend,
        use_cse=use_cse,
        use_jit=use_jit,
        max_complexity=max_complexity,
    )


def lambdify(  # ruff:ignore[complex-structure, too-many-return-statements]
    expression: sp.Expr,
    symbols: Sequence[sp.Basic],
    backend: str,
    *,
    use_cse: bool = True,
    use_jit: bool | None = None,
) -> Callable:
    """A wrapper around :func:`~sympy.utilities.lambdify.lambdify`.

    :param expression: the `sympy.Expr <sympy.core.expr.Expr>` that you want to express
        as a function in a certain computation back-end.
    :param symbols: The `~sympy.core.symbol.Symbol` instances in the expression that you
        want to serve as **positional arguments** in the lambdified function. Note that
        positional arguments are **ordered**.
    :param backend: Computational back-end in which to express the lambdified function.
    :param use_cse: Lambdify with common sub-expressions (see ``cse`` argument in
        :func:`~sympy.utilities.lambdify.lambdify`).
    :param use_jit: See :func:`create_function`.
    """
    import sympy as sp

    from ._specialize import SpecializedFunction
    from ._tree import find_common_sub_expressions

    if use_cse:
        expression, symbols = _rename_symbols(expression, symbols)

    def create(lambdify_with: Callable[[_CSE], Callable]) -> Callable:
        if not use_cse:
            return lambdify_with(False)
        if not isinstance(expression, sp.Expr):
            return lambdify_with(find_common_sub_expressions)
        return SpecializedFunction(lambdify_with, symbols)

    def jax_lambdify(cse: _CSE) -> Callable:
        from ._printer import JaxPrinter

        return _sympy_lambdify(expression, symbols, modules, cse, JaxPrinter())

    def numba_lambdify(cse: _CSE) -> Callable:
        def numpy_lambdify() -> Callable:
            return _sympy_lambdify(expression, symbols, "numpy", cse)

        if use_jit is False:
            return numpy_lambdify()
        from tensorwaves.function._numba import (
            compile_element_wise,
            get_kernel_functions,
            is_element_wise,
        )

        from ._printer import NumbaPrinter

        kernel = _sympy_lambdify(
            expression,
            symbols,
            modules=[get_kernel_functions(), "numpy"],
            printer=NumbaPrinter(),
            cse=cse,
        )
        if not is_element_wise(kernel):
            return numpy_lambdify()
        free_symbols = _get_free_symbols(expression)
        return compile_element_wise(
            kernel,
            used_arguments=[symbol in free_symbols for symbol in symbols],
            create_fallback=numpy_lambdify,
        )

    def tensorflow_lambdify(cse: _CSE) -> Callable:
        try:
            tnp = _initialize_tensorflow().experimental.numpy
        except ImportError:  # pragma: no cover
            raise_missing_module_error("tensorflow", extras_require="tf")
        from ._printer import TensorflowPrinter, integer_power

        functions = {
            "imag": partial(_get_part, "imag", tnp.imag),
            "integer_power": integer_power,
            "len": _get_static_length,
            "real": partial(_get_part, "real", tnp.real),
        }
        return _sympy_lambdify(
            expression,
            symbols,
            modules=[functions, tnp],
            printer=TensorflowPrinter(),
            cse=cse,
        )

    def torch_lambdify(cse: _CSE) -> Callable:
        from tensorwaves.function._torch import get_numpy_namespace

        from ._printer import TorchPrinter, integer_power

        function = _sympy_lambdify(
            expression,
            symbols,
            modules=[{**get_numpy_namespace(), "integer_power": integer_power}],
            printer=TorchPrinter(),
            cse=cse,
        )
        return get_jit_compile_decorator("torch", use_jit)(function)

    def default_lambdify(cse: _CSE) -> Callable:
        return _sympy_lambdify(expression, symbols, get_backend_modules(backend), cse)

    jit_compile = get_jit_compile_decorator(backend, use_jit)
    modules = get_backend_modules(backend)
    if isinstance(backend, str):
        if backend == "jax":
            return jit_compile(create(jax_lambdify))
        if backend == "numba":
            return create(numba_lambdify)
        if backend == "tensorflow":
            return jit_compile(create(tensorflow_lambdify))
        if backend == "torch":
            return create(torch_lambdify)

    if isinstance(backend, tuple):
        if any("jax" in x.__name__ for x in backend):
            initialize("jax")
            return jit_compile(create(jax_lambdify))
        if any("numba" in x.__name__ for x in backend):
            return create(numba_lambdify)
        if any("tensorflow" in x.__name__ or "tf" in x.__name__ for x in backend):
            return jit_compile(create(tensorflow_lambdify))

    return jit_compile(create(default_lambdify))


def _get_static_length(array: Any) -> int:
    """Get the number of events, also from a symbolic tensor in a TensorFlow graph."""
    return array.shape[0]


def _get_part(name: str, function: Callable, value: Any) -> Any:
    """Keep the parts of Python numbers weakly typed, so that they can be single precision."""
    return getattr(value, name) if isinstance(value, complex) else function(value)


def _rename_symbols(
    expression: sp.Expr, symbols: Sequence[sp.Basic]
) -> tuple[sp.Expr, list[sp.Basic]]:
    """Give the arguments names that are valid in Python and not used by bound symbols."""
    import sympy as sp

    from ._tree import find_bound_symbols, replace_symbols

    bound_names = {str(symbol) for symbol in find_bound_symbols(expression)}
    names = (f"z{i}" for i in itertools.count())
    free_names = (name for name in names if name not in bound_names)
    replacements = {
        symbol: sp.Symbol(name, **symbol.assumptions0)
        for symbol, name in zip(symbols, free_names, strict=False)
    }
    expression = replace_symbols(expression, replacements)  # ty:ignore[invalid-assignment]
    return expression, [replacements[s] for s in symbols]


def _sympy_lambdify(
    expression: sp.Expr,
    symbols: Sequence[sp.Basic],
    modules: str | tuple | dict | list,
    cse: _CSE,
    printer: Printer | None = None,
) -> Callable:
    """Lambdify an expression, but let SymPy only see the result of ``cse``.

    `~sympy.utilities.lambdify.lambdify` otherwise visits the original expression
    several times, including all repetitions of its sub-expressions.
    """
    import sympy as sp

    if callable(cse) and isinstance(expression, sp.Expr):
        replacements, reduced = cse(expression)
        expression = sp.Tuple(reduced, *(value for _, value in replacements))  # ty:ignore[invalid-assignment]
        cse = lambda _: (replacements, reduced)  # ruff:ignore[lambda-assignment]
    return sp.lambdify(symbols, expression, modules=modules, printer=printer, cse=cse)


def fast_lambdify(  # ruff:ignore[too-many-parameters]
    expression: sp.Expr,
    symbols: Sequence[sp.Basic],
    backend: str,
    *,
    use_cse: bool = True,
    use_jit: bool | None = None,
    max_complexity: int,
    min_complexity: int = 0,
) -> Callable:
    """Speed up :func:`.lambdify` with :func:`.split_expression`.

    For a simple example of the reasoning behind this, see
    :doc:`/usage/faster-lambdify`.
    """
    top_expression, sub_expressions = split_expression(
        expression,
        min_complexity=min_complexity,
        max_complexity=max_complexity,
    )
    if not sub_expressions:
        return lambdify(
            top_expression, symbols, backend, use_cse=use_cse, use_jit=use_jit
        )

    sorted_top_symbols = sorted(sub_expressions, key=str)
    top_function = lambdify(
        top_expression,
        sorted_top_symbols,
        backend,
        use_cse=use_cse,
        use_jit=use_jit,
    )
    sub_functions: list[Callable] = []
    for symbol in tqdm(
        iterable=sorted_top_symbols,
        desc="Lambdifying sub-expressions",
        unit="expr",
        disable=not _use_progress_bar(),
    ):
        sub_expression = sub_expressions[symbol]
        sub_function = lambdify(
            sub_expression, symbols, backend, use_cse=use_cse, use_jit=use_jit
        )
        sub_functions.append(sub_function)
    if backend in {"numba", "torch"}:
        use_jit = False  # the sub-functions are compiled already
    jit_compile = get_jit_compile_decorator(backend, use_jit=use_jit)

    @jit_compile
    def recombined_function(*args: Any) -> Any:
        new_args = [sub_function(*args) for sub_function in sub_functions]
        return top_function(*new_args)

    return recombined_function


def _collect_constant_sub_expressions(
    expression: sp.Basic, free_symbols: Iterable[sp.Basic]
) -> set[sp.Basic]:
    import sympy as sp

    free_symbol_set = set(free_symbols)
    if not free_symbol_set:
        return set()

    def iterate_constant_sub_expressions(
        expression: sp.Basic,
    ) -> Generator[sp.Basic, None, None]:
        if isinstance(expression, sp.Atom):
            return
        if _get_free_symbols(expression) & free_symbol_set:
            if isinstance(expression, sp.Indexed):
                return  # its IndexedBase is not a sub-expression
            for expr in expression.args:
                yield from iterate_constant_sub_expressions(expr)
            return
        yield expression

    return set(iterate_constant_sub_expressions(expression))


def extract_constant_sub_expressions(
    expression: sp.Expr,
    free_symbols: Iterable[sp.Basic],
    fix_order: bool = False,
) -> tuple[sp.Expr, dict[sp.Symbol, sp.Expr]]:
    """Collapse and extract constant sub-expressions.

    Along with :func:`prepare_caching`, this function prepares a `sympy.Expr
    <sympy.core.expr.Expr>` for caching during a fit procedure. The function returns a
    top expression where the constant sub-expressions have been substituted by new
    symbols :math:`f_i` for each substituted sub-expression, and a `dict` that gives the
    sub-expressions that those symbols represent. The top expression can be given to
    :func:`create_parametrized_function`, while the `dict` of sub-expressions can be
    given to a `.SympyDataTransformer.from_sympy`.

    :param expression: The `~sympy.core.expr.Expr` from which to extract constant
        sub-expressions.
    :param free_symbols: `~sympy.core.symbol.Symbol` instance in the main ``expression``
        that are not constant.
    :param fix_order: If `False`, the generated symbols for the sub-expressions are not
        deterministic, because they depend on the hashes of those sub-expressions.
        Setting this to `True` makes the order deterministic, but this is slower,
        because requires lambdifying each sub-expression to `str` first.

    .. seealso::

        :ref:`usage/caching:Extract constant sub-expressions`
    """
    import sympy as sp

    free_symbols = set(free_symbols)
    over_defined = free_symbols - _get_free_symbols(expression)
    if over_defined:
        over_defined_symbols = sorted(over_defined, key=str)
        symbol_names = ", ".join(map(str, over_defined_symbols))
        if len(over_defined) == 1:
            text = f"Symbol {symbol_names} does"
        else:
            text = f"Symbols {symbol_names} do"
        _LOGGER.warning(f"{text} not appear in the expression")

    constant_sub_expressions = list(
        _collect_constant_sub_expressions(expression, free_symbols)
    )
    if fix_order:
        constant_sub_expressions = sorted(constant_sub_expressions, key=str)
    substitutions = {
        expr: sp.Symbol(f"f{i}") for i, expr in enumerate(constant_sub_expressions)
    }
    top_expression = expression.xreplace(substitutions)
    sub_expressions = {
        symbol: expr
        for expr, symbol in substitutions.items()
        if symbol in _get_free_symbols(top_expression)
    }
    return top_expression, sub_expressions  # ty:ignore[invalid-explicit-return]


def prepare_caching(
    expression: sp.Expr,
    parameters: Mapping[sp.Basic, ParameterValue],
    free_parameters: Iterable[sp.Basic],
) -> tuple[sp.Expr, dict[sp.Basic, sp.Expr]]:
    R"""Prepare an expression for optimizing with caching.

    When fitting a `.ParametrizedFunction`, only the values of its free
    `.ParametrizedFunction.parameters` change between iterations. Everything that does
    not depend on these free parameters can be cached as a constant `.DataSample`.

    Sums are written as :math:`\sum_j P_j K_j`, where the :math:`K_j` do not depend on
    the free parameters, so that each :math:`K_j` can be cached as a whole. Products of
    several sums are not expanded. The function returns a top expression in which the
    :math:`K_j` are substituted by new symbols, and a `dict` with the sub-expressions
    that those symbols represent. The symbols are named ``f0``, ``f1``, …, or ``f0_re``
    and ``f0_im`` for the real and imaginary part of a :math:`K_j` that contains the
    imaginary unit. A :math:`K_j` that is a number or a single variable is not
    substituted. The `dict` maps each variable that remains in the top expression to
    itself.

    The top expression can be given to :func:`create_parametrized_function`, while the
    `dict` of sub-expressions can be given to a `.SympyDataTransformer.from_sympy`.

    :param expression: The `~sympy.core.expr.Expr` from which to extract constant
        sub-expressions.
    :param parameters: A mapping of values for each of the parameter symbols in the
        ``expression``. Parameters that are not ``free_parameters`` are substituted in
        the returned expressions with :meth:`~sympy.core.basic.Basic.xreplace`.
    :param free_parameters: `~sympy.core.symbol.Symbol` instances in the main
        ``expression`` that are to be considered parameters and that will be optimized
        by an `.Optimizer` later on.

    .. seealso::

        :ref:`usage/caching:Extract constant sub-expressions`
    """
    from ._caching import separate_constants

    expression = _substitute_matrix_elements(expression)
    parameters = {
        _substitute_matrix_elements(par): value for par, value in parameters.items()
    }
    free_parameters = {_substitute_matrix_elements(par) for par in free_parameters}
    free_parameter_values = {}
    fixed_parameter_values = {}
    for par, value in parameters.items():
        if par in free_parameters:
            free_parameter_values[par] = value
        else:
            fixed_parameter_values[par] = value
    expression = expression.xreplace(fixed_parameter_values)

    cache_expression, sub_expressions = separate_constants(
        expression,
        free_symbols=free_parameters,
        complex_symbols=[
            par
            for par, value in free_parameter_values.items()
            if isinstance(value, complex)
        ],
    )
    remaining_variables = (
        _get_free_symbols(cache_expression) - set(sub_expressions) - set(parameters)
    )
    transformer_expressions = {
        **sub_expressions,
        **{symbol: symbol for symbol in sorted(remaining_variables, key=str)},
    }
    return cache_expression, transformer_expressions  # ty:ignore[invalid-explicit-return]


def split_expression(
    expression: sp.Expr,
    max_complexity: int,
    min_complexity: int = 1,
) -> tuple[sp.Expr, dict[sp.Basic, sp.Expr]]:
    """Split an expression into a 'top expression' and several sub-expressions.

    Replace nodes in the expression tree of a `sympy.Expr <sympy.core.expr.Expr>` that
    lie within a certain complexity range (see
    :meth:`~sympy.core.basic.Basic.count_ops`) with symbols and keep a mapping of each
    to these symbols to the sub-expressions that they replaced.

    .. seealso::

        :doc:`/usage/faster-lambdify`
    """
    import sympy as sp

    i = 0
    symbol_mapping: dict[sp.Basic, sp.Expr] = {}
    n_operations = sp.count_ops(expression)
    if max_complexity <= 0 or n_operations < max_complexity:
        return expression, symbol_mapping
    progress_bar = tqdm(
        total=n_operations,
        desc="Splitting expression",
        unit="node",
        disable=not _use_progress_bar(),
    )

    def recursive_split(sub_expression: sp.Basic) -> sp.Expr:
        nonlocal i
        for arg in sub_expression.args:
            complexity = sp.count_ops(arg)
            if min_complexity <= complexity <= max_complexity:
                progress_bar.update(n=complexity)
                symbol = sp.Symbol(f"f{i}")
                i += 1
                symbol_mapping[symbol] = arg  # ty:ignore[invalid-assignment]
                sub_expression = sub_expression.xreplace({arg: symbol})
            else:
                new_arg = recursive_split(arg)
                sub_expression = sub_expression.xreplace({arg: new_arg})
        return sub_expression  # ty:ignore[invalid-explicit-return]

    top_expression = recursive_split(expression)
    free_symbols = _get_free_symbols(top_expression)
    remaining_symbols = free_symbols - set(symbol_mapping)
    symbol_mapping.update({s: s for s in remaining_symbols})  # ty:ignore[no-matching-overload]
    remainder = n_operations - progress_bar.n
    progress_bar.update(n=remainder)
    progress_bar.close()
    return top_expression, symbol_mapping


def _use_progress_bar() -> bool:
    return _LOGGER.level <= logging.WARNING
