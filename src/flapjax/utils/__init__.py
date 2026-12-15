"""
Shared utilities: convergence control, verbosity, and pytree helpers.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flapjax.utils.data_structures import (
        AdjointSolverSettings,
        ConvergenceSettings,
        ConvergenceStatus,
        ModalFilter,
        ModalOutputSettings,
        TrimSolverSettings,
    )
    from flapjax.utils.print_utils import get_verbosity, set_verbosity, verbosity, warn
    from flapjax.utils.utils import KEEP, Keep, keep_or, make_pytree, pytree_clone

_EXPORTS: dict[str, str] = {
    "AdjointSolverSettings": "flapjax.utils.data_structures",
    "ConvergenceSettings": "flapjax.utils.data_structures",
    "ConvergenceStatus": "flapjax.utils.data_structures",
    "ModalFilter": "flapjax.utils.data_structures",
    "ModalOutputSettings": "flapjax.utils.data_structures",
    "TrimSolverSettings": "flapjax.utils.data_structures",
    "get_verbosity": "flapjax.utils.print_utils",
    "set_verbosity": "flapjax.utils.print_utils",
    "verbosity": "flapjax.utils.print_utils",
    "warn": "flapjax.utils.print_utils",
    "KEEP": "flapjax.utils.utils",
    "Keep": "flapjax.utils.utils",
    "keep_or": "flapjax.utils.utils",
    "make_pytree": "flapjax.utils.utils",
    "pytree_clone": "flapjax.utils.utils",
}

__all__ = [
    "KEEP",
    "AdjointSolverSettings",
    "ConvergenceSettings",
    "ConvergenceStatus",
    "Keep",
    "ModalFilter",
    "ModalOutputSettings",
    "TrimSolverSettings",
    "get_verbosity",
    "keep_or",
    "make_pytree",
    "pytree_clone",
    "set_verbosity",
    "verbosity",
    "warn",
]


def __getattr__(name: str) -> object:
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    from importlib import import_module

    value = getattr(import_module(module_name), name)
    globals()[name] = value  # cache so subsequent lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return [*globals(), *__all__]
