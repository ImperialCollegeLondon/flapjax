"""
SE(3)/SO(3) algebra, array containers, quadrature, and AD helpers.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flapjax.algebra.array_utils import ArrayList, ArrayListShape
    from flapjax.algebra.base import ADMode, jacrev_custom
    from flapjax.algebra.integration import gauss_legendre, gauss_lobatto

_EXPORTS: dict[str, str] = {
    "ArrayList": "flapjax.algebra.array_utils",
    "ArrayListShape": "flapjax.algebra.array_utils",
    "ADMode": "flapjax.algebra.base",
    "jacrev_custom": "flapjax.algebra.base",
    "gauss_legendre": "flapjax.algebra.integration",
    "gauss_lobatto": "flapjax.algebra.integration",
}

__all__ = [
    "ADMode",
    "ArrayList",
    "ArrayListShape",
    "gauss_legendre",
    "gauss_lobatto",
    "jacrev_custom",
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
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return [*globals(), *__all__]
