"""
VTK/VTU export for beams, aerodynamic grids, and mode shapes.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flapjax.plotting.aerogrid import GridVTSSeries, plot_grid_to_vtk
    from flapjax.plotting.beam import BeamVTUSeries, interpolate_beam, plot_beam_to_vtk
    from flapjax.plotting.modal import plot_modes_vtu
    from flapjax.plotting.pvd import write_pvd

_EXPORTS: dict[str, str] = {
    "GridVTSSeries": "flapjax.plotting.aerogrid",
    "plot_grid_to_vtk": "flapjax.plotting.aerogrid",
    "BeamVTUSeries": "flapjax.plotting.beam",
    "interpolate_beam": "flapjax.plotting.beam",
    "plot_beam_to_vtk": "flapjax.plotting.beam",
    "plot_modes_vtu": "flapjax.plotting.modal",
    "write_pvd": "flapjax.plotting.pvd",
}

__all__ = [
    "BeamVTUSeries",
    "GridVTSSeries",
    "interpolate_beam",
    "plot_beam_to_vtk",
    "plot_grid_to_vtk",
    "plot_modes_vtu",
    "write_pvd",
]


def __getattr__(name: str) -> object:
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    from importlib import import_module

    value = getattr(import_module(module_name), name)
    globals()[name] = value  # cache so subsequent lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return [*globals(), *__all__]
