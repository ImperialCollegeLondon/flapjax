"""
Unsteady vortex lattice method: grids, wake, flowfields, and linearisation.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flapjax.aero.data_structures import AeroCase, GridDiscretisation
    from flapjax.aero.flowfields import (
        ConstantFlowField,
        FlowField,
        OneMinusCosineFlowField,
        VortexFilamentPairFlowField,
    )
    from flapjax.aero.frequency_flowfields import (
        ContinuousCosineFlowField,
        DrydenFlowField,
        FrequencyFlowField,
        VonKarmanFlowField,
    )
    from flapjax.aero.gradients.data_structures import (
        AeroFullStates,
        AeroGradsToCompute,
    )
    from flapjax.aero.linear.data_structures import (
        AeroInputUnflattened,
        AeroLinearResult,
        AeroOutputUnflattened,
        AeroStateUnflattened,
    )
    from flapjax.aero.linear.linear_uvlm import LinearUVLM
    from flapjax.aero.utils import (
        KernelFunction,
        PolarFunction,
        add_control_surface,
        cs_ang_to_cs_vel,
        cs_vel_to_cs_ang,
        make_rectangular_grid,
    )
    from flapjax.aero.uvlm import UVLM

_EXPORTS: dict[str, str] = {
    "AeroCase": "flapjax.aero.data_structures",
    "GridDiscretisation": "flapjax.aero.data_structures",
    "ConstantFlowField": "flapjax.aero.flowfields",
    "FlowField": "flapjax.aero.flowfields",
    "OneMinusCosineFlowField": "flapjax.aero.flowfields",
    "VortexFilamentPairFlowField": "flapjax.aero.flowfields",
    "ContinuousCosineFlowField": "flapjax.aero.frequency_flowfields",
    "DrydenFlowField": "flapjax.aero.frequency_flowfields",
    "FrequencyFlowField": "flapjax.aero.frequency_flowfields",
    "VonKarmanFlowField": "flapjax.aero.frequency_flowfields",
    "AeroFullStates": "flapjax.aero.gradients.data_structures",
    "AeroGradsToCompute": "flapjax.aero.gradients.data_structures",
    "AeroInputUnflattened": "flapjax.aero.linear.data_structures",
    "AeroLinearResult": "flapjax.aero.linear.data_structures",
    "AeroOutputUnflattened": "flapjax.aero.linear.data_structures",
    "AeroStateUnflattened": "flapjax.aero.linear.data_structures",
    "LinearUVLM": "flapjax.aero.linear.linear_uvlm",
    "KernelFunction": "flapjax.aero.utils",
    "PolarFunction": "flapjax.aero.utils",
    "add_control_surface": "flapjax.aero.utils",
    "cs_ang_to_cs_vel": "flapjax.aero.utils",
    "cs_vel_to_cs_ang": "flapjax.aero.utils",
    "make_rectangular_grid": "flapjax.aero.utils",
    "UVLM": "flapjax.aero.uvlm",
}

__all__ = [
    "UVLM",
    "AeroCase",
    "AeroFullStates",
    "AeroGradsToCompute",
    "AeroInputUnflattened",
    "AeroLinearResult",
    "AeroOutputUnflattened",
    "AeroStateUnflattened",
    "ConstantFlowField",
    "ContinuousCosineFlowField",
    "DrydenFlowField",
    "FlowField",
    "FrequencyFlowField",
    "GridDiscretisation",
    "KernelFunction",
    "LinearUVLM",
    "OneMinusCosineFlowField",
    "PolarFunction",
    "VonKarmanFlowField",
    "VortexFilamentPairFlowField",
    "add_control_surface",
    "cs_ang_to_cs_vel",
    "cs_vel_to_cs_ang",
    "make_rectangular_grid",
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
