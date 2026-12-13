"""
FLAPJAX: a differentiable nonlinear aeroelastic solver written in JAX. The most commonly used names are re-exported
here.
"""

from typing import TYPE_CHECKING

# use 64-bit floats everywhere in the code by default
import jax

jax.config.update("jax_enable_x64", True)
del jax  # keep jax out of the flapjax namespace

if TYPE_CHECKING:
    from flapjax.aero import (
        UVLM,
        AeroCase,
        ConstantFlowField,
        FlowField,
        GridDiscretisation,
        LinearUVLM,
        OneMinusCosineFlowField,
        VonKarmanFlowField,
        add_control_surface,
        make_rectangular_grid,
    )
    from flapjax.coupled import (
        AeroelasticCase,
        AeroelasticGradsToCompute,
        BaseCoupledAeroelastic,
        CoupledAeroelastic,
        LinearCoupled,
        stability_adjoint,
    )
    from flapjax.structure import (
        BeamStructure,
        LinearBeam,
        OptionalJacobians,
        SpringDamper,
        StructureCase,
        StructureGradsToCompute,
    )
    from flapjax.utils import KEEP, ConvergenceSettings, Keep, set_verbosity, verbosity

_EXPORTS: dict[str, str] = {
    # structure
    "BeamStructure": "flapjax.structure",
    "LinearBeam": "flapjax.structure",
    "OptionalJacobians": "flapjax.structure",
    "SpringDamper": "flapjax.structure",
    "StructureCase": "flapjax.structure",
    "StructureGradsToCompute": "flapjax.structure",
    # aero
    "UVLM": "flapjax.aero",
    "AeroCase": "flapjax.aero",
    "ConstantFlowField": "flapjax.aero",
    "FlowField": "flapjax.aero",
    "GridDiscretisation": "flapjax.aero",
    "LinearUVLM": "flapjax.aero",
    "OneMinusCosineFlowField": "flapjax.aero",
    "VonKarmanFlowField": "flapjax.aero",
    "add_control_surface": "flapjax.aero",
    "make_rectangular_grid": "flapjax.aero",
    # coupled
    "AeroelasticCase": "flapjax.coupled",
    "AeroelasticGradsToCompute": "flapjax.coupled",
    "BaseCoupledAeroelastic": "flapjax.coupled",
    "CoupledAeroelastic": "flapjax.coupled",
    "LinearCoupled": "flapjax.coupled",
    "stability_adjoint": "flapjax.coupled",
    # utils
    "KEEP": "flapjax.utils",
    "Keep": "flapjax.utils",
    "ConvergenceSettings": "flapjax.utils",
    "set_verbosity": "flapjax.utils",
    "verbosity": "flapjax.utils",
}

__all__ = [
    "KEEP",
    "UVLM",
    "AeroCase",
    "AeroelasticCase",
    "AeroelasticGradsToCompute",
    "BaseCoupledAeroelastic",
    "BeamStructure",
    "ConstantFlowField",
    "ConvergenceSettings",
    "CoupledAeroelastic",
    "FlowField",
    "GridDiscretisation",
    "Keep",
    "LinearBeam",
    "LinearCoupled",
    "LinearUVLM",
    "OneMinusCosineFlowField",
    "OptionalJacobians",
    "SpringDamper",
    "StructureCase",
    "StructureGradsToCompute",
    "VonKarmanFlowField",
    "add_control_surface",
    "make_rectangular_grid",
    "set_verbosity",
    "stability_adjoint",
    "verbosity",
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
