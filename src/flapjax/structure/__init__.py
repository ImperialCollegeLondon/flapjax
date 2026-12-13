"""
Nonlinear geometrically-exact beam with SE(3) kinematics.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flapjax.structure.constraints import (
        GroundedHinge,
        HardConstraint,
        MultibodyHinge,
        PrescribedMotion,
        SoftConstraint,
        SpringDamper,
    )
    from flapjax.structure.data_structures import OptionalJacobians, StructureCase
    from flapjax.structure.gradients.beam import BeamStructure
    from flapjax.structure.gradients.data_structures import (
        StructureDesignVariables,
        StructureFullStates,
        StructureGradsToCompute,
    )
    from flapjax.structure.linear.data_structures import (
        StructureInputUnflattened,
        StructureLinearResult,
        StructureOutputUnflattened,
        StructureStateUnflattened,
    )
    from flapjax.structure.linear.linear_beam import LinearBeam
    from flapjax.structure.utils import get_solve_dofs, nodal_cut_loads

_EXPORTS: dict[str, str] = {
    "GroundedHinge": "flapjax.structure.constraints",
    "HardConstraint": "flapjax.structure.constraints",
    "MultibodyHinge": "flapjax.structure.constraints",
    "PrescribedMotion": "flapjax.structure.constraints",
    "SoftConstraint": "flapjax.structure.constraints",
    "SpringDamper": "flapjax.structure.constraints",
    "OptionalJacobians": "flapjax.structure.data_structures",
    "StructureCase": "flapjax.structure.data_structures",
    "BeamStructure": "flapjax.structure.gradients.beam",
    "StructureDesignVariables": "flapjax.structure.gradients.data_structures",
    "StructureFullStates": "flapjax.structure.gradients.data_structures",
    "StructureGradsToCompute": "flapjax.structure.gradients.data_structures",
    "StructureInputUnflattened": "flapjax.structure.linear.data_structures",
    "StructureLinearResult": "flapjax.structure.linear.data_structures",
    "StructureOutputUnflattened": "flapjax.structure.linear.data_structures",
    "StructureStateUnflattened": "flapjax.structure.linear.data_structures",
    "LinearBeam": "flapjax.structure.linear.linear_beam",
    "get_solve_dofs": "flapjax.structure.utils",
    "nodal_cut_loads": "flapjax.structure.utils",
}

__all__ = [
    "BeamStructure",
    "GroundedHinge",
    "HardConstraint",
    "LinearBeam",
    "MultibodyHinge",
    "OptionalJacobians",
    "PrescribedMotion",
    "SoftConstraint",
    "SpringDamper",
    "StructureCase",
    "StructureDesignVariables",
    "StructureFullStates",
    "StructureGradsToCompute",
    "StructureInputUnflattened",
    "StructureLinearResult",
    "StructureOutputUnflattened",
    "StructureStateUnflattened",
    "get_solve_dofs",
    "nodal_cut_loads",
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
