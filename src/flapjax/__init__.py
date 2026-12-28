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
        AeroFullStates,
        AeroGradsToCompute,
        ConstantFlowField,
        ContinuousCosineFlowField,
        DrydenFlowField,
        FlowField,
        FrequencyFlowField,
        GridDiscretisation,
        LinearUVLM,
        OneMinusCosineFlowField,
        PolarFunction,
        VonKarmanFlowField,
        VortexFilamentPairFlowField,
        add_control_surface,
        cs_ang_to_cs_vel,
        cs_vel_to_cs_ang,
        make_rectangular_grid,
    )
    from flapjax.algebra import ArrayList
    from flapjax.coupled import (
        AeroelasticCase,
        AeroelasticDesignVariables,
        AeroelasticFullStates,
        AeroelasticGradsToCompute,
        BaseCoupledAeroelastic,
        CoupledAeroelastic,
        LinearCoupled,
        TrimCondition,
        TrimVariables,
        gust_frf_adjoint,
        stability_adjoint,
    )
    from flapjax.structure import (
        BeamStructure,
        GroundedHinge,
        HardConstraint,
        LinearBeam,
        MultibodyHinge,
        OptionalJacobians,
        PrescribedMotion,
        SoftConstraint,
        SpringDamper,
        StructureCase,
        StructureDesignVariables,
        StructureFullStates,
        StructureGradsToCompute,
        get_solve_dofs,
        nodal_cut_loads,
    )
    from flapjax.utils import (
        KEEP,
        AdjointSolverSettings,
        ConvergenceSettings,
        Keep,
        ModalFilter,
        ModalOutputSettings,
        TrimSolverSettings,
        set_verbosity,
        verbosity,
        warn,
    )

_EXPORTS: dict[str, str] = {
    # structure
    "BeamStructure": "flapjax.structure",
    "GroundedHinge": "flapjax.structure",
    "HardConstraint": "flapjax.structure",
    "SoftConstraint": "flapjax.structure",
    "LinearBeam": "flapjax.structure",
    "MultibodyHinge": "flapjax.structure",
    "OptionalJacobians": "flapjax.structure",
    "PrescribedMotion": "flapjax.structure",
    "SpringDamper": "flapjax.structure",
    "StructureCase": "flapjax.structure",
    "StructureDesignVariables": "flapjax.structure",
    "StructureFullStates": "flapjax.structure",
    "StructureGradsToCompute": "flapjax.structure",
    "get_solve_dofs": "flapjax.structure",
    "nodal_cut_loads": "flapjax.structure",
    # aero
    "UVLM": "flapjax.aero",
    "AeroCase": "flapjax.aero",
    "AeroFullStates": "flapjax.aero",
    "AeroGradsToCompute": "flapjax.aero",
    "ConstantFlowField": "flapjax.aero",
    "ContinuousCosineFlowField": "flapjax.aero",
    "DrydenFlowField": "flapjax.aero",
    "FlowField": "flapjax.aero",
    "FrequencyFlowField": "flapjax.aero",
    "GridDiscretisation": "flapjax.aero",
    "LinearUVLM": "flapjax.aero",
    "OneMinusCosineFlowField": "flapjax.aero",
    "PolarFunction": "flapjax.aero",
    "VonKarmanFlowField": "flapjax.aero",
    "VortexFilamentPairFlowField": "flapjax.aero",
    "add_control_surface": "flapjax.aero",
    "cs_ang_to_cs_vel": "flapjax.aero",
    "cs_vel_to_cs_ang": "flapjax.aero",
    "make_rectangular_grid": "flapjax.aero",
    # coupled
    "AeroelasticCase": "flapjax.coupled",
    "AeroelasticDesignVariables": "flapjax.coupled",
    "AeroelasticFullStates": "flapjax.coupled",
    "AeroelasticGradsToCompute": "flapjax.coupled",
    "BaseCoupledAeroelastic": "flapjax.coupled",
    "CoupledAeroelastic": "flapjax.coupled",
    "LinearCoupled": "flapjax.coupled",
    "TrimCondition": "flapjax.coupled",
    "TrimVariables": "flapjax.coupled",
    "gust_frf_adjoint": "flapjax.coupled",
    "stability_adjoint": "flapjax.coupled",
    # algebra
    "ArrayList": "flapjax.algebra",
    # utils
    "KEEP": "flapjax.utils",
    "Keep": "flapjax.utils",
    "AdjointSolverSettings": "flapjax.utils",
    "ConvergenceSettings": "flapjax.utils",
    "ModalFilter": "flapjax.utils",
    "ModalOutputSettings": "flapjax.utils",
    "TrimSolverSettings": "flapjax.utils",
    "set_verbosity": "flapjax.utils",
    "verbosity": "flapjax.utils",
    "warn": "flapjax.utils",
}

__all__ = [
    "KEEP",
    "UVLM",
    "AdjointSolverSettings",
    "AeroCase",
    "AeroFullStates",
    "AeroGradsToCompute",
    "AeroelasticCase",
    "AeroelasticDesignVariables",
    "AeroelasticFullStates",
    "AeroelasticGradsToCompute",
    "ArrayList",
    "BaseCoupledAeroelastic",
    "BeamStructure",
    "ConstantFlowField",
    "ContinuousCosineFlowField",
    "ConvergenceSettings",
    "CoupledAeroelastic",
    "DrydenFlowField",
    "FlowField",
    "FrequencyFlowField",
    "GridDiscretisation",
    "GroundedHinge",
    "HardConstraint",
    "Keep",
    "LinearBeam",
    "LinearCoupled",
    "LinearUVLM",
    "ModalFilter",
    "ModalOutputSettings",
    "MultibodyHinge",
    "OneMinusCosineFlowField",
    "OptionalJacobians",
    "PolarFunction",
    "PrescribedMotion",
    "SoftConstraint",
    "SpringDamper",
    "StructureCase",
    "StructureDesignVariables",
    "StructureFullStates",
    "StructureGradsToCompute",
    "TrimCondition",
    "TrimSolverSettings",
    "TrimVariables",
    "VonKarmanFlowField",
    "VortexFilamentPairFlowField",
    "add_control_surface",
    "cs_ang_to_cs_vel",
    "cs_vel_to_cs_ang",
    "get_solve_dofs",
    "gust_frf_adjoint",
    "make_rectangular_grid",
    "nodal_cut_loads",
    "set_verbosity",
    "stability_adjoint",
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
