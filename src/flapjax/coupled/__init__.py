"""
Fluid-structure interaction: coupled beam + UVLM solves and adjoints.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flapjax.coupled.coupled import BaseCoupledAeroelastic
    from flapjax.coupled.data_structures import (
        AeroelasticCase,
        AeroelasticDesignVariables,
        AeroelasticFullStates,
    )
    from flapjax.coupled.gradients.coupled import CoupledAeroelastic
    from flapjax.coupled.gradients.data_structures import (
        AeroelasticGradsToCompute,
        TrimCondition,
        TrimVariables,
    )
    from flapjax.coupled.linear.data_structures import (
        AeroelasticInputUnflattened,
        AeroelasticLinearResult,
        AeroelasticOutputUnflattened,
        AeroelasticStateUnflattened,
    )
    from flapjax.coupled.linear.linear_coupled import LinearCoupled
    from flapjax.coupled.linear_aero_coupled import NonlinearBeamLinearAero
    from flapjax.coupled.linear_gradients.frf import (
        FRFObjective,
        compute_gust_frf,
        gust_frf_adjoint,
    )
    from flapjax.coupled.linear_gradients.stability import (
        StabilityObjective,
        assemble_a,
        build_reference_case,
        eig_left_right,
        stability_adjoint,
    )

_EXPORTS: dict[str, str] = {
    "BaseCoupledAeroelastic": "flapjax.coupled.coupled",
    "AeroelasticCase": "flapjax.coupled.data_structures",
    "AeroelasticDesignVariables": "flapjax.coupled.data_structures",
    "AeroelasticFullStates": "flapjax.coupled.data_structures",
    "CoupledAeroelastic": "flapjax.coupled.gradients.coupled",
    "AeroelasticGradsToCompute": "flapjax.coupled.gradients.data_structures",
    "TrimCondition": "flapjax.coupled.gradients.data_structures",
    "TrimVariables": "flapjax.coupled.gradients.data_structures",
    "AeroelasticInputUnflattened": "flapjax.coupled.linear.data_structures",
    "AeroelasticLinearResult": "flapjax.coupled.linear.data_structures",
    "AeroelasticOutputUnflattened": "flapjax.coupled.linear.data_structures",
    "AeroelasticStateUnflattened": "flapjax.coupled.linear.data_structures",
    "LinearCoupled": "flapjax.coupled.linear.linear_coupled",
    "NonlinearBeamLinearAero": "flapjax.coupled.linear_aero_coupled",
    "FRFObjective": "flapjax.coupled.linear_gradients.frf",
    "compute_gust_frf": "flapjax.coupled.linear_gradients.frf",
    "gust_frf_adjoint": "flapjax.coupled.linear_gradients.frf",
    "StabilityObjective": "flapjax.coupled.linear_gradients.stability",
    "assemble_a": "flapjax.coupled.linear_gradients.stability",
    "build_reference_case": "flapjax.coupled.linear_gradients.stability",
    "eig_left_right": "flapjax.coupled.linear_gradients.stability",
    "stability_adjoint": "flapjax.coupled.linear_gradients.stability",
}

__all__ = [
    "AeroelasticCase",
    "AeroelasticDesignVariables",
    "AeroelasticFullStates",
    "AeroelasticGradsToCompute",
    "AeroelasticInputUnflattened",
    "AeroelasticLinearResult",
    "AeroelasticOutputUnflattened",
    "AeroelasticStateUnflattened",
    "BaseCoupledAeroelastic",
    "CoupledAeroelastic",
    "FRFObjective",
    "LinearCoupled",
    "NonlinearBeamLinearAero",
    "StabilityObjective",
    "TrimCondition",
    "TrimVariables",
    "assemble_a",
    "build_reference_case",
    "compute_gust_frf",
    "eig_left_right",
    "gust_frf_adjoint",
    "stability_adjoint",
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
