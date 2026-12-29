from __future__ import annotations

from collections.abc import Callable

import jax
from jax import Array

from flapjax.aero.frequency_flowfields import FrequencyFlowField
from flapjax.coupled.data_structures import (
    AeroelasticCase,
    AeroelasticDesignVariables,
    AeroelasticFullStates,
)
from flapjax.coupled.gradients.coupled import CoupledAeroelastic
from flapjax.coupled.gradients.data_structures import AeroelasticGradsToCompute
from flapjax.coupled.linear.data_structures import AeroelasticOutputUnflattened
from flapjax.coupled.linear_gradients.stability import (
    DIRECT_ADJOINT_SOLVER_SETTINGS,
    build_reference_case,
    linearised_objective_gradient,
)
from flapjax.utils.data_structures import AdjointSolverSettings

type FRFObjective = Callable[
    [AeroelasticFullStates, AeroelasticDesignVariables, AeroelasticOutputUnflattened],
    Array,
]


def _compute_gust_frf_base(
        system: CoupledAeroelastic,
        dv: AeroelasticDesignVariables,
        varphi: Array,
        case: AeroelasticCase,
        omega: Array,
        frf_flowfield: FrequencyFlowField | None = None,
        batch_size: int | None = 4,
        n_struct_modes: int | None = None,
        freq_batch_size: int | None = None,
) -> Array:
    ref, inner = build_reference_case(system, dv, varphi, case)
    linear = inner.linearise(
        reference=ref,
        skip_checks=True,
        batch_size=batch_size,
        n_struct_modes=n_struct_modes,
    )
    return linear.frf_base(
        omega=omega, flowfield=frf_flowfield, freq_batch_size=freq_batch_size
    )


def compute_gust_frf(
        system: CoupledAeroelastic,
        dv: AeroelasticDesignVariables,
        varphi: Array,
        case: AeroelasticCase,
        omega: Array,
        frf_flowfield: FrequencyFlowField | None = None,
        batch_size: int | None = 4,
        n_struct_modes: int | None = None,
        freq_batch_size: int | None = None,
) -> AeroelasticOutputUnflattened:
    r"""
    Compute the gust frequency response function using JVP through the coupled step.

    When ``frf_flowfield`` is provided the result is PSD-weighted (each
    frequency row scaled by ``sqrt(psd(omega))``). When ``None``, the raw
    transfer function is returned.

    :param system: The coupled aeroelastic system.
    :param dv: Aeroelastic design variables.
    :param varphi: Structural configuration, ``(n_nodes, 6)``.
    :param case: Converged aeroelastic case around which to linearise.
    :param omega: Angular frequencies in rad/s, ``(n_freq,)``.
    :param frf_flowfield: Frequency-domain turbulence spectrum. If ``None``,
        the raw transfer function is returned.
    :param batch_size: Batch size for Jacobian materialisation of the A matrix.
    :param n_struct_modes: Number of structural modes to retain in the linearised system.
        ``None`` (the default) keeps the full nodal DOFs.
    :param freq_batch_size: Frequencies evaluated at once, or None to size it automatically.
    :return: Gust FRF with ``q`` and ``q_dot`` fields.
    """
    ref, inner = build_reference_case(system, dv, varphi, case)
    linear = inner.linearise(
        reference=ref,
        skip_checks=True,
        batch_size=batch_size,
        n_struct_modes=n_struct_modes,
    )
    return linear.frf(
        omega=omega, flowfield=frf_flowfield, freq_batch_size=freq_batch_size
    )


def gust_frf_adjoint(
        system: CoupledAeroelastic,
        case: AeroelasticCase,
        omega: Array,
        objective: FRFObjective,
        frf_flowfield: FrequencyFlowField | None = None,
        grads_to_compute: AeroelasticGradsToCompute | None = None,
        batch_size: int = 32,
        freq_batch_size: int | None = None,
        solver_settings: AdjointSolverSettings = DIRECT_ADJOINT_SOLVER_SETTINGS,
) -> tuple[Array, AeroelasticDesignVariables]:
    r"""
    Compute sensitivities of an objective that depends on the gust FRF with
    respect to design variables.
    :param system: The coupled aeroelastic system.
    :param case: Converged static solution around which to linearise.
    :param omega: Frequencies to sample in rad/s, ``(n_freq,)``.
    :param objective: Function ``(full_states, design_variables, H_gust) -> scalar``
        where ``H_gust`` is the complex gust FRF, ``(n_freq, n_outputs)``.
    :param frf_flowfield: Frequency-domain turbulence spectrum. If ``None``,
        the raw transfer function is passed to the objective.
    :param grads_to_compute: Which design variable gradients to request.
    :param batch_size: Batch size for Jacobian materialisation.
    :param freq_batch_size: Frequencies evaluated at once, or None to size it automatically.
    :param solver_settings: Linear-solver settings for the static adjoint.
    :return: Primal objective value and its gradient w.r.t. design variables.
    """
    if grads_to_compute is None:
        grads_to_compute = AeroelasticGradsToCompute()

    varphi_eq = case.structure.varphi
    dv_ref = system.get_design_variables(case=case, grads_to_compute=grads_to_compute)

    # compute primal gust FRF
    h_gust = _compute_gust_frf_base(
        system, dv_ref, varphi_eq, case, omega, frf_flowfield,
        batch_size=batch_size,
        freq_batch_size=freq_batch_size,
    )

    n_out = h_gust.shape[1] // 2

    def _unpack_h(h_: Array) -> AeroelasticOutputUnflattened:
        return AeroelasticOutputUnflattened(q=h_[:, :n_out], q_dot=h_[:, n_out:])

    def _gust_frf_fn(dv_: AeroelasticDesignVariables, varphi_: Array) -> Array:
        # differentiate through FRF computation
        return _compute_gust_frf_base(
            system, dv_, varphi_, case, omega, frf_flowfield,
            batch_size=batch_size,
            freq_batch_size=freq_batch_size,
        )

    _, vjp_gust = jax.vjp(_gust_frf_fn, dv_ref, varphi_eq)

    return linearised_objective_gradient(
        system=system,
        case=case,
        dv=dv_ref,
        objective=lambda states, dv, h: objective(states, dv, _unpack_h(h)),
        z=h_gust,
        pull_z=vjp_gust,
        batch_size=batch_size,
        solver_settings=solver_settings,
    )
