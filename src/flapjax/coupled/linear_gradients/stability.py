from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import jax
from jax import Array
from jax import numpy as jnp

from flapjax.coupled.coupled import BaseCoupledAeroelastic
from flapjax.coupled.data_structures import (
    AeroelasticCase,
    AeroelasticDesignVariables,
    AeroelasticFullStates,
)
from flapjax.coupled.gradients.coupled import CoupledAeroelastic
from flapjax.coupled.gradients.data_structures import AeroelasticGradsToCompute
from flapjax.structure.utils import transform_nodal_vect
from flapjax.utils.data_structures import AdjointSolverSettings
from flapjax.utils.utils import pytree_clone

type StabilityObjective = Callable[
    [AeroelasticFullStates, AeroelasticDesignVariables, Array], Array
]

DIRECT_ADJOINT_SOLVER_SETTINGS: Final[AdjointSolverSettings] = AdjointSolverSettings(
    matrix_free=False
)


def build_reference_case(
        system: CoupledAeroelastic,
        dv: AeroelasticDesignVariables,
        varphi: Array,
        case: AeroelasticCase,
) -> tuple[AeroelasticCase, BaseCoupledAeroelastic]:
    r"""
    Rebuild the linearisation solution and aeroelastic object as a function of the design variables and static
    deformation.
    :param system: Coupled aeroelastic system.
    :param dv: Aeroelastic design variables.
    :param varphi: Structural configuration, ``(n_nodes, 6)``.
    :param case: A converged case used for linearisation.
    :return: Solution object for reference equilibrium and the inner coupled aeroelastic object with passed design
     variables.
    """
    inner = system.case_from_dv(dv)
    hg = inner.structure.compute_hg_from_varphi(varphi=varphi)
    aero_sol = inner.aero.static_solve(
        t=case.aero.t,
        hg=hg,
        horseshoe=False,
        cs_ang=inner.aero.cs_ang0,
    )

    # aero forcing, transformed to local frame
    f_ext_aero_global = aero_sol.project_forcing_to_beam(
        i_ts=0,
        rmat=hg[:, :3, :3],
        zeta_b0=inner.aero.deflected_zeta_b0(inner.aero.cs_ang0),
        include_unsteady=False,
    )
    f_ext_aero_local = transform_nodal_vect(
        f_ext_aero_global, jnp.transpose(hg[:, :3, :3], (0, 2, 1))
    )

    # find the structural states so that they propagate the derivatives correctly
    d_arr = inner.structure.make_d(hg)
    eps_arr = inner.structure.make_eps(d=d_arr)

    struct_case = pytree_clone(case.structure)
    struct_case.hg = hg
    struct_case.varphi = varphi
    struct_case.d = d_arr
    struct_case.eps = eps_arr
    struct_case.f_ext_aero = f_ext_aero_local

    return AeroelasticCase(structure=struct_case, aero=aero_sol), inner


def assemble_a(
        system: CoupledAeroelastic,
        dv: AeroelasticDesignVariables,
        varphi: Array,
        case: AeroelasticCase,
        n_struct_modes: int | None = None,
        batch_size: int | None = 4,
) -> Array:
    r"""
    Assemble the discrete-time aeroelastic system matrix as a function of deformation and design variables.
    :param system: The coupled aeroelastic system.
    :param dv: Aeroelastic design variables.
    :param varphi: Structural configuration, ``(n_nodes, 6)``.
    :param case: A converged aeroelastic case around which to linearise.
    :param n_struct_modes: Structural mode count.
    :param batch_size: Batch size for constructing the Jacobian.
    :return: Discrete-time system matrix, ``(n_states, n_states)``.
    """
    # find the aeroelastic object and the reference case for linearisation
    ref, inner = build_reference_case(system, dv, varphi, case)

    # linearise system and return the system matrix
    linear = inner.linearise(
        reference=ref,
        skip_checks=True,
        batch_size=batch_size,
        n_struct_modes=n_struct_modes,
    )
    return linear.sys.a


def eig_left_right(a: Array) -> tuple[Array, Array, Array]:
    r"""
    Compute right and left eigenvectors of a square matrix, matched by nearest
    eigenvalue.
    :param a: Square matrix, ``(n, n)``.
    :return: Tuple of eigenvalues, right eigenvectors, and left eigenvectors, with ordering matched by nearest
    eigenvalue.
    """
    lam_r, phi_r = jnp.linalg.eig(a)
    lam_l, phi_l = jnp.linalg.eig(a.T)
    n = lam_r.shape[0]

    def body(i, carry):
        # function to loop to perform matching of left and right eigenvectors by nearest eigenvalue
        used, idx_ = carry
        d = jnp.where(used, jnp.inf, jnp.abs(lam_r[i] - lam_l))
        j = jnp.argmin(d)
        return used.at[j].set(True), idx_.at[i].set(j)

    used0 = jnp.zeros(n, dtype=bool)
    idx0 = jnp.zeros(n, dtype=int)
    _, idx = jax.lax.fori_loop(0, n, body, (used0, idx0))
    return lam_r, phi_r, phi_l[:, idx]


def linearised_objective_gradient(
        system: CoupledAeroelastic,
        case: AeroelasticCase,
        dv: AeroelasticDesignVariables,
        objective: Callable[[AeroelasticFullStates, AeroelasticDesignVariables, Any], Array],
        z: Any,
        pull_z: Callable[[Any], tuple[AeroelasticDesignVariables, Array]],
        batch_size: int | None,
        solver_settings: AdjointSolverSettings,
) -> tuple[Array, AeroelasticDesignVariables]:
    r"""
    Gradient of an objective of some quantity ``z`` obtained by linearising about a static equilibrium, including the
    dependence of the equilibrium on the design variables.
    :param system: The coupled aeroelastic system.
    :param case: Converged static solution around which to linearise.
    :param dv: Design variables to differentiate with respect to.
    :param objective: Function of the full aeroelastic states, design variables and ``z``.
    :param z: Quantity obtained from the linearised system.
    :param pull_z: Function mapping a cotangent of ``z`` to cotangents of the design variables and the deformation.
    :param batch_size: Batch size for assembling the static residual Jacobian in the direct solve.
    :param solver_settings: Linear-solver settings for the static adjoint.
    :return: Primal value of the objective, and its gradient with respect to the design variables.
    """
    varphi = case.structure.varphi
    struct_dv_full = system.get_design_variables(
        case=case, grads_to_compute=None
    ).structure

    def _objective(dv_: AeroelasticDesignVariables, z_: Any, varphi_: Array) -> Array:
        states, _ = system.aeroelastic_states_res_from_dv_varphi(
            dv=dv_,
            varphi=varphi_,
            thrust=case.structure.thrust,
            t=case.aero.t,
            i_ts=0,
            use_horseshoe=False,
            f_ext_dead=struct_dv_full.f_ext_dead,
            f_ext_follower=struct_dv_full.f_ext_follower,
        )
        return objective(states, dv_, z_)

    j_val, vjp_j = jax.vjp(_objective, dv, z, varphi)
    n_f = j_val.size
    dv_bar_direct, z_bar, varphi_bar_direct = jax.vmap(vjp_j)(
        jnp.eye(n_f).reshape(n_f, *j_val.shape)
    )
    dv_bar_z, varphi_bar_z = jax.vmap(pull_z)(z_bar)

    grad = dv.select_from(dv_bar_direct, f_shape=(n_f,))
    grad += dv.select_from(dv_bar_z, f_shape=(n_f,)).map(jnp.real, f_shape=(n_f,))

    # indirect dependence through the equilibrium
    via_eq, _ = system._equilibrium_vjp(
        case=case,
        dv=dv,
        seed_varphi=jnp.real(varphi_bar_direct + varphi_bar_z).reshape(n_f, -1),
        horseshoe=False,
        solver_settings=solver_settings,
        batch_size=batch_size,
    )
    grad += via_eq
    return j_val, grad.with_f_shape(j_val.shape)


def stability_adjoint(
        system: CoupledAeroelastic,
        case: AeroelasticCase,
        objective: StabilityObjective,
        grads_to_compute: AeroelasticGradsToCompute | None = None,
        batch_size: int = 32,
        n_struct_modes: int | None = None,
        lam_tol: float = 1e-6,
        solver_settings: AdjointSolverSettings = DIRECT_ADJOINT_SOLVER_SETTINGS,
) -> tuple[Array, AeroelasticDesignVariables]:
    r"""
    Compute the sensitivities of some objective that refers to the aeroelastic continuous-time eigenvalues, full system
    states and design variables, with respect to the design variables.
    :param system: The coupled aeroelastic system.
    :param case: Converged static solution around which to linearise.
    :param objective: Function which takes the full aeroelastic states, aeroelastic design variables, and the full
    continuous-time eigenvalue vector, and returns a real-valued objective.
    :param grads_to_compute: Which design variable gradients to request.
    :param batch_size: Batch size for Jacobian materialisation.
    :param n_struct_modes: Structural mode count for modal projection.
    :param lam_tol: Discrete eigenvalues with ``|lam_d| < lam_tol`` are excluded from the eigenvalue
        adjoint.
    :param solver_settings: Linear-solver settings for the static adjoint.
    :return: Primal value of the objective, and its gradient with respect to the design variables.
    """
    if grads_to_compute is None:
        grads_to_compute = AeroelasticGradsToCompute()

    # extract base parameters
    varphi_eq = case.structure.varphi
    dv_ref = system.get_design_variables(case=case, grads_to_compute=grads_to_compute)
    dt = dv_ref.aero.dt if dv_ref.aero.dt is not None else system.aero.dt

    # assemble system matrix and compute eigendecomposition
    a_matrix = assemble_a(
        system,
        dv_ref,
        varphi_eq,
        case,
        n_struct_modes=n_struct_modes,
        batch_size=batch_size,
    )
    lam_d, phi_r, phi_l = eig_left_right(a_matrix)

    # continuous time eigenvalues
    def _lam_c_of_dt(dt_: Array) -> Array:
        return jnp.log(lam_d) / dt_

    lam_c, vjp_lam_c_dt = jax.vjp(_lam_c_of_dt, dt)

    # build one A-cotangent per output row, with filter to ignore defective modes
    c_denom = jnp.einsum("ij,ij->j", phi_l, phi_r)
    mode_ok = (jnp.abs(c_denom) > 1e-12) & (jnp.abs(lam_d) > lam_tol)
    lam_d_safe = jnp.where(mode_ok, lam_d, 1.0)

    def _make_a_bar_row(dj_row: Array) -> Array:
        w_d = jnp.conj(dj_row) / (dt * lam_d_safe)
        coeff = jnp.where(mode_ok, w_d / c_denom, 0.0)
        return jnp.real(phi_l @ jnp.diag(coeff) @ phi_r.T)

    # create a VJP for the system matrix construction
    def _a_fn(dv_, varphi_):
        return assemble_a(
            system,
            dv_,
            varphi_,
            case,
            n_struct_modes=n_struct_modes,
            batch_size=batch_size,
        )

    _, vjp_a = jax.vjp(_a_fn, dv_ref, varphi_eq)

    def _pull_lam_c(
            d_j_d_lam_c: Array,
    ) -> tuple[AeroelasticDesignVariables, Array]:
        dv_bar, varphi_bar = vjp_a(_make_a_bar_row(d_j_d_lam_c))

        # direct dependence of lam_c on dt
        if dv_bar.aero.dt is not None:
            dv_bar.aero.dt += jnp.real(vjp_lam_c_dt(d_j_d_lam_c)[0])
        return dv_bar, varphi_bar

    return linearised_objective_gradient(
        system=system,
        case=case,
        dv=dv_ref,
        objective=objective,
        z=lam_c,
        pull_z=_pull_lam_c,
        batch_size=batch_size,
        solver_settings=solver_settings,
    )
