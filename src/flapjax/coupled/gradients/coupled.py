from __future__ import annotations

import sys
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import AbstractContextManager
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, Any, Final, Self

import jax
from jax import Array, vmap
from jax import numpy as jnp

from flapjax.aero.gradients.data_structures import (
    AeroFullStates,
    AeroGradsToCompute,
)
from flapjax.aero.utils import project_forcing_to_beam
from flapjax.algebra.array_utils import ArrayList
from flapjax.algebra.base import ADMode, resolve_adjoint_i_ts_range
from flapjax.algebra.se3 import exp_se3
from flapjax.coupled.coupled import BaseCoupledAeroelastic
from flapjax.coupled.data_structures import (
    AeroelasticDesignVariables,
    AeroelasticFullStates,
    AeroelasticMinimalStates,
)
from flapjax.coupled.gradients.data_structures import (
    AeroelasticGradsToCompute,
    TrimCondition,
    TrimVariables,
)
from flapjax.coupled.gradients.utils import (
    expand_groups,
    group_key,
)
from flapjax.structure.constraints import HardConstraint, MultibodyHinge
from flapjax.structure.data_structures import OptionalJacobians, StructureMinimalStates
from flapjax.structure.gradients.beam import BeamStructure
from flapjax.structure.gradients.data_structures import (
    StructureDesignVariables,
    StructureFullStates,
    StructureGradsToCompute,
)
from flapjax.structure.time_integration import TimeIntegrator
from flapjax.structure.utils import get_solve_dofs, transform_nodal_vect
from flapjax.utils.data_structures import (
    DEFAULT_ADJOINT_SOLVER_SETTINGS,
    DEFAULT_TRIM_SOLVER_SETTINGS,
    AdjointSolverSettings,
    AdjointStatus,
    TrimSolverSettings,
)
from flapjax.utils.print_utils import (
    VerbosityLevel,
    get_verbosity,
    jax_print,
    map_verbosity_level,
    print_table_line,
    print_table_title,
    verbosity,
    warn,
)
from flapjax.utils.utils import dv_or, dv_or_keep, make_pytree, pytree_clone

if TYPE_CHECKING:
    from flapjax.coupled.coupled import AeroelasticCase


def _add_cot(a: Array, b: Array) -> Array:
    # integer leaves carry cotangents which do not support addition
    return a if a.dtype == jax.dtypes.float0 else a + b


type AeroelasticObjectiveFunction = Callable[
    [AeroelasticFullStates, AeroelasticDesignVariables, Any], Array
]
ORIENTATION_DICT: Final[dict[str, int]] = {"x": 0, "y": 1, "z": 2}

DEFAULT_GRADS_TO_COMPUTE: Final[AeroelasticGradsToCompute] = AeroelasticGradsToCompute()
DEFAULT_OPTIONAL_JACOBIANS: Final[OptionalJacobians] = OptionalJacobians(
    True, True, True, True
)
STATIC_GMRES_TOL: Final[float] = 1e-8
TRIM_UNKNOWN_GRADS: Final[AeroelasticGradsToCompute] = AeroelasticGradsToCompute(
    structure=StructureGradsToCompute(
        x0=False,
        orientation_euler=True,
        k_cs=False,
        m_cs=False,
        m_lumped=False,
        f_ext_follower=False,
        f_ext_dead=False,
        thrust_t=True,
    ),
    aero=AeroGradsToCompute(zeta_b0=False, cs_ang_t=True),
)


@dataclass(frozen=True)
class TrimSensitivity:
    r"""
    Sensitivity of each converged trim unknown with respect to design variables.
    """

    cs_ang: dict[str, AeroelasticDesignVariables]
    thrust: dict[str, AeroelasticDesignVariables]
    trim_angles: dict[str, AeroelasticDesignVariables]


@make_pytree
class CoupledAeroelastic(BaseCoupledAeroelastic):
    def aeroelastic_states_res_from_dv_varphi(
            self,
            dv: AeroelasticDesignVariables,
            varphi: Array,
            thrust: dict[str, Array],
            i_ts: int,
            t: Array,
            use_horseshoe: bool,
            force_relative_motion: bool = False,
            f_ext_dead: Array | None = None,
            f_ext_follower: Array | None = None,
    ) -> tuple[AeroelasticFullStates, Array]:
        r"""
        Obtain useful states and forcing residual from design variables and a minimal configuration vector.
        :param force_relative_motion: Evaluate the flowfield with ``relative_motion=True``, as a clamped
        static case requires. Set this when ``self.aero.flowfield`` may already have been mutated to
        ``relative_motion=False`` by ``initialise_dynamic``, which would otherwise leave the static solve
        with no freestream at all.
        :param f_ext_dead: Dead forces in the global frame, used when ``dv.structure.f_ext_dead`` is None.
        :param f_ext_follower: Follower forces, used when ``dv.structure.f_ext_follower`` is None.
        """

        # make a copy of the structure object to prevent modifying the original states
        inner_case = pytree_clone(self)

        struct_dv = dv.structure
        aero_dv = dv.aero
        aero = self.aero
        flowfield = (
            aero.flowfield.from_design_variables(design_variables=aero_dv.flowfield)
            if aero_dv.flowfield is not None
            else aero.flowfield
        )
        if force_relative_motion and not flowfield.relative_motion:
            flowfield = copy(flowfield)
            flowfield.relative_motion = True
        inner_case.set_design_variables(
            coords=dv_or_keep(struct_dv.x0),
            k_cs=dv_or_keep(struct_dv.k_cs),
            m_cs=dv_or_keep(struct_dv.m_cs),
            m_lumped=dv_or_keep(struct_dv.m_lumped),
            thrust_reference=dv_or_keep(struct_dv.thrust_t),
            orientation_euler=dv_or_keep(struct_dv.orientation_euler),
            flowfield=flowfield,
            dt=dv_or_keep(aero_dv.dt),
            zeta_b0=dv_or_keep(aero_dv.zeta_b0),
            cs_angles_reference=dv_or_keep(aero_dv.cs_ang_t),
            skip_checks=True,
        )

        exp_varphi = vmap(exp_se3)(varphi.reshape(-1, 6))  # (n_nodes, 4, 4)
        hg = jnp.einsum(
            "ijk,ikl->ijl", inner_case.structure.hg0, exp_varphi
        )  # (n_nodes, 4, 4)

        # evaluate aero forcing and project to beam nodes
        aero_sol = inner_case.aero.static_solve(hg=hg, t=t, horseshoe=use_horseshoe)
        f_ext_aero_global = aero_sol.project_forcing_to_beam(
            i_ts=0,
            rmat=hg[:, :3, :3],
            zeta_b0=inner_case.aero.deflected_zeta_b0(inner_case.aero.cs_ang0),
            include_unsteady=False,
        )

        d = inner_case.structure.make_d(hg)
        p_d = inner_case.structure.make_p_d(d)
        eps = inner_case.structure.make_eps(d)
        f_elem = inner_case.structure.make_f_elem(eps=eps)

        if inner_case.structure.use_gravity:
            m_t = inner_case.structure.make_m_t(d)
        else:
            m_t = None

        # both in the global frame, as make_f_res rotates them to the local frame
        f_dead_total = inner_case.structure.make_f_ext_dead_tot(
            dv_or(struct_dv.f_ext_dead, f_ext_dead), f_ext_aero_global, i_load_step=None
        )

        f_res = inner_case.structure.make_f_res(
            solve_dofs=None,
            p_d=p_d,
            eps=eps,
            hg=hg,
            f_ext_follower_n=dv_or(struct_dv.f_ext_follower, f_ext_follower),
            f_ext_dead_n=f_dead_total,
            thrust_n=dv.structure.thrust_t
            if dv.structure.thrust_t is not None
            else thrust,
            dynamic=False,
            m_t=m_t,
            c_l=None,
            c_l_lumped=None,
            v=None,
            v_dot=None,
        )[0]

        struct_states = StructureFullStates(
            hg=hg,
            varphi=varphi,
            eps=eps,
            f_elem=f_elem,
            f_res=f_res.reshape(-1, 6),
            v=None,
            v_dot=None,
        )

        aero_states = aero_sol.get_states(i_ts=i_ts)

        return AeroelasticFullStates(structure=struct_states, aero=aero_states), f_res

    def minimal_states_to_full_states(
            self,
            i_ts: int,
            q: AeroelasticMinimalStates,
            dv: AeroelasticDesignVariables,
            dv_full: AeroelasticDesignVariables,
            t: Array | None = None,
    ) -> AeroelasticFullStates:
        r"""
        Build the full states an objective sees from the solved minimal states.

        :param i_ts: Time step index.
        :param q: Minimal states at this step.
        :param dv: Design variables, entries for unrequested gradients set to None.
        :param dv_full: Design variables without omissions.
        :param t: Time at this step, for sampling the flow field when
            ``aero.derive_strip_alpha`` is set. Defaults to ``i_ts * dt``, which is correct for
            a solve started at ``t_init = 0`` and for any time-invariant flow field.
        :return: Full aeroelastic states.
        """
        struct_states = self.structure.minimal_states_to_full_states(
            i_ts=i_ts, q=q.structure, dv=dv.structure, dv_full=dv_full.structure
        )
        aero_states = q.aero
        if self.aero.derive_strip_alpha:
            inner_aero = self.aero.case_from_dv(dv=dv.aero)

            def _cs_at(src: dict[str, Array] | None,
                       fallback: dict[str, Array] | None) -> dict[str, Array]:
                entries = src if src is not None else fallback
                assert entries is not None
                return {
                    k: (v if jnp.ndim(v) == 0 else v[i_ts, ...]) for k, v in entries.items()
                }

            cs_ang_n = _cs_at(dv.aero.cs_ang_t, dv_full.aero.cs_ang_t)
            cs_vel_n = _cs_at(dv.aero.cs_vel_t, dv_full.aero.cs_vel_t)
            t_n = jnp.asarray(i_ts * self.aero.dt) if t is None else jnp.asarray(t)
            hg_n = struct_states.hg
            hg_dot_n = self.structure.case_from_dv(dv.structure).make_hg_dot(
                hg=hg_n, v=q.structure.v.reshape(-1, 6)
            )
            aero_states = AeroFullStates(
                gamma_b=q.aero.gamma_b,
                gamma_w=q.aero.gamma_w,
                gamma_b_dot=q.aero.gamma_b_dot,
                zeta_w=q.aero.zeta_w,
                alpha=inner_aero.strip_alpha_from_states(
                    t_n=t_n,
                    hg_n=hg_n,
                    hg_dot_n=hg_dot_n,
                    gamma_b_n=q.aero.gamma_b,
                    gamma_w_n=q.aero.gamma_w,
                    zeta_w_n=q.aero.zeta_w,
                    cs_ang_n=cs_ang_n,
                    cs_vel_n=cs_vel_n,
                ),
            )
        return AeroelasticFullStates(structure=struct_states, aero=aero_states)

    @jax.jit(static_argnums=(2, 3, 4, 5, 6, 7))
    def static_adjoint(
            self,
            case: AeroelasticCase,
            objective: AeroelasticObjectiveFunction,
            grads_to_compute: AeroelasticGradsToCompute = DEFAULT_GRADS_TO_COMPUTE,
            optional_jacobians: OptionalJacobians | None = DEFAULT_OPTIONAL_JACOBIANS,
            ad_mode: ADMode = "reverse",
            batch_size: int | None = 32,
            solver_settings: AdjointSolverSettings = DEFAULT_ADJOINT_SOLVER_SETTINGS,
    ) -> tuple[AeroelasticDesignVariables, Array]:
        r"""
        Computes the static adjoint of the structure, which is used to compute gradients of the loss with respect to
        the structure's parameters.
        :param case: AeroelasticCase containing the current state of the aeroelastic system.
        :param objective: Objective function that takes the structure and design variables and returns an array
        :param grads_to_compute: Data structure which specifies which gradients to compute. This is used to speed up the
        adjoint solve by only computing the necessary Jacobian blocks.
        :param optional_jacobians: OptionalJacobians object specifying which Jacobians to compute.
        :param ad_mode: Optional use of either forward or reverse adjoint. Reverse mode costs one solve per objective
        component, and forward mode one per design variable. ``dynamic_adjoint`` propagates the sensitivity of its
        initial equilibrium itself, so forward mode is not needed to chain the two.
        :param batch_size: Batch size for computing p_res_p_varphi to reduce memory usage. Unused by the
        matrix-free reverse mode.
        :param solver_settings: Linear-solver settings for reverse mode (matrix-free GMRES vs direct). Forward mode
        always solves directly.
        :return: Gradient of objective function output with respect to design variables, and the adjoint. In reverse
        mode this is the adjoint vector of each objective component, ``(n_f, n_solve_dofs)``, and in forward mode
        ``-d(varphi)/d(x)``, ``(n_solve_dofs, n_x)``.
        """

        if ad_mode not in ("forward", "reverse"):
            raise ValueError("ad_mode must be either 'forward' or 'reverse'")

        jax_print("Computing static adjoint", verbose_level="normal")

        if optional_jacobians is not None:
            self.structure.optional_jacobians = optional_jacobians

        dv = self.get_design_variables(case=case, grads_to_compute=grads_to_compute)
        states = case.get_full_states()

        # find shape of objective function output without evaluating function
        f_properties = jax.eval_shape(lambda: objective(states, dv, None))
        f_shape = f_properties.shape
        j0_shape = f_shape if len(f_shape) > 0 else (1,)
        n_f = f_properties.size

        if case.aero.static_horseshoe is None:
            raise ValueError("static_horseshoe not defined")
        static_horseshoe: bool = case.aero.static_horseshoe

        # function for computing sensitivity of objective to design variables and degrees of freedom
        # to obtain the actual Jacobian we must pull back the identity through it
        vjp_fn = self.compute_p_j0_p_x(
            case=case,
            objective=objective,
            grads_to_compute=grads_to_compute,
            horseshoe=static_horseshoe,
            force_relative_motion=True,
        )

        cot_j0 = jnp.eye(n_f).reshape(n_f, *j0_shape)  # seed for backpropagation
        p_j_p_varphi_raw, p_j_p_x_raw = jax.vmap(vjp_fn)(cot_j0)  # sensitivities

        p_j_p_varphi_flat = p_j_p_varphi_raw.reshape(n_f, -1)  # (n_f, n_dof)
        d_j_d_x = dv.select_from(p_j_p_x_raw, f_shape=(n_f,))

        if ad_mode == "forward":
            solve_dofs = jnp.array(
                get_solve_dofs(
                    n_dof=self.structure.n_dof,
                    prescribed_dofs=case.structure.prescribed_dofs,
                )
            )
            p_res_p_varphi, p_res_p_x_flat = self._static_residual_jacobians(
                case=case,
                grads_to_compute=grads_to_compute,
                optional_jacobians=optional_jacobians,
                batch_size=batch_size,
            )
            # solve for adjoint
            adj = jnp.linalg.solve(
                p_res_p_varphi[jnp.ix_(solve_dofs, solve_dofs)],
                p_res_p_x_flat[solve_dofs, :],
            )
            indirect = dv.unravel_jacobian(-p_j_p_varphi_flat[:, solve_dofs] @ adj)
        else:
            indirect, adj = self._equilibrium_vjp(
                case=case,
                dv=dv,
                seed_varphi=p_j_p_varphi_flat,
                horseshoe=static_horseshoe,
                solver_settings=solver_settings,
                batch_size=batch_size,
            )
        d_j_d_x += indirect

        return d_j_d_x.with_f_shape(f_shape), adj

    def _equilibrium_vjp(
            self,
            case: AeroelasticCase,
            dv: AeroelasticDesignVariables,
            seed_varphi: Array,
            horseshoe: bool | None = None,
            solver_settings: AdjointSolverSettings = DEFAULT_ADJOINT_SOLVER_SETTINGS,
            batch_size: int | None = 32,
            trim: TrimCondition | None = None,
            seed_y: Array | None = None,
    ) -> tuple[AeroelasticDesignVariables, Array]:
        r"""
        Reverse-mode contraction ``seed_varphi @ d(varphi)/d(x)`` through a static equilibrium, without materialising
        the sensitivity. If the equilibrium is a trim, its unknowns ``y`` vary with the design variables, and
        ``seed_y @ d(y)/d(x)`` is added. Costs one linear solve per seed and per zero-force degree of freedom.
        :param case: Converged static case.
        :param dv: Design variables, which must include the trim unknowns if ``trim`` is given.
        :param seed_varphi: Cotangent of the equilibrium deformation, ``(n_f, n_dof)``.
        :param horseshoe: Whether the equilibrium used a horseshoe wake. Defaults to that of ``case``.
        :param solver_settings: Linear-solver settings.
        :param batch_size: Batch size for assembling the Jacobian in the direct solve.
        :param trim: Trim definition, if the equilibrium is trimmed.
        :param seed_y: Cotangent of the trim unknowns at fixed deformation, ``(n_f, n_y)``.
        :return: Contracted design gradient with ``n_f`` leading rows, and the adjoint of each seed,
        ``(n_f, n_solve_dofs)``.
        """
        n_f, n_dof = seed_varphi.shape
        solve_dofs = get_solve_dofs(
            n_dof=n_dof,
            prescribed_dofs=case.structure.prescribed_dofs
            if trim is None
            else trim.prescribed_dofs,
        )
        solve_dofs_arr = jnp.array(solve_dofs)
        varphi = case.structure.varphi

        _, vjp_res = jax.vjp(
            self._static_residual_fn(case=case, horseshoe=horseshoe), varphi.ravel(), dv
        )

        # adjoints of the objectives and of the clamp forces share one solve
        seeds = seed_varphi
        if trim is not None:
            e_clamp = jnp.eye(n_dof)[jnp.array(trim.zero_force_dofs)]  # (n_clamp, n_dof)
            p_clamp_p_varphi = jax.vmap(lambda cot: vjp_res(cot)[0])(e_clamp)
            seeds = jnp.concatenate((seeds, p_clamp_p_varphi))

        adj = self._static_adjoint_solve(
            matvec_full=lambda x: vjp_res(x)[0],
            rhs=seeds[:, solve_dofs_arr],
            varphi=varphi,
            solve_dofs=solve_dofs_arr,
            n_u_full=n_dof,
            batch_size=batch_size,
            solver_settings=replace(
                solver_settings,
                matrix_free=solver_settings.matrix_free
                            and (
                                    solver_settings.preconditioner is not None
                                    or self._has_clamped_node(solve_dofs)
                            ),
            ),
            struct_residual_fn=self._static_struct_residual_fn(case=case, dv=dv),
        )
        adj_full = (
            jnp.zeros((adj.shape[0], n_dof), dtype=adj.dtype)
            .at[:, solve_dofs_arr]
            .set(adj)
        )
        cot = -adj_full[:n_f]

        if trim is not None:
            assert seed_y is not None
            adj_clamp = e_clamp - adj_full[n_f:]  # adj_clamp @ p_res_p_x = d(f_clamp)/d(x)

            # implicit function theorem on the clamp forces, for the multiplier of the trim condition
            _, d_y_raw = jax.vmap(vjp_res)(jnp.concatenate((cot, adj_clamp)))
            d_y = self._contract_trim_unknowns(d_y_raw, trim, n_f=adj_full.shape[0])
            mu = (seed_y + d_y[:n_f]) @ jnp.linalg.pinv(d_y[n_f:])  # (n_f, n_clamp)
            cot -= mu @ adj_clamp

        _, grad_raw = jax.vmap(vjp_res)(cot)
        return dv.select_from(grad_raw, f_shape=(n_f,)), adj[:n_f]

    @staticmethod
    def _static_adjoint_solve(
            matvec_full: Callable[[Array], Array],
            rhs: Array,
            varphi: Array,
            solve_dofs: Array,
            n_u_full: int,
            batch_size: int | None,
            solver_settings: AdjointSolverSettings,
            struct_residual_fn: Callable[[Array], Array] | None,
    ) -> Array:
        r"""
        Solve the transposed static system on the free degrees of freedom for each row of ``rhs``.
        :param matvec_full: Product of the transposed residual Jacobian with a vector, over all degrees of freedom.
        :param rhs: Right-hand sides, ``(n_seed, n_solve_dofs)``.
        :param varphi: Minimal structural states at which the residual is linearised.
        :param solve_dofs: Array of free degrees of freedom.
        :param n_u_full: Total number of structural degrees of freedom.
        :param batch_size: Batch size for assembling the Jacobian in the direct solve.
        :param solver_settings: Linear-solver settings (matrix-free GMRES vs direct).
        :param struct_residual_fn: Static residual with the aerodynamic forcing frozen, whose Jacobian
        preconditions the matrix-free solve. If None, no default preconditioner is available.
        :return: Solutions, ``(n_seed, n_solve_dofs)``.
        """
        if not solver_settings.matrix_free:
            p_res_p_varphi = jax.lax.map(
                matvec_full, jnp.eye(n_u_full), batch_size=batch_size
            )
            return jnp.linalg.solve(
                p_res_p_varphi[jnp.ix_(solve_dofs, solve_dofs)].T, rhs.T
            ).T

        apply_precond: Callable[[Array], Array] | None = None
        if solver_settings.preconditioner is not None:
            apply_precond = solver_settings.preconditioner
        elif solver_settings.gmres_precond and struct_residual_fn is not None:
            _, vjp_struct = jax.vjp(struct_residual_fn, varphi.ravel())
            p_struct_res_p_varphi = jax.vmap(lambda cot: vjp_struct(cot)[0])(
                jnp.eye(n_u_full)
            )
            struct_lu = jax.scipy.linalg.lu_factor(
                p_struct_res_p_varphi[jnp.ix_(solve_dofs, solve_dofs)]
            )
            apply_precond = partial(jax.scipy.linalg.lu_solve, struct_lu, trans=1)

        def _matvec(x: Array) -> Array:
            x_full = (
                jnp.zeros(n_u_full, dtype=x.dtype)
                .at[solve_dofs]
                .set(x, unique_indices=True)
            )
            return matvec_full(x_full)[solve_dofs]

        return CoupledAeroelastic._static_adjoint_gmres(
            matvec=_matvec,
            rhs=rhs,
            apply_precond=apply_precond,
            solver_settings=solver_settings,
        )

    @staticmethod
    def _static_adjoint_gmres(
            matvec: Callable[[Array], Array],
            rhs: Array,
            apply_precond: Callable[[Array], Array] | None,
            solver_settings: AdjointSolverSettings,
    ) -> Array:
        r"""
        Solve the transposed static system for each row of ``rhs`` with left-preconditioned GMRES.
        :param matvec: Product of the transposed residual Jacobian with a vector, ``(n_solve_dofs, )``.
        :param rhs: Right-hand sides, ``(n_seed, n_solve_dofs)``.
        :param apply_precond: Approximate inverse of ``matvec``, or None.
        :param solver_settings: GMRES settings.
        :return: Solutions, ``(n_seed, n_solve_dofs)``.
        """
        precond = apply_precond if apply_precond is not None else lambda x: x

        def _precond_matvec(x: Array) -> Array:
            return precond(matvec(x))

        def _solve_row(b_row: Array) -> tuple[Array, Array]:
            # preconditioning is applied here rather than through M, as jax tests the preconditioned residual
            # against a tolerance scaled by the unpreconditioned right-hand side
            b = precond(b_row)
            b_norm = jnp.linalg.norm(b)
            scale = jnp.where(b_norm == 0.0, 1.0, b_norm)
            b /= scale
            x, _ = jax.scipy.sparse.linalg.gmres(
                _precond_matvec,
                b,
                tol=STATIC_GMRES_TOL,
                atol=STATIC_GMRES_TOL,
                restart=solver_settings.gmres_restart,
                maxiter=50,
                solve_method=solver_settings.gmres_mode,
            )
            return x * scale, jnp.linalg.norm(b - _precond_matvec(x))

        x, res_norm = jax.vmap(_solve_row)(rhs)

        # jax does not report stagnation, only NaNs
        jax.lax.cond(
            jnp.all(res_norm < 1e2 * STATIC_GMRES_TOL),
            lambda _: None,
            lambda r: warn(
                "Static adjoint GMRES did not converge, relative residual {r}", r=r
            ),
            jnp.max(res_norm),
        )
        return x

    def _static_struct_residual_fn(
            self, case: AeroelasticCase, dv: AeroelasticDesignVariables
    ) -> Callable[[Array], Array]:
        r"""
        Build the static residual as a function of ``varphi`` alone, with the aerodynamic forcing frozen at ``case``.
        :param case: AeroelasticCase holding the state the forcing is taken from.
        :param dv: Design variables the coupled residual is linearised at.
        :return: Residual function taking the ravelled deformation.
        """
        struct_case = case.structure
        assert struct_case.f_ext_aero is not None
        rmat = struct_case.hg[:, :3, :3]
        f_dead = transform_nodal_vect(struct_case.f_ext_aero, rmat)
        if dv.structure.f_ext_dead is not None:
            f_dead += dv.structure.f_ext_dead
        elif struct_case.f_ext_dead is not None:
            f_dead += transform_nodal_vect(struct_case.f_ext_dead, rmat)

        struct_dv = StructureDesignVariables(
            x0=None,
            orientation_euler=None,
            k_cs=None,
            m_cs=None,
            m_lumped=None,
            f_ext_follower=None,
            f_ext_dead=f_dead,
            thrust_t=None,
            f_shape=(),
        )

        def _residual(varphi_vec: Array) -> Array:
            return self.structure._structural_states_res_from_dv_varphi(
                dv=struct_dv,
                varphi=varphi_vec.reshape(-1, 6),
                thrust=struct_case.thrust,
            ).f_res.ravel()

        return _residual

    def _static_residual_fn(
            self,
            case: AeroelasticCase,
            horseshoe: bool | None = None,
    ) -> Callable[[Array, AeroelasticDesignVariables], Array]:
        r"""
        Build the static aeroelastic residual as a function of ``(varphi, dv)``, linearised about ``case``.
        :param case: AeroelasticCase holding the state the residual is evaluated at.
        :param horseshoe: Wake type to evaluate the residual with. Defaults to ``case``'s own static wake type.
        :return: Residual function taking the ravelled deformation and design variables.
        """
        use_horseshoe = (
            case.aero.static_horseshoe if horseshoe is None else horseshoe
        )
        if use_horseshoe is None:
            raise ValueError("static_horseshoe not defined")

        struct_dv_full = self.get_design_variables(
            case=case, grads_to_compute=None
        ).structure

        def _residual(varphi_vec: Array, dv_: AeroelasticDesignVariables) -> Array:
            return self.aeroelastic_states_res_from_dv_varphi(
                dv=dv_,
                varphi=varphi_vec.reshape(self.structure.n_nodes, 6),
                thrust=case.structure.thrust,
                t=case.aero.t,
                i_ts=0,
                use_horseshoe=use_horseshoe,
                force_relative_motion=True,
                f_ext_dead=struct_dv_full.f_ext_dead,
                f_ext_follower=struct_dv_full.f_ext_follower,
            )[1]

        return _residual

    @jax.jit(static_argnums=(2, 3, 4))
    def _static_residual_jacobians(
            self,
            case: AeroelasticCase,
            grads_to_compute: AeroelasticGradsToCompute = DEFAULT_GRADS_TO_COMPUTE,
            optional_jacobians: OptionalJacobians | None = DEFAULT_OPTIONAL_JACOBIANS,
            batch_size: int | None = 32,
    ) -> tuple[Array, Array]:
        r"""
        Assemble both Jacobians of the static aeroelastic residual at ``case`` from a single joint VJP,
        so that several sensitivities linearised about the same equilibrium share one assembly.
        :param case: Converged static ``AeroelasticCase``.
        :param grads_to_compute: Design variables to assemble ``p_res_p_x`` for.
        :param optional_jacobians: OptionalJacobians object specifying which Jacobians to compute. Pass None
        to leave the structure's current setting untouched.
        :param batch_size: Batch size for the row-wise VJP, to reduce peak memory usage.
        :return: ``(p_res_p_varphi, p_res_p_x)``, shapes ``(n_dof, n_dof)`` and ``(n_dof, n_x)``.
        """
        if optional_jacobians is not None:
            self.structure.optional_jacobians = optional_jacobians

        dv = self.get_design_variables(case=case, grads_to_compute=grads_to_compute)
        n_x = dv.structure.n_x + dv.aero.n_x
        n_u_full = self.structure.n_dof

        # single joint VJP shared between p_res_p_varphi and p_res_p_x
        _, vjp_res_both = jax.vjp(
            self._static_residual_fn(case=case), case.structure.varphi.ravel(), dv
        )
        p_res_p_varphi, p_res_p_x = jax.lax.map(
            vjp_res_both,
            jnp.eye(n_u_full),
            batch_size=batch_size,
        )
        return p_res_p_varphi, p_res_p_x.ravel_jacobian(
            f_size=n_u_full, x_size=n_x
        )

    def compute_p_j0_p_x(
            self,
            case: AeroelasticCase,
            objective: AeroelasticObjectiveFunction,
            grads_to_compute: AeroelasticGradsToCompute | None,
            horseshoe: bool = False,
            include_q0: bool = False,
            release_velocity: bool = False,
            force_relative_motion: bool = False,
    ) -> Callable[
        ...,
        tuple[Array, AeroelasticDesignVariables],
    ]:
        r"""
        Build the VJP of the initial-timestep objective for perturbations in the design variables, and optionally the
        initial states.
        :param case: AeroelasticCase solution for the initial timestep.
        :param objective: Objective function which takes the system full states, design variables and timestep index.
        :param grads_to_compute: Grads to compute when computing design gradient.
        :param horseshoe: Flag for using horseshoe wake.
        :param include_q0: If True, the returned VJP also propagates a cotangent through ``q0``.
        :param release_velocity: Set this if ``case`` was produced by releasing a clamped trim via
        ``initialise_dynamic``. When True, the internal re-solve uses ``relative_motion=True``, and captures the
        sensitivity of initial velocity with respect to design variables.
        :param force_relative_motion: Force the internal re-solve's ``relative_motion=True`` without assuming a
        non-zero release velocity. Set this when ``case`` is a static/clamped case that might be evaluated after
        ``self.aero.flowfield`` has already been mutated to ``relative_motion=False``.
        :return: VJP for cotangents of the design variables, and optionally the initial states.
        """

        # design variables with variables that we don't require gradients omitted to speed up computations.
        dv = self.get_design_variables(case=case, grads_to_compute=grads_to_compute)

        # design variables with no omissions
        dv_full = self.get_design_variables(case=case, grads_to_compute=None)

        varphi = case.structure.varphi
        n_dof = self.structure.n_dof

        @jax.checkpoint
        def objective_from_varphi(
                varphi_: Array,
                dv_: AeroelasticDesignVariables,
        ) -> Array | tuple[Array, Array]:
            inner_case = self.case_from_dv(dv=dv_)
            if release_velocity or force_relative_motion:
                inner_case.aero.flowfield.relative_motion = True

            assert (
                    dv_full.aero.cs_ang_t is not None and dv_full.aero.cs_vel_t is not None
            )

            cs_ang_n = {
                k: jnp.atleast_1d(v)[0]
                for k, v in (
                    dv_.aero.cs_ang_t
                    if dv_.aero.cs_ang_t is not None
                    else dv_full.aero.cs_ang_t
                ).items()
            }

            # solve aero problem
            hg = inner_case.structure.compute_hg_from_varphi(varphi=varphi_)
            _, _, gamma_b, gamma_w, _, _, zeta_w, _, f_steady, _, _, _, _, _ = (
                inner_case.aero.base_solve(
                    q_nm1=None,
                    t_n=case.aero.t,
                    hg_n=hg,
                    hg_nm1=None,
                    hg_dot_n=None,
                    static=True,
                    horseshoe=horseshoe,
                    cs_ang_n=cs_ang_n,
                    cs_ang_nm1=None,
                    cs_vel_n={
                        k: jnp.atleast_1d(v)[0]
                        for k, v in (
                            dv_.aero.cs_vel_t
                            if dv_.aero.cs_vel_t is not None
                            else dv_full.aero.cs_vel_t
                        ).items()
                    },
                )
            )

            f_aero_beam_global = project_forcing_to_beam(
                f_total=f_steady,
                rmat=hg[:, :3, :3],
                dof_mapping=inner_case.aero.dof_mapping,
                zeta_b0=inner_case.aero.deflected_zeta_b0(cs_ang_n),
                mirror_edge_low=inner_case.aero.mirror_edge_low,
                mirror_edge_high=inner_case.aero.mirror_edge_high,
                beam_m=inner_case.aero.beam_m,
            )

            f_aero_beam_local = transform_nodal_vect(
                vect=f_aero_beam_global, rmat=jnp.transpose(hg[:, :3, :3], (0, 2, 1))
            )

            if horseshoe:
                zeta_w = inner_case.aero.initialise_wake(zeta_w)
                gamma_w = ArrayList(
                    [
                        jnp.broadcast_to(g, (gd.m_star, *g.shape[1:]))
                        for g, gd in zip(gamma_w, inner_case.aero.grid_disc)
                    ]
                )

            q_aero = AeroFullStates(
                gamma_b=gamma_b,
                gamma_w=gamma_w,
                zeta_w=zeta_w,
                gamma_b_dot=ArrayList.zeros_like(gamma_b),
            )

            # assume initial velocities and accelerations are zero, unless this case was released
            # from a clamped trim via `initialise_dynamic`
            v0 = (
                jnp.zeros_like(varphi_)
                .at[:, :3]
                .set(
                    jnp.einsum(
                        "ijk,j->ik", hg[:, :3, :3], -inner_case.aero.flowfield.u_inf
                    )
                )
                if release_velocity
                else jnp.zeros_like(varphi_)
            )
            q_structure = StructureMinimalStates(
                varphi=varphi_,
                v=v0,
                v_dot=jnp.zeros_like(varphi_),
                a=jnp.zeros_like(varphi_),
                f_ext_aero=f_aero_beam_local,
            )

            q0 = AeroelasticMinimalStates(structure=q_structure, aero=q_aero).ravel()
            q0_full = self.minimal_states_to_full_states(
                i_ts=0,
                q=AeroelasticMinimalStates.from_vector(
                    vect=q0,
                    n_dof=n_dof,
                    aero_shapes=q_aero.shapes(),
                ),
                dv=dv_,
                dv_full=dv_full,
            )
            j0 = jnp.atleast_1d(objective(q0_full, dv_, 0))
            if include_q0:
                return j0, q0
            return j0

        _, vjp_fn = jax.vjp(objective_from_varphi, varphi, dv)
        return vjp_fn

    def _has_clamped_node(self, solve_dofs: Collection[int]) -> bool:
        r"""
        Whether the structural tangent on ``solve_dofs`` is guaranteed non-singular, which its use as a preconditioner
        requires. This needs all rigid body motion constrained.
        """
        return not self.structure.multibody_constraints and any(
            set(range(6 * i, 6 * i + 6)).isdisjoint(solve_dofs)
            for i in range(self.structure.n_nodes)
        )

    @staticmethod
    def _contract_trim_unknowns(
            grad: AeroelasticDesignVariables, trim: TrimCondition, n_f: int
    ) -> Array:
        r"""
        Gradient with respect to each trim unknown, where every member of a trim group shares that group's single
        unknown, and time histories shift uniformly.
        :param grad: Design gradient with ``n_f`` leading rows.
        :param trim: Trim definition.
        :param n_f: Number of rows.
        :return: ``(n_f, n_y)``.
        """
        cs, thrust = grad.aero.cs_ang_t, grad.structure.thrust_t
        orientation = grad.structure.orientation_euler
        assert cs is not None and thrust is not None and orientation is not None
        columns = [
            sum(entries[k].reshape(n_f, -1).sum(axis=1) for k in group)
            for entries, groups in ((cs, trim.trim_cs), (thrust, trim.thrust_nodes))
            for group in groups
        ]
        columns += [
            orientation.reshape(n_f, 3)[:, ORIENTATION_DICT[k]]
            for k in trim.trim_orientation
        ]
        return jnp.stack(columns, axis=1)

    @staticmethod
    def _pad_initial_timestep_contribution(
            contrib: AeroelasticDesignVariables, n_tstep: int
    ) -> AeroelasticDesignVariables:
        r"""
        The initial-timestep contribution is differentiated through a single (``i_ts=0``) static snapshot
        (``case[0].to_static()``), so the thrust and external force gradients come back without a time axis. This
        places them at the first entry of an ``(n_j, n_tstep, ...)`` history.
        """

        def _pad(v: Array) -> Array:
            return jnp.zeros((v.size, n_tstep), dtype=v.dtype).at[:, 0].set(v.ravel())

        if contrib.structure.thrust_t is not None:
            contrib.structure.thrust_t = {
                k: _pad(v) for k, v in contrib.structure.thrust_t.items()
            }

        for name in ("f_ext_dead", "f_ext_follower"):
            v = getattr(contrib.structure, name)  # (n_j, n_nodes, 6)
            if v is not None:
                v_t = jnp.zeros((v.shape[0], n_tstep, *v.shape[1:]), dtype=v.dtype)
                setattr(contrib.structure, name, v_t.at[:, 0].set(v))

        def _zero(v: Array) -> Array:
            return jnp.zeros(v.shape[:-1] + (n_tstep,), dtype=v.dtype)

        if contrib.aero.cs_ang_t is not None:
            contrib.aero.cs_ang_t = {
                k: _zero(v) for k, v in contrib.aero.cs_ang_t.items()
            }
        if contrib.aero.cs_vel_t is not None:
            contrib.aero.cs_vel_t = {
                k: _zero(v) for k, v in contrib.aero.cs_vel_t.items()
            }
        return contrib

    def timestep_residual(
            self,
            i_ts: int | Array,
            t: Array,
            q_nm1: AeroelasticMinimalStates,
            q_n: AeroelasticMinimalStates,
            dv_: AeroelasticDesignVariables,
            dv_full: AeroelasticDesignVariables,
            thrust_t: dict[str, Array],
            solve_dofs: tuple[int, ...],
            approx_grads: bool,
    ) -> Array:
        r"""
        Compute the coupled aeroelastic residual vector. This is used for the matrix-free time domain case by applying
        VJP to this function.
        :param i_ts: Time step index.
        :param t: Time at step n.
        :param q_nm1: Minimal states at step n-1.
        :param q_n: Minimal states at step n.
        :param dv_: Aeroelastic design variables (may have some fields omitted).
        :param dv_full: Aeroelastic design variables without omissions.
        :param thrust_t: Thrust time history, {key: [n_tstep]}.
        :param solve_dofs: Structural degrees of freedom which are solved for.
        :param approx_grads: If True, remove some gradient terms which are generally small.
        :return: Coupled residual ``(n_adj_dof, )``.
        """
        assert (
                q_n.structure.f_ext_aero is not None
                and q_nm1.structure.f_ext_aero is not None
        )

        struct_res = self.structure.timestep_residual(
            i_ts=i_ts,
            q_nm1=q_nm1.structure,
            q_n=q_n.structure,
            dv_=dv_.structure,
            thrust_t=thrust_t,
            solve_dofs=solve_dofs,
            approx_grads=approx_grads,
            f_ext_dead_full=dv_full.structure.f_ext_dead,
            f_ext_follower_full=dv_full.structure.f_ext_follower,
        )

        # Rematerialise the aero pass to reduce memory usage
        @jax.checkpoint
        def _aero_forward(
                varphi_nm1_: Array,
                varphi_n_: Array,
                v_n_: Array,
                t_n_: Array,
                q_nm1_aero_: AeroFullStates,
                q_n_aero_: AeroFullStates,
                dv__: AeroelasticDesignVariables,
                dv_full_: AeroelasticDesignVariables,
                f_aero_beam_n_: Array,
        ) -> Array:
            return self.aero.timestep_residual(
                i_ts=i_ts,
                varphi_nm1=varphi_nm1_,
                varphi_n=varphi_n_,
                v_n=v_n_,
                t_n=t_n_,
                q_n=q_n_aero_,
                q_nm1=q_nm1_aero_,
                dv=dv__,
                dv_full=dv_full_,
                f_aero_beam_n=f_aero_beam_n_,
                struct_obj=self.structure,
                approx_grads=approx_grads,
            )

        # evaluate checkpointed function
        aero_res = _aero_forward(
            varphi_nm1_=q_nm1.structure.varphi,
            varphi_n_=q_n.structure.varphi,
            v_n_=q_n.structure.v,
            t_n_=t,
            q_nm1_aero_=q_nm1.aero,
            q_n_aero_=q_n.aero,
            dv__=dv_,
            dv_full_=dv_full,
            f_aero_beam_n_=q_n.structure.f_ext_aero,
        )

        # remove forces from degrees of freedom which are not solved for
        n_aero_states: int = q_n.aero.n_states
        solve_dofs_arr = jnp.array(solve_dofs)
        aero_res_solve = jnp.concatenate(
            (aero_res[:n_aero_states], aero_res[n_aero_states:][solve_dofs_arr])
        )

        return jnp.concatenate((struct_res, aero_res_solve))

    def evaluate_dynamic_objective(
            self, case: AeroelasticCase, objective: AeroelasticObjectiveFunction
    ) -> Array:
        r"""
        Evaluate the dynamic objective for a given case.
        :param case: Dynamic aeroelastic case object.
        :param objective: Objective function to be evaluated.
        :return: Value of subobjective at every time step, [n_tstep].
        """
        n_tstep = case.structure.n_tstep

        dv = self.get_design_variables(case=case, grads_to_compute=None)

        return jax.vmap(
            lambda i_ts: jnp.atleast_1d(
                objective(case.get_full_states(i_ts=i_ts), dv, i_ts)
            )
        )(jnp.arange(n_tstep)).reshape(n_tstep, -1)

    def dynamic_adjoint(
            self,
            case: AeroelasticCase,
            objective: AeroelasticObjectiveFunction,
            grads_to_compute: AeroelasticGradsToCompute | None = DEFAULT_GRADS_TO_COMPUTE,
            p_varphi_p_x: Array | None = None,
            save_adjoint: bool = False,
            approx_grads: bool = False,
            i_ts_adjoint_range: tuple[int | None, int | None] = (None, None),
            release_velocity: bool | None = None,
            solver_settings: AdjointSolverSettings = DEFAULT_ADJOINT_SOLVER_SETTINGS,
            initial_trim: TrimCondition | None = None,
    ) -> tuple[AeroelasticDesignVariables, Array, Array | None]:
        r"""
        Compute the adjoint of a coupled dynamic aeroelastic system.
        :param case: Dynamic aeroelastic case
        :param objective: Objective function that takes the system full states, design variables and timestep index,
        and returns an array.

        :param grads_to_compute: Specify which design variables for which to compute gradients for. If None, all
        available gradients are computed. The time step ``dt`` is not supported.
        :param p_varphi_p_x: Optional override for the gradient of initial deformation with respect to design
        variables, shape ``(n_solve_dofs, n_x)``. When ``None`` (recommended), its contribution is obtained
        by a reverse-mode adjoint contraction through the static residual. This assumes the initial equilibrium was
        solved with the same prescribed dofs as ``case``; for a released trim, pass ``initial_trim`` instead.
        :param save_adjoint: Whether to save the adjoint of the dynamic aeroelastic system.
        :param release_velocity: Set this if ``case`` was produced by releasing a clamped trim via
        ``initialise_dynamic`` (free-flying initial condition derived from a clamped static solve).
        :param approx_grads: If True, drop some usually small terms in the structural Jacobians and in the dependence
        of the aerodynamic forces on the grid, to reduce cost.
        :param i_ts_adjoint_range: Optional ``(start, end)`` window of time steps for which to compute the adjoint.
         ``start`` defaults to the first step (``1``) when ``None``; when ``start > 1`` the initial-state gradient
         contribution is automatically skipped. ``end``, when ``None`` (the default), is auto-detected as the last
         time step at which ``objective`` has a non-zero gradient with respect to either the system states or the
         design variables.
        :param solver_settings: Linear-solver settings for the adjoint sweep (matrix-free vs direct, GMRES
        options, preconditioner). See :class:`~flapjax.utils.data_structures.AdjointSolverSettings`.
        :param initial_trim: Definition of the trim ``case`` was released from, with the arguments passed to
        :meth:`trim`. The gradient then includes the shift of the trim with the design variables, both through the
        initial state and through the trimmed orientation, thrust and control surface angles acting during the
        response. Any thrust or control surface time histories are taken to be offsets from the trimmed values.
        ``self`` must hold the trimmed values, as the aircraft returned by :meth:`trim` does.
        :return: Gradient of sum of objective across timesteps with respect to design variables, objective at each time
        step, and optional adjoint states.
        """
        if grads_to_compute is not None and grads_to_compute.aero.dt:
            raise NotImplementedError(
                "dynamic_adjoint does not support gradients with respect to dt"
            )

        if initial_trim is not None:
            if initial_trim.trim_hinges:
                raise NotImplementedError("initial_trim does not support trim_hinges")
            if not initial_trim.n_unknowns:
                raise ValueError("initial_trim requires at least one trim unknown")
            if p_varphi_p_x is not None:
                raise ValueError("Only one of p_varphi_p_x and initial_trim can be passed")
            if i_ts_adjoint_range[0] not in (None, 1):
                raise ValueError("initial_trim requires the adjoint to start from the first time step")
            if not solver_settings.include_initial_state_grad:
                raise ValueError("initial_trim requires include_initial_state_grad=True")

        dv_detect = self.get_design_variables(case=case, grads_to_compute=grads_to_compute)
        i_ts_start_adj, i_ts_end_adj = resolve_adjoint_i_ts_range(
            n_tstep=case.structure.n_tstep,
            i_ts_adjoint_range=i_ts_adjoint_range,
            get_full_states=lambda i_ts: case.get_full_states(i_ts=i_ts),
            objective=objective,
            dv=dv_detect,
        )

        args = (
            case,
            objective,
            grads_to_compute,
            p_varphi_p_x,
            save_adjoint,
            approx_grads,
            (i_ts_start_adj, i_ts_end_adj),
            release_velocity,
            solver_settings,
            initial_trim,
        )
        AdjointStatus.print_header(matrix_free=solver_settings.matrix_free)

        if not isinstance(i_ts_end_adj, int):
            # auto-detected end is traced, so it cannot be held static; the enclosing trace already covers this call
            out = pytree_clone(self)._dynamic_adjoint_impl(*args)
        else:
            out = self._dynamic_adjoint_jit(*args)

        AdjointStatus.print_line()
        return out

    @jax.jit(static_argnums=(2, 3, 5, 6, 7, 8, 9, 10))
    def _dynamic_adjoint_jit(
            self,
            case: AeroelasticCase,
            objective: AeroelasticObjectiveFunction,
            grads_to_compute: AeroelasticGradsToCompute | None,
            p_varphi_p_x: Array | None,
            save_adjoint: bool,
            approx_grads: bool,
            i_ts_adjoint_range: tuple[int, int],
            release_velocity: bool | None,
            solver_settings: AdjointSolverSettings,
            initial_trim: TrimCondition | None,
    ) -> tuple[AeroelasticDesignVariables, Array, Array | None]:
        r"""
        Jitted entry to :meth:`_dynamic_adjoint_impl`, used when ``i_ts_adjoint_range`` is concrete so that it can be
        held static.

        The receiver is cloned because ``self`` is a static argument, i.e. the caller's own object: the integrator
        that :meth:`_dynamic_adjoint_impl` installs derives its terms inside this trace, and those tracers would
        otherwise strand on it and poison the next trace that touches it.
        """
        return pytree_clone(self)._dynamic_adjoint_impl(
            case=case,
            objective=objective,
            grads_to_compute=grads_to_compute,
            p_varphi_p_x=p_varphi_p_x,
            save_adjoint=save_adjoint,
            approx_grads=approx_grads,
            i_ts_adjoint_range=i_ts_adjoint_range,
            release_velocity=release_velocity,
            solver_settings=solver_settings,
            initial_trim=initial_trim,
        )

    def _dynamic_adjoint_impl(
            self,
            case: AeroelasticCase,
            objective: AeroelasticObjectiveFunction,
            grads_to_compute: AeroelasticGradsToCompute | None,
            p_varphi_p_x: Array | None,
            save_adjoint: bool,
            approx_grads: bool,
            i_ts_adjoint_range: tuple[int, int | Array],
            release_velocity: bool | None,
            solver_settings: AdjointSolverSettings,
            initial_trim: TrimCondition | None,
    ) -> tuple[AeroelasticDesignVariables, Array, Array | None]:
        r"""
        Core of ``dynamic_adjoint``. ``i_ts_adjoint_range`` must already be resolved by ``dynamic_adjoint``; its end
        may be traced, in which case the adjoint sweep runs with a dynamic trip count.
        """

        self.structure.time_integrator = TimeIntegrator(
            spectral_radius=self.structure.spectral_radius, dt=self.aero.dt
        )

        case = deepcopy(case)
        p_varphi_p_x = deepcopy(p_varphi_p_x)

        release_velocity = (
            case.released_from_relative_motion
            if release_velocity is None
            else release_velocity
        )

        solve_dofs: tuple[int, ...] = get_solve_dofs(
            n_dof=self.structure.n_dof,
            prescribed_dofs=case.structure.prescribed_dofs,
        )
        solve_dofs_arr: Array = jnp.array(solve_dofs)
        n_solve = len(solve_dofs)
        n_dof: int = self.structure.n_dof

        n_tstep = case.structure.n_tstep

        dv_requested = self.get_design_variables(
            case=case, grads_to_compute=grads_to_compute
        )
        if initial_trim is not None and grads_to_compute is not None:
            grads_to_compute = self._trim_ift_grads(grads_to_compute)

        dv = self.get_design_variables(case=case, grads_to_compute=grads_to_compute)
        dv_full = self.get_design_variables(case=case, grads_to_compute=None)

        assert case.aero.static_horseshoe is not None
        static_horseshoe: bool = case.aero.static_horseshoe

        full_states_init = case.get_full_states(i_ts=0)
        minimal_states_init = case.get_minimal_states(i_ts=0)
        n_aero_states: int = minimal_states_init.aero.n_states

        j_properties = jax.eval_shape(
            lambda: jnp.atleast_1d(objective(full_states_init, dv, 0))
        )
        j_shape = j_properties.shape
        n_j = j_properties.size

        j_eval = jax.vmap(
            lambda i_ts: jnp.atleast_1d(
                objective(case.get_full_states(i_ts=i_ts), dv, i_ts)
            )
        )(jnp.arange(n_tstep)).reshape(n_tstep, n_j)

        i_ts_start_adj_, i_ts_end_adj_ = i_ts_adjoint_range
        n_adj_iters = i_ts_end_adj_ - i_ts_start_adj_ + 1

        @jax.jit
        def objective_jacobians(
                i_ts: int, q_n: AeroelasticMinimalStates
        ) -> tuple[Array, AeroelasticDesignVariables]:
            p_j_n_p_q_n, p_j_n_p_x = jax.jacrev(
                lambda q_free, dv__: jnp.atleast_1d(
                    objective(
                        self.minimal_states_to_full_states(
                            i_ts=i_ts,
                            q=AeroelasticMinimalStates.from_vector(
                                vect=q_n.ravel().at[free_state_ix].set(q_free),
                                n_dof=self.structure.n_dof,
                                aero_shapes=minimal_states_init.aero.shapes(),
                            ),
                            dv=dv__,
                            dv_full=dv_full,
                        ),
                        dv__,
                        i_ts,
                    )
                ),
                argnums=(0, 1),
                allow_int=True,
            )(q_n.ravel()[free_state_ix], dv)
            return p_j_n_p_q_n, p_j_n_p_x

        assert dv_full.aero.cs_ang_t is not None and dv_full.aero.cs_vel_t is not None

        dv_grad_init = dv.zeros_like(f_shape=j_shape)
        dv_grad_init.aero.dt = None  # not differentiable through the time integration

        free_state_ix: Array = jnp.concatenate(
            [solve_dofs_arr + i * n_dof for i in range(4)]
            + [jnp.arange(5 * n_dof, 5 * n_dof + n_aero_states)]
            + [jnp.arange(4 * n_dof, 5 * n_dof)]
        )
        # aerodynamic forces are kept at all dofs, as those which are prescribed contribute to the reactions
        n_adj_dof = 4 * n_solve + n_aero_states + n_dof
        f_aero_ix = n_aero_states + solve_dofs_arr  # solved forces within the aero states

        adj_full_init: Array | None = (
            jnp.zeros((case.structure.n_tstep + 1, n_j, n_adj_dof))
            if save_adjoint
            else None
        )

        def schur_body(
                rev_i_ts_: int,
                carry: tuple[AeroelasticDesignVariables, Array, Array, Array],
        ) -> tuple[AeroelasticDesignVariables, Array, Array, Array]:
            d_j_d_x_, adj_np1, adj_t_p_r_np1_p_q_n, adj_full_ = carry

            i_ts = i_ts_end_adj_ - rev_i_ts_
            i_ts_nm1 = jnp.maximum(i_ts - 1, 0)
            q_nm1 = case.get_minimal_states(i_ts=i_ts_nm1)
            q_n = case.get_minimal_states(i_ts=i_ts)
            t_n = case.structure.t[i_ts]

            assert (
                    q_n.structure.f_ext_aero is not None
                    and q_nm1.structure.f_ext_aero is not None
            )

            p_j_n_p_q_n, p_j_n_p_x = objective_jacobians(i_ts=i_ts, q_n=q_n)

            # structural residual, VJP for previous timestep unknowns (q_nm1) and design variables (dv)
            def _struct_res(
                    q_nm1_: StructureMinimalStates, dv_: StructureDesignVariables
            ) -> Array:
                return self.structure.timestep_residual(
                    i_ts=i_ts,
                    q_nm1=q_nm1_,
                    q_n=q_n.structure,
                    dv_=dv_,
                    thrust_t=case.structure.thrust,
                    solve_dofs=solve_dofs,
                    approx_grads=approx_grads,
                    f_ext_dead_full=dv_full.structure.f_ext_dead,
                    f_ext_follower_full=dv_full.structure.f_ext_follower,
                )

            _, pull_struct = jax.vjp(_struct_res, q_nm1.structure, dv.structure)

            varphi_n = q_n.structure.varphi.ravel()
            v_n = q_n.structure.v.ravel()
            f_ext_aero_n = q_n.structure.f_ext_aero
            n_gb, n_gw = q_n.aero.gamma_b.size, q_n.aero.gamma_w.size

            # Explicit forward substitution through the aero chain, linearised about the stored states
            def _aero_chain(
                    eps: Array,
                    varphi_n_: Array,
                    v_n_: Array,
                    q_nm1_: AeroelasticMinimalStates,
                    dv_: AeroelasticDesignVariables,
            ) -> Array:
                e_gb, e_gw, e_gbd, e_zw, e_f = jnp.split(
                    eps,
                    (n_gb, n_gb + n_gw, 2 * n_gb + n_gw, n_aero_states),
                )

                def _state(val: Array, stored: Array, e: Array) -> Array:
                    return stored + (val - jax.lax.stop_gradient(val)) + e

                gb_n, gw_n = q_n.aero.gamma_b.ravel(), q_n.aero.gamma_w.ravel()
                gbd_n, zw_n = q_n.aero.gamma_b_dot.ravel(), q_n.aero.zeta_w.ravel()

                zw, gw = self.aero.wake_prop_res_func(
                    i_ts=i_ts,
                    t_n=t_n,
                    varphi_nm1=q_nm1_.structure.varphi.ravel(),
                    varphi_n=varphi_n_,
                    gamma_b_nm1=q_nm1_.aero.gamma_b.ravel(),
                    gamma_w_nm1=q_nm1_.aero.gamma_w.ravel(),
                    gamma_w_n=jnp.zeros_like(gw_n),
                    zeta_w_nm1=q_nm1_.aero.zeta_w.ravel(),
                    zeta_w_n=jnp.zeros_like(zw_n),
                    dv=dv_,
                    dv_full=dv_full,
                    struct_obj=self.structure,
                )
                zw, gw = _state(zw, zw_n, e_zw), _state(gw, gw_n, e_gw)
                gb = self.aero.gamma_b_res_func(
                    i_ts=i_ts,
                    t_n=t_n,
                    varphi_n=varphi_n_,
                    v_n=v_n_,
                    gamma_b_n=jnp.zeros_like(gb_n),
                    gamma_w_n=gw,
                    zeta_w_n=zw,
                    dv=dv_,
                    dv_full=dv_full,
                    struct_obj=self.structure,
                )
                gb = _state(gb, gb_n, e_gb)
                gbd = self.aero.gamma_b_dot_res_func(
                    gamma_b_nm1=q_nm1_.aero.gamma_b.ravel(),
                    gamma_b_n=gb,
                    gamma_b_dot_nm1=q_nm1_.aero.gamma_b_dot.ravel(),
                    gamma_b_dot_n=jnp.zeros_like(gbd_n),
                    dv=dv_,
                )
                gbd = _state(gbd, gbd_n, e_gbd)
                f_n = self.aero.f_aero_res_func(
                    i_ts=i_ts,
                    t_n=t_n,
                    varphi_n=varphi_n_,
                    v_n=v_n_,
                    gamma_b_n=gb,
                    gamma_w_n=gw,
                    gamma_b_dot_n=gbd,
                    zeta_w_n=zw,
                    dv=dv_,
                    dv_full=dv_full,
                    struct_obj=self.structure,
                    f_aero_beam_n=jnp.zeros_like(f_ext_aero_n),
                    block_grid_gradients=approx_grads,
                    solve_dofs=tuple(range(n_dof)),
                )
                return jnp.concatenate((gb, gw, gbd, zw, f_n + e_f))

            _, pull_chain = jax.vjp(
                _aero_chain,
                jnp.zeros(n_aero_states + n_dof),
                varphi_n,
                v_n,
                q_nm1,
                dv,
            )

            def _chain_struct_cot(c: Array) -> Array:
                # cotangent of the structural states, zero-padded into the 4*n_solve-wide q_s layout
                _, d_varphi, d_v, _, _ = pull_chain(c)
                return jnp.concatenate(
                    (
                        d_varphi[solve_dofs_arr],
                        d_v[solve_dofs_arr],
                        jnp.zeros(2 * n_solve),
                    )
                )

            # structure-only Jacobian and the aero-forcing coupling block
            (
                _,
                p_struct_res_p_q_struct_n,
                _,
                p_v_dot_res_p_f_ext_n,
            ) = self.structure.timestep_residual_jacobians(
                i_ts=i_ts,
                q_nm1=q_nm1.structure,
                q_n=q_n.structure,
                f_ext_aero_n=q_n.structure.f_ext_aero,
                f_ext_aero_nm1=q_nm1.structure.f_ext_aero,
                thrust_t=case.structure.thrust,
                dv=dv.structure,
                solve_dofs=solve_dofs,
                approx_grads=approx_grads,
                f_ext_dead_full=dv_full.structure.f_ext_dead,
                f_ext_follower_full=dv_full.structure.f_ext_follower,
            )
            assert p_v_dot_res_p_f_ext_n is not None
            e_block = p_v_dot_res_p_f_ext_n[:, solve_dofs_arr]  # (n_solve, n_solve)

            # assemble RHS
            b_rhs = -(
                    p_j_n_p_q_n.reshape(n_j, -1) + adj_t_p_r_np1_p_q_n
            )  # (n_j, n_adj_dof)
            b_s = b_rhs[:, : 4 * n_solve]
            b_a = b_rhs[:, 4 * n_solve:]

            rhs = b_s + jax.vmap(_chain_struct_cot)(b_a)

            if solver_settings.matrix_free:
                # solve system with GMRES using a matrix-free matvec
                def s_t_matvec(x: Array) -> Array:
                    if map_verbosity_level(get_verbosity()) >= map_verbosity_level(
                            "verbose"
                    ):
                        def _print_gmres_dot() -> None:
                            sys.stdout.write(".")
                            sys.stdout.flush()

                        jax.debug.callback(_print_gmres_dot, ordered=True)

                    j_ss_t_x = p_struct_res_p_q_struct_n.T @ x
                    x_vdot = x[2 * n_solve: 3 * n_solve]
                    cot = (
                        jnp.zeros(n_aero_states + n_dof)
                        .at[f_aero_ix]
                        .set(e_block.T @ x_vdot, unique_indices=True)
                    )
                    return j_ss_t_x + _chain_struct_cot(cot)

                lambda_s, solve_converged = solver_settings.solve_gmres(
                    matvec=s_t_matvec,
                    rhs=rhs,
                    x0=adj_np1[:, : 4 * n_solve],
                    mat_precond=p_struct_res_p_q_struct_n,
                    tol=1e-6,
                )
            else:
                d_f_d_qs = jax.vmap(_chain_struct_cot)(
                    jnp.eye(n_aero_states + n_dof)[f_aero_ix]
                )  # (n_solve, 4*n_solve)

                e_full = jnp.zeros((4 * n_solve, n_solve))
                e_full = e_full.at[2 * n_solve: 3 * n_solve, :].set(e_block)

                s_mat = (
                        p_struct_res_p_q_struct_n + e_full @ d_f_d_qs
                )  # (4n_solve, 4n_solve)
                lambda_s = jnp.linalg.solve(s_mat.T, rhs.T).T  # (n_j, 4*n_solve)
                solve_converged = jnp.all(jnp.isfinite(lambda_s))

            e_t_lambda_s_vdot = lambda_s[:, 2 * n_solve: 3 * n_solve] @ e_block
            c_a = b_a.at[:, f_aero_ix].add(-e_t_lambda_s_vdot)

            def _pull_row(
                    lam_s: Array, c: Array
            ) -> tuple[Array, Array, AeroelasticDesignVariables]:
                q_nm1_cot: AeroelasticMinimalStates
                lam_a, _, _, q_nm1_cot, dv_cot = pull_chain(-c)
                q_struct_cot, dv_struct_cot = pull_struct(lam_s)
                q_nm1_cot.structure = jax.tree.map(
                    _add_cot, q_nm1_cot.structure, q_struct_cot
                )
                dv_cot.structure = jax.tree.map(
                    _add_cot, dv_cot.structure, dv_struct_cot
                )
                return (
                    lam_a,
                    q_nm1_cot.to_free_dofs(solve_dofs_arr=solve_dofs_arr),
                    dv_cot,
                )

            lambda_a, adj_t_p_r_n_p_q_nm1, dv_grads = jax.vmap(_pull_row)(lambda_s, c_a)
            adj_n = jnp.concatenate((lambda_s, lambda_a), axis=-1)  # (n_j, n_adj_dof)

            d_j_d_x_ += dv_grads
            d_j_d_x_ += p_j_n_p_x

            AdjointStatus.print_message(
                i_ts=i_ts,
                t=t_n,
                converged=solve_converged,
                adj_norm=jnp.linalg.norm(adj_n),
                grad_norm=d_j_d_x_.norm(),
            )

            if save_adjoint:
                adj_full_ = adj_full_.at[i_ts].set(adj_n)

            return d_j_d_x_, adj_n, adj_t_p_r_n_p_q_nm1, adj_full_

        d_j_d_x, _, future_row, adj_full = jax.lax.fori_loop(
            lower=0,
            upper=n_adj_iters,
            body_fun=schur_body,
            init_val=(
                dv_grad_init,
                jnp.zeros((n_j, n_adj_dof)),
                jnp.zeros((n_j, n_adj_dof)),
                adj_full_init,
            ),
        )

        if solver_settings.include_initial_state_grad and i_ts_start_adj_ <= 1:
            future_cot_q0_full = jnp.zeros((n_j, minimal_states_init.n_states))
            if case.structure.n_tstep > 1:
                future_cot_q0_full = future_cot_q0_full.at[:, free_state_ix].set(
                    future_row
                )

            initial_case = case[0].to_static()
            initial_dv = self.get_design_variables(
                case=initial_case, grads_to_compute=grads_to_compute
            )

            # direct term, holding the initial deformation fixed
            vjp_fn = self.compute_p_j0_p_x(
                case=initial_case,
                objective=objective,
                grads_to_compute=grads_to_compute,
                horseshoe=static_horseshoe,
                include_q0=True,
                release_velocity=release_velocity,
            )
            adj_varphi, adj_dv_raw = jax.vmap(vjp_fn)((jnp.eye(n_j), future_cot_q0_full))
            adj_varphi = adj_varphi.reshape(n_j, -1)
            initial_contrib = initial_dv.select_from(adj_dv_raw, f_shape=(n_j,))

            # indirect term, from the design variable effect on the initial static equilibrium
            if p_varphi_p_x is not None:
                indirect = initial_dv.unravel_jacobian(
                    adj_varphi[:, solve_dofs_arr] @ p_varphi_p_x
                )
            else:
                indirect, _ = self._equilibrium_vjp(
                    case=initial_case,
                    dv=initial_dv,
                    seed_varphi=adj_varphi,
                    horseshoe=static_horseshoe,
                    # the preconditioner is sized for the time-domain system
                    solver_settings=replace(solver_settings, preconditioner=None),
                    trim=initial_trim,
                    seed_y=self._contract_trim_unknowns(d_j_d_x, initial_trim, n_f=n_j)
                           + self._contract_trim_unknowns(
                        initial_contrib, initial_trim, n_f=n_j
                    )
                    if initial_trim is not None
                    else None,
                )
            initial_contrib += indirect
            d_j_d_x += self._pad_initial_timestep_contribution(initial_contrib, n_tstep)

        adj = (
            adj_full.reshape(adj_full.shape[0], *j_shape, *adj_full.shape[2:])[1:-1]
            if save_adjoint
            else None
        )

        if initial_trim is not None:
            # drop the trim unknowns' own gradients unless they were asked for
            d_j_d_x = dv_requested.select_from(d_j_d_x, f_shape=j_shape)
        d_j_d_x.mapping = dv_requested.mapping

        return d_j_d_x, j_eval, adj

    def trim(
            self,
            prescribed_dofs: Sequence[int] | Array | slice | int,
            zero_force_dofs: Sequence[int] | Array | slice | int,
            trim_cs: Sequence[str | Sequence[str]] | str | None,
            thrust_nodes: Sequence[str | Sequence[str]] | str | None,
            trim_orientation: str | Sequence[str] | None = "x",
            trim_hinges: Sequence[str | Sequence[str]] | str | None = None,
            f_ext_follower: Array | None = None,
            f_ext_dead: Array | None = None,
            t: float | Array = 0.0,
            load_steps: int = 1,
            horseshoe: bool = False,
            solver_settings: TrimSolverSettings = DEFAULT_TRIM_SOLVER_SETTINGS,
            *,
            skip_checks: bool = False,
    ) -> tuple[AeroelasticCase, TrimVariables, Self]:
        r"""
        Trim an aircraft such that the resulting sum of forces on the aircraft is zero without any supports.
        :param prescribed_dofs: Degrees of freedom which are clamped for the trim process.
        :param zero_force_dofs: Degrees freedom where we wish to drive the clamping force to zero. This is not
        necessarily the same as prescribed_dofs, as in some cases there are degrees of freedom we will allow to have a
        non-zero clamping force. For example in the case of a clamped cantilever wing where we wish to find the angle
        of attack that gives lift equal to the weight, there would be a nonzero pitching moment.
        :param trim_cs: Keys of control surfaces which are to be used to trim the aircraft. Each element may either be
        a single control-surface key (that surface gets its own independent deflection) or a sequence of keys (those
        surfaces are tied together and share a single deflection).
        :param thrust_nodes: Keys of thrust nodes which are to be used to trim the aircraft. Each element may either be
        a single node key (that node gets its own independent thrust value) or a sequence of node keys (those nodes are
        tied together and share a single thrust value).
        :param trim_orientation: Inertial axis (or axes if a sequence is provided) around which the aircraft is
        rotated about at the clamp to achieve trim.
        :param trim_hinges: Names of ``MultibodyHinge`` constraints (keys into the structure's named constraints)
        whose rotation should be solved as a trim variable.
        :param f_ext_follower: External follower forces, [n_nodes, 6].
        :param f_ext_dead: external dead forces, [n_nodes, 6].
        :param t: Time at which to trim the aircraft, default zero.
        :param load_steps: Number of load steps used for the static solution.
        :param horseshoe: If true, use a horseshoe wake formulation.
        :param solver_settings: Trim iteration settings (method, tolerance, relaxation, iteration cap). See
        :class:`~flapjax.utils.data_structures.TrimSolverSettings`.
        :param skip_checks: If True, skip the post-convergence NaN/tolerance checks, allowing for this function to be
        jit-wrapped.
        :return: Aeroelastic solution object, the converged trim unknowns, and a copy of this object carrying the
        trimmed thrust, orientation and control-surface angles. ``self`` is left untouched.
        """

        trim = TrimCondition(
            prescribed_dofs=self.structure.make_prescribed_dofs_tuple(prescribed_dofs),
            zero_force_dofs=self.structure.make_prescribed_dofs_tuple(zero_force_dofs),
            trim_cs=trim_cs,
            thrust_nodes=thrust_nodes,
            trim_orientation=trim_orientation,
            trim_hinges=trim_hinges,
        )

        if solver_settings.method not in ("adjoint", "finite_difference"):
            raise ValueError(f"Unknown trim method: {solver_settings.method!r}.")
        finite_difference = solver_settings.method == "finite_difference"

        if trim.trim_hinges and not finite_difference:
            raise ValueError(
                "trim_hinges is only supported with method='finite_difference'."
            )

        if not self.structure.use_gravity:
            warn("Gravity is not enabled. Trim may result in unexpected behaviour.")

        def strong(v: Array) -> Array:
            # strip weak typing so that the initial variables share a jit cache entry with the updated ones
            return jax.lax.convert_element_type(v, jnp.asarray(v).dtype)

        # initial set of variables. Tied members share a single value, initialised from the first member.
        trim_variables_init: TrimVariables = TrimVariables(
            cs_ang={
                group_key(g): strong(self.aero.cs_ang0[g[0]]) for g in trim.trim_cs
            },
            thrust={
                group_key(g): strong(self.structure.thrust_reference[g[0]])
                for g in trim.thrust_nodes
            },
            trim_angles={
                k: strong(self.structure.orientation_euler[ORIENTATION_DICT[k]])
                for k in trim.trim_orientation
            },
            hinge_angle={
                group_key(g): strong(jnp.array(0.0)) for g in trim.trim_hinges
            },
        )

        inner_case = deepcopy(self)
        t_arr = jnp.array(t)

        def solve(trim_variables_: TrimVariables) -> tuple[AeroelasticCase, Array]:
            return inner_case._trim_solve(
                trim_variables_,
                trim,
                f_ext_follower,
                f_ext_dead,
                t_arr,
                load_steps,
                horseshoe,
            )

        print_table_title(
            title=f"Trim ({'Finite Difference' if finite_difference else 'Adjoint'})",
            inner_width=104,
        )
        ae_sol_init, f_clamp_init = solve(trim_variables_init)
        trim_variables_init.print_header(f_clamp=f_clamp_init)

        # the finite difference method carries a Broyden approximation, whereas the adjoint method recomputes
        jac_init = (
            self._trim_fd_jacobian(
                solve=solve,
                trim_variables=trim_variables_init,
                trim=trim,
                f_clamp=f_clamp_init,
                fd_step=solver_settings.broyden_fd_step,
            )
            if finite_difference
            else None
        )

        trim_variables, ae_sol, f_clamp_final = inner_case._trim_loop_jit(
            trim_variables_init,
            ae_sol_init,
            f_clamp_init,
            jac_init,
            trim,
            f_ext_follower,
            f_ext_dead,
            t_arr,
            load_steps,
            horseshoe,
            solver_settings,
            get_verbosity(),
        )
        print_table_line(inner_width=104)

        if not skip_checks:
            if bool(jnp.any(jnp.isnan(f_clamp_final))):
                warn("Trim residual is NaN - solution diverged")
            elif bool(jnp.any(jnp.abs(f_clamp_final) >= solver_settings.f_abs_tolerance)):
                warn(f"Trim did not converge within max_iter={solver_settings.max_iter} iterations ")

        # the trimmed aircraft is returned rather than written back
        trimmed = pytree_clone(self)
        trimmed._set_trim_variables(trim_variables, trim)

        if trim.trim_hinges:
            # release the angle-pinning constraint used to condition the trim solve
            trimmed._revert_hinge_trim(trim.trim_hinges)

        return ae_sol, trim_variables, trimmed

    def trim_angles_to_euler(self, trim_angles: dict[str, Array]) -> Array:
        r"""
        Find the 3 Euler angles describing the aircraft orientation. This allows for any combination to be set by
        the trim routine, with values not passed using the fixed values provided in the reference orientation.
        :param trim_angles: Dictionary of axis-angle pairs.
        :return: Euler angles describing the aircraft orientation, ``(3, )``.
        """

        orientation_euler = self.structure.orientation_euler
        for k, v in trim_angles.items():
            orientation_euler = orientation_euler.at[ORIENTATION_DICT[k]].set(v)
        return orientation_euler

    @staticmethod
    def _trim_ift_grads(
            grads_to_compute: AeroelasticGradsToCompute,
    ) -> AeroelasticGradsToCompute:
        r"""
        ``grads_to_compute`` with the trim unknowns' own gradients forced on, as the implicit-function-theorem
        solve for the trim sensitivity requires.
        """
        return AeroelasticGradsToCompute(
            structure=replace(
                grads_to_compute.structure, orientation_euler=True, thrust_t=True
            ),
            aero=replace(grads_to_compute.aero, cs_ang_t=True),
        )

    @staticmethod
    def _dv_column_indices(
            dv: AeroelasticDesignVariables, names: Collection[str]
    ) -> Array:
        r"""
        Columns of ``dv``'s raveled Jacobian belonging to ``names``, ordered as
        :meth:`DesignVariables.ravel_jacobian` lays them out.
        """
        columns: list[Array] = []
        for name in dv.shapes:
            if name not in names or (entry := dv.mapping[name]) is None:
                continue
            if isinstance(entry, dict):
                columns.extend(jnp.ravel(jnp.asarray(v)) for v in entry.values())
            elif isinstance(entry, ArrayList):
                columns.extend(jnp.ravel(jnp.asarray(v)) for v in entry)
            else:
                columns.append(jnp.ravel(jnp.asarray(entry)))
        return jnp.concatenate(columns) if columns else jnp.zeros(0, dtype=int)

    def _trim_sensitivities(
            self,
            case: AeroelasticCase,
            trim_variables: TrimVariables,
            zero_force_dofs: Sequence[int] | Array | slice | int,
            trim_cs: Sequence[str | Sequence[str]] | str | None,
            thrust_nodes: Sequence[str | Sequence[str]] | str | None,
            trim_orientation: str | Sequence[str] | None,
            grads_to_compute: AeroelasticGradsToCompute,
    ) -> tuple[Array, Array, AeroelasticDesignVariables, TrimCondition]:
        r"""
        Forward-mode sensitivities of a trimmed equilibrium, by the implicit function theorem. See
        :meth:`trim_sensitivity` for the parameters.
        :return: ``d(varphi)/d(x)``, ``(n_solve_dofs, n_x)``, ``d(y)/d(x)`` for trim unknowns ``y``, ``(n_y, n_x)``,
        the design variables giving the column layout of both, and the trim definition giving the rows of the latter.
        """
        if trim_variables.hinge_angle:
            raise NotImplementedError(
                "Trim sensitivities do not yet support trim_hinges (hinge_angle is not a "
                "differentiable design variable)."
            )

        trim = TrimCondition(
            prescribed_dofs=case.structure.prescribed_dofs,
            zero_force_dofs=self.structure.make_prescribed_dofs_tuple(zero_force_dofs),
            trim_cs=trim_cs,
            thrust_nodes=thrust_nodes,
            trim_orientation=trim_orientation,
        )
        ift_grads = self._trim_ift_grads(grads_to_compute)
        dv = self.get_design_variables(case=case, grads_to_compute=ift_grads)
        dv_x = self.get_design_variables(case=case, grads_to_compute=grads_to_compute)
        x_columns = self._dv_column_indices(
            dv, {k for k, v in dv_x.to_dict().items() if v is not None}
        )

        p_res_p_varphi, p_res_p_x = self._static_residual_jacobians(
            case=case, grads_to_compute=ift_grads
        )
        solve_dofs = jnp.array(
            get_solve_dofs(
                n_dof=self.structure.n_dof, prescribed_dofs=trim.prescribed_dofs
            )
        )
        clamp_dofs = jnp.array(trim.zero_force_dofs, dtype=int)

        # sensitivities at fixed trim unknowns
        d_varphi = -jnp.linalg.solve(
            p_res_p_varphi[jnp.ix_(solve_dofs, solve_dofs)], p_res_p_x[solve_dofs, :]
        )
        d_f_clamp = (
                p_res_p_x[clamp_dofs, :]
                + p_res_p_varphi[jnp.ix_(clamp_dofs, solve_dofs)] @ d_varphi
        )
        if not trim.n_unknowns:
            return d_varphi[:, x_columns], jnp.zeros((0, x_columns.size)), dv_x, trim

        def _contract_y(jac: Array) -> Array:
            return self._contract_trim_unknowns(
                dv.unravel_jacobian(jac), trim, n_f=jac.shape[0]
            )

        dy_dx = -jnp.linalg.pinv(_contract_y(d_f_clamp)) @ d_f_clamp[:, x_columns]
        d_varphi_d_x = d_varphi[:, x_columns] + _contract_y(d_varphi) @ dy_dx
        return d_varphi_d_x, dy_dx, dv_x, trim

    def trim_sensitivity(
            self,
            case: AeroelasticCase,
            trim_variables: TrimVariables,
            zero_force_dofs: Sequence[int] | Array | slice | int,
            trim_cs: Sequence[str | Sequence[str]] | str | None,
            thrust_nodes: Sequence[str | Sequence[str]] | str | None,
            trim_orientation: str | Sequence[str] | None = "x",
            grads_to_compute: AeroelasticGradsToCompute = DEFAULT_GRADS_TO_COMPUTE,
    ) -> TrimSensitivity:
        r"""
        Sensitivity of the converged trim unknowns (control-surface deflections, thrust, and trim
        orientation angles) with respect to design variables.

        Only supports the ``trim_cs``/``thrust_nodes``/``trim_orientation`` trim unknowns; does not yet
        support ``trim_hinges`` (``trim_variables.hinge_angle``).
        :param case: Converged trimmed ``AeroelasticCase``, as returned by :meth:`trim`.
        :param trim_variables: Converged trim unknowns, as returned by :meth:`trim`.
        :param zero_force_dofs: Degrees of freedom at the clamp whose force residual was driven to zero
        during trim. Must match the value passed to :meth:`trim`.
        :param trim_cs: Control-surface trim groups, as passed to :meth:`trim`.
        :param thrust_nodes: Thrust trim groups, as passed to :meth:`trim`.
        :param trim_orientation: Trim orientation axes, as passed to :meth:`trim`.
        :param grads_to_compute: Which design variables to compute sensitivities for.
        :return: :class:`TrimSensitivity` holding d(trim unknown)/d(design variable) for each trim
        unknown.
        """
        jax_print("Computing trim sensitivity", verbose_level="normal")

        _, dy_dx, dv_x, trim = self._trim_sensitivities(
            case=case,
            trim_variables=trim_variables,
            zero_force_dofs=zero_force_dofs,
            trim_cs=trim_cs,
            thrust_nodes=thrust_nodes,
            trim_orientation=trim_orientation,
            grads_to_compute=grads_to_compute,
        )
        rows = iter(
            [dv_x.unravel_jacobian(row[None, :]).with_f_shape(()) for row in dy_dx]
        )
        return TrimSensitivity(
            cs_ang={group_key(g): next(rows) for g in trim.trim_cs},
            thrust={group_key(g): next(rows) for g in trim.thrust_nodes},
            trim_angles={k: next(rows) for k in trim.trim_orientation},
        )

    def initial_state_sensitivity(
            self,
            case: AeroelasticCase,
            trim_variables: TrimVariables,
            zero_force_dofs: Sequence[int] | Array | slice | int,
            trim_cs: Sequence[str | Sequence[str]] | str | None,
            thrust_nodes: Sequence[str | Sequence[str]] | str | None,
            trim_orientation: str | Sequence[str] | None = "x",
            grads_to_compute: AeroelasticGradsToCompute = DEFAULT_GRADS_TO_COMPUTE,
    ) -> Array:
        r"""
        Sensitivity of the trimmed equilibrium deformation ``varphi`` with respect to design
        variables, including the trim unknowns' own indirect sensitivity. Only supports the
        ``trim_cs``/``thrust_nodes``/``trim_orientation`` trim unknowns; does not
        yet support ``trim_hinges`` (``trim_variables.hinge_angle``), same restriction as
        :meth:`trim_sensitivity`.

        To propagate a dynamic objective through a trim, pass ``initial_trim`` to :meth:`dynamic_adjoint` instead. That
        avoids forming this sensitivity, and includes the direct effect of the trim unknowns on the response.
        :param case: Converged trimmed ``AeroelasticCase``, as returned by :meth:`trim`.
        :param trim_variables: Converged trim unknowns, as returned by :meth:`trim`.
        :param zero_force_dofs: Degrees of freedom at the clamp whose force residual was driven to
        zero during trim. Must match the value passed to :meth:`trim`.
        :param trim_cs: Control-surface trim groups, as passed to :meth:`trim`.
        :param thrust_nodes: Thrust trim groups, as passed to :meth:`trim`.
        :param trim_orientation: Trim orientation axes, as passed to :meth:`trim`.
        :param grads_to_compute: Which design variables to compute ``d(varphi)/d(x)`` for.
        :return: ``d(varphi)/d(x)_total``, shape ``(n_solve_dofs, n_x)``.
        """
        jax_print("Computing initial state sensitivity", verbose_level="normal")

        return self._trim_sensitivities(
            case=case,
            trim_variables=trim_variables,
            zero_force_dofs=zero_force_dofs,
            trim_cs=trim_cs,
            thrust_nodes=thrust_nodes,
            trim_orientation=trim_orientation,
            grads_to_compute=grads_to_compute,
        )[0]

    @staticmethod
    def _rebuild_hinge(
            old: MultibodyHinge, prescribed_angle: Array | float | None
    ) -> MultibodyHinge:
        """Reconstruct a MultibodyHinge with the same geometry/spring/damping but a different prescribed angle. A
        prescribed angle of None will release it."""
        return MultibodyHinge(
            node_i=old.node_i,
            node_j=old.node_j,
            axis=old.axis,
            hg_rel_ref=old.hg_rel_ref,
            spring_stiffness=old.spring_stiffness,
            damping=old.damping,
            prescribed_angle=prescribed_angle,
        )

    @staticmethod
    def _set_hinge_constraints(
            structure: BeamStructure, updates: dict[str, MultibodyHinge]
    ) -> None:
        """Substitute the named hinge constraints in place on ``structure``."""
        named = dict(structure.constraints)
        named.update(updates)
        structure.constraints = named

    @staticmethod
    def _apply_hinge_trim(
            structure: BeamStructure,
            hinge_angle: dict[str, Array],
            hinge_groups: Sequence[Sequence[str]],
    ) -> None:
        """Pin each named hinge to a given angle."""
        per_member = expand_groups(hinge_angle, hinge_groups)
        if not per_member:
            return
        updates: dict[str, MultibodyHinge] = {}
        for name, angle in per_member.items():
            old = structure.constraints.get(name)
            if not isinstance(old, MultibodyHinge):
                raise TypeError(
                    f"trim_hinges entry {name} not MultibodyHinge constraint."
                )
            updates[name] = CoupledAeroelastic._rebuild_hinge(old, angle)
        CoupledAeroelastic._set_hinge_constraints(structure, updates)

    def _revert_hinge_trim(self, hinge_groups: Sequence[Sequence[str]]) -> None:
        """Release the trimmed hinges back to free (zero-stiffness) joints once trim has converged."""
        names = [name for group in hinge_groups for name in group]
        updates: dict[str, MultibodyHinge] = {}
        for name in names:
            old = self.structure.constraints[name]
            if not isinstance(old, MultibodyHinge):
                raise TypeError(
                    f"trim_hinges entry {name} not a MultibodyHinge constraint"
                )
            updates[name] = self._rebuild_hinge(old, None)
        self._set_hinge_constraints(self.structure, updates)

    @staticmethod
    def _hinge_moment_residual(
            structure: BeamStructure,
            ae_sol: AeroelasticCase,
            hinge_groups: Sequence[Sequence[str]],
            prescribed_dofs: tuple[int, ...],
    ) -> Array:
        """
        Re-solve the converged system once more at the trimmed equilibrium to obtain the Lagrange multiplier
        on each prescribed hinge's angle-pinning constraint row.
        """
        struct_case = ae_sol.structure
        hg = struct_case.hg
        rmat = hg[:, :3, :3]

        f_dead_total: Array | None = None
        if struct_case.f_ext_dead is not None:
            f_dead_total = transform_nodal_vect(struct_case.f_ext_dead, rmat)
        if struct_case.f_ext_aero is not None:
            f_aero_global = transform_nodal_vect(struct_case.f_ext_aero, rmat)
            f_dead_total = (
                f_aero_global if f_dead_total is None else f_dead_total + f_aero_global
            )

        solve_dofs = jnp.array(
            get_solve_dofs(n_dof=structure.n_dof, prescribed_dofs=prescribed_dofs)
        )
        d = structure.make_d(hg)
        p_d = structure.make_p_d(d)
        eps = structure.make_eps(d)
        m_t = structure.make_m_t(d) if structure.use_gravity else None

        k_t_full = structure.make_k_t_full(
            d=d, p_d=p_d, eps=eps, f_ext_dead=f_dead_total, rmat=rmat, m_t=m_t
        )
        k_t_full = structure.apply_nodal_constraint_tangent(
            mat=k_t_full, hg=hg, i_ts=0, gamma_prime=None
        )
        k_t_solve = k_t_full[jnp.ix_(solve_dofs, solve_dofs)]

        f_res_solve, _ = structure.make_f_res(
            solve_dofs=solve_dofs,
            p_d=p_d,
            eps=eps,
            hg=hg,
            f_ext_follower_n=struct_case.f_ext_follower,
            f_ext_dead_n=f_dead_total,
            thrust_n=structure.thrust_reference,
            dynamic=False,
            m_t=m_t,
            c_l=None,
            c_l_lumped=None,
            v=None,
            v_dot=None,
        )
        _, lam, _ = structure.solve_constrained(
            sys_mat_solve=k_t_solve,
            f_res_solve=f_res_solve,
            hg_eval=hg,
            solve_dofs=solve_dofs,
        )

        offsets: dict[str, int] = {}
        running = 0
        for name, con in structure.constraints.items():
            if isinstance(con, HardConstraint) and con.is_holonomic:
                offsets[name] = running
                running += con.n_constraints

        def _row(name_: str) -> Array:
            con_ = structure.constraints[name_]
            assert isinstance(con_, HardConstraint)
            return lam[offsets[name_] + con_.n_constraints - 1]

        return jnp.stack([sum(_row(name) for name in group) for group in hinge_groups])

    def _set_trim_variables(
            self, trim_variables: TrimVariables, trim: TrimCondition
    ) -> None:
        """Write the trim variables into this object, pinning any trimmed hinges."""
        self._apply_hinge_trim(
            structure=self.structure,
            hinge_angle=trim_variables.hinge_angle,
            hinge_groups=trim.trim_hinges,
        )
        self.set_design_variables(
            thrust_reference=self.structure.thrust_reference
                             | expand_groups(trim_variables.thrust, trim.thrust_nodes),
            orientation_euler=self.trim_angles_to_euler(trim_variables.trim_angles),
            cs_angles_reference=self.aero.cs_ang0
                                | expand_groups(trim_variables.cs_ang, trim.trim_cs),
            skip_checks=True,
        )

    @staticmethod
    def _trim_inner_verbosity() -> AbstractContextManager[None]:
        """Silence the solves nested in the trim, unless verbose output is requested."""
        level = get_verbosity()
        return verbosity(
            level="silent"
            if map_verbosity_level(level) <= map_verbosity_level("normal")
            else level
        )

    @jax.jit(static_argnums=(2, 6, 7))
    def _trim_solve(
            self,
            trim_variables: TrimVariables,
            trim: TrimCondition,
            f_ext_follower: Array | None,
            f_ext_dead: Array | None,
            t: Array,
            load_steps: int,
            horseshoe: bool,
    ) -> tuple[AeroelasticCase, Array]:
        """
        Static solve at the given trim variables, returning ``(solution, clamp-force residual)``.
        """
        self._set_trim_variables(trim_variables, trim)
        with self._trim_inner_verbosity():
            ae_sol = self.static_solve(
                prescribed_dofs=trim.prescribed_dofs,
                f_ext_follower=f_ext_follower,
                f_ext_dead=f_ext_dead,
                t=t,
                load_steps=load_steps,
                horseshoe=horseshoe,
            )
        f_clamp = ae_sol.structure.f_res.ravel()[
            jnp.array(trim.zero_force_dofs, dtype=int)
        ]
        if trim.trim_hinges:
            hinge_moment = self._hinge_moment_residual(
                structure=self.structure,
                ae_sol=ae_sol,
                hinge_groups=trim.trim_hinges,
                prescribed_dofs=trim.prescribed_dofs,
            )
            f_clamp = jnp.concatenate([f_clamp, hinge_moment])
        return ae_sol, f_clamp

    @jax.jit(static_argnums=(5, 9, 10, 11, 12))
    def _trim_loop_jit(
            self,
            trim_variables: TrimVariables,
            ae_sol: AeroelasticCase,
            f_clamp: Array,
            jac: Array | None,
            trim: TrimCondition,
            f_ext_follower: Array | None,
            f_ext_dead: Array | None,
            t: Array,
            load_steps: int,
            horseshoe: bool,
            solver_settings: TrimSolverSettings,
            verbosity_level: VerbosityLevel,
    ) -> tuple[TrimVariables, AeroelasticCase, Array]:
        """
        Compiled iteration loop of :meth:`trim`, returning ``(trim variables, solution, clamp-force residual)``.

        :param jac: Initial Broyden Jacobian, or None to rebuild it each iteration by the adjoint method.
        :param verbosity_level: Verbosity active at the call site. Only used to key the compilation cache.
        """
        del verbosity_level  # static jit cache key only

        def trim_body(
                args_: tuple[int, TrimVariables, AeroelasticCase, Array, Array | None],
        ) -> tuple[int, TrimVariables, AeroelasticCase, Array, Array | None]:
            i_iter, trim_variables_, sol_, f_clamp_, jac_ = args_
            jac_eval = (
                jac_
                if jac_ is not None
                else self._trim_adjoint_jacobian(trim_variables_, trim, sol_)
            )

            # not necessarily square, (n_residual, n_unknowns)
            step = (
                    -jnp.linalg.lstsq(a=jac_eval, b=f_clamp_)[0]
                    * solver_settings.relaxation
            )
            tv_new = self._step_trim_variables(trim_variables_, trim, step)
            sol_new, f_clamp_new = self._trim_solve(
                tv_new, trim, f_ext_follower, f_ext_dead, t, load_steps, horseshoe
            )
            tv_new.print_values(i_iter=i_iter, f_clamp=f_clamp_new)

            if jac_ is not None:
                # Broyden rank-1 update
                jac_ += jnp.outer(
                    f_clamp_new - f_clamp_ - jac_ @ step, step
                ) / jnp.dot(step, step)
            return i_iter + 1, tv_new, sol_new, f_clamp_new, jac_

        def trim_continue(
                args_: tuple[int, TrimVariables, AeroelasticCase, Array, Array | None],
        ) -> Array:
            i_iter, _, _, f_clamp_, _ = args_
            return jnp.logical_and(
                jnp.any(jnp.abs(f_clamp_) >= solver_settings.f_abs_tolerance),
                i_iter < solver_settings.max_iter,
            )

        _, trim_variables, ae_sol, f_clamp, _ = jax.lax.while_loop(
            trim_continue,
            body_fun=trim_body,
            init_val=(0, trim_variables, ae_sol, f_clamp, jac),
        )
        return trim_variables, ae_sol, f_clamp

    @staticmethod
    def _step_trim_variables(
            trim_variables: TrimVariables, trim: TrimCondition, step: Array
    ) -> TrimVariables:
        """Add the flat step vector, ordered as the unknowns of ``trim``, to the trim variables."""
        index = count()

        def _stepped(values: dict[str, Array], keys: Iterable[str]) -> dict[str, Array]:
            return {k: values[k] + step[next(index)] for k in keys}

        return TrimVariables(
            cs_ang=_stepped(trim_variables.cs_ang, map(group_key, trim.trim_cs)),
            thrust=_stepped(trim_variables.thrust, map(group_key, trim.thrust_nodes)),
            trim_angles=_stepped(trim_variables.trim_angles, trim.trim_orientation),
            hinge_angle=_stepped(
                trim_variables.hinge_angle, map(group_key, trim.trim_hinges)
            ),
        )

    def _trim_adjoint_jacobian(
            self, trim_variables: TrimVariables, trim: TrimCondition, ae_sol: AeroelasticCase
    ) -> Array:
        """
        Jacobian of the clamp-force residual with respect to the trim unknowns, by the static adjoint.
        """
        trimmed = pytree_clone(self)
        trimmed._set_trim_variables(trim_variables, trim)
        trimmed.structure.optional_jacobians = DEFAULT_OPTIONAL_JACOBIANS
        dv = trimmed.get_design_variables(
            case=ae_sol, grads_to_compute=TRIM_UNKNOWN_GRADS
        )

        _, vjp_res = jax.vjp(
            trimmed._static_residual_fn(case=ae_sol), ae_sol.structure.varphi.ravel(), dv
        )
        e_clamp = jnp.eye(self.structure.n_dof)[jnp.array(trim.zero_force_dofs)]
        p_clamp_p_varphi, p_clamp_p_x = jax.vmap(vjp_res)(e_clamp)

        n_clamp = len(trim.zero_force_dofs)
        d_f_clamp = dv.select_from(p_clamp_p_x, f_shape=(n_clamp,))
        with self._trim_inner_verbosity():
            d_f_clamp += trimmed._equilibrium_vjp(
                case=ae_sol, dv=dv, seed_varphi=p_clamp_p_varphi
            )[0]
        return self._contract_trim_unknowns(d_f_clamp, trim, n_f=n_clamp)

    @staticmethod
    def _trim_fd_jacobian(
            solve: Callable[[TrimVariables], tuple[AeroelasticCase, Array]],
            trim_variables: TrimVariables,
            trim: TrimCondition,
            f_clamp: Array,
            fd_step: float,
    ) -> Array:
        """
        Obtain the initial Broyden Jacobian with a forward finite-difference sweep: perturb each trim variable in turn
        by `fd_step`, solve, and build the corresponding column.
        """
        if not trim.n_unknowns:
            return jnp.zeros((f_clamp.size, 0))

        def eval_perturbed(i: Array) -> Array:
            step = jnp.zeros((trim.n_unknowns,)).at[i].set(fd_step)
            _, f_p = solve(
                CoupledAeroelastic._step_trim_variables(trim_variables, trim, step)
            )
            return (f_p - f_clamp) / fd_step

        if isinstance(f_clamp, jax.core.Tracer):
            return jax.lax.map(eval_perturbed, jnp.arange(trim.n_unknowns)).T
        # outside a trace a Python loop reuses the compiled solve, rather than lowering a second copy of it into a scan
        return jnp.stack(
            [eval_perturbed(jnp.array(i)) for i in range(trim.n_unknowns)], axis=1
        )
