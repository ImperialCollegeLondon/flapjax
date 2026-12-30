from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import jax
from jax import Array, vmap
from jax import numpy as jnp

from flapjax.algebra.array_utils import construct_named_block_jacobian
from flapjax.algebra.base import (
    ADMode,
    JacOptions,
    jacrev_custom,
    resolve_adjoint_i_ts_range,
)
from flapjax.algebra.se3 import exp_se3, log_se3
from flapjax.structure.beam import BaseBeamStructure
from flapjax.structure.data_structures import (
    OptionalJacobians,
    StructureCase,
    StructureMinimalStates,
)
from flapjax.structure.gradients.data_structures import (
    StructureDesignVariables,
    StructureFullStates,
    StructureGradsToCompute,
)
from flapjax.structure.time_integration import TimeIntegrator
from flapjax.structure.utils import get_solve_dofs, transform_nodal_vect
from flapjax.utils.data_structures import (
    DEFAULT_STRUCT_ADJOINT_SOLVER_SETTINGS,
    AdjointSolverSettings,
    AdjointStatus,
)
from flapjax.utils.utils import dv_or, make_pytree, pytree_clone

type StructureObjectiveFunction = Callable[
    [StructureFullStates, StructureDesignVariables, Any], Array
]


@make_pytree
class BeamStructure(BaseBeamStructure):
    def case_from_dv(self, dv: StructureDesignVariables) -> BeamStructure:
        r"""
        Obtain a structural object as a function of design variables, allowing it to have defined gradients w.r.t. design variables.
        :param dv: Design variables.
        :return: Beam structure object with the same functionality as self.
        """
        inner_case = pytree_clone(self)

        thrust_t_dv = dv.thrust_t
        if thrust_t_dv is not None and any(
                jnp.shape(v) != (1,) for v in thrust_t_dv.values()
        ):
            thrust_t_dv = None

        inner_case.set_design_variables(
            coords=dv_or(dv.x0, self.x0_reference),
            k_cs=dv_or(dv.k_cs, self.k_cs),
            m_cs=dv_or(dv.m_cs, self.m_cs),
            m_lumped=dv_or(dv.m_lumped, self._m_lumped),
            orientation_euler=dv_or(dv.orientation_euler, self.orientation_euler),
            thrust_reference=dv_or(thrust_t_dv, self.thrust_reference),
            skip_checks=True,
        )

        return inner_case

    def minimal_states_to_full_states(
            self,
            i_ts: int,
            q: StructureMinimalStates,
            dv: StructureDesignVariables,
            dv_full: StructureDesignVariables,
    ) -> StructureFullStates:
        r"""
        Obtain the full set of states from the minimal states and the design variables.
        :param i_ts: Index of the time step.
        :param q: Minimal dynamic structure states.
        :param dv: Design variables, where entries for gradients which aren't needed are set to None.
        :param dv_full: Design variables, without omissions. These values are fallen back to when an entry in ``dv`` is
        none, to give an equivalent with zero gradient.
        :return: Full set of structural states used inside objective function.
        """
        struct = self.case_from_dv(dv)
        hg = struct.compute_hg_from_varphi(q.varphi)

        # external forces are either (n_nodes, 6) or (n_tstep, n_nodes, 6)
        def _maybe_index_ts(f_ext: Array | None) -> Array | None:
            if f_ext is None:
                return None
            return f_ext[i_ts, ...] if f_ext.ndim == 3 else f_ext

        # same routine as the primal solution, so that objectives see identical values
        assert dv_full.thrust_t is not None
        _, eps, *_, f_res = struct.resolve_forces(
            hg=hg,
            dynamic=True,
            f_ext_follower=_maybe_index_ts(
                dv_or(dv.f_ext_follower, dv_full.f_ext_follower)
            ),
            f_ext_dead=_maybe_index_ts(dv_or(dv.f_ext_dead, dv_full.f_ext_dead)),
            f_ext_aero=transform_nodal_vect(q.f_ext_aero, hg[:, :3, :3])
            if q.f_ext_aero is not None
            else None,
            thrust={
                k: (v[i_ts] if v.ndim > 0 else v)
                for k, v in dv_or(dv.thrust_t, dv_full.thrust_t).items()
            },
            v=q.v,
            v_dot=q.v_dot,
        )
        return StructureFullStates(
            v=q.v,
            v_dot=q.v_dot,
            eps=eps,
            varphi=q.varphi,
            hg=hg,
            f_elem=struct.make_f_elem(eps=eps),
            f_res=f_res,
        )

    def _structural_states_res_from_dv_varphi(
            self,
            dv: StructureDesignVariables,
            varphi: Array,
            thrust: dict[str, Array],
    ) -> StructureFullStates:
        r"""
        Obtain useful states and forcing residual from design variables and a minimal configuration vector.
        :param dv: Design variables.
        :param varphi: Twist coordinates which map from the reference configuration to the current as
        :math:`\mathbf{H} = \mathbf{H}_0 \mathrm{exp} (\varphi)`.
        :param thrust: Thrust. This is only needed when thrust is not included as a design variable. {keys, ()}.
        :return: Structural states and forcing residual.
        """

        inner_case = self.case_from_dv(dv=dv)

        hg = inner_case.compute_hg_from_varphi(varphi=varphi)  # (n_nodes, 4, 4)
        d = inner_case.make_d(hg)
        p_d = inner_case.make_p_d(d)
        eps = inner_case.make_eps(d)
        f_elem = inner_case.make_f_elem(eps=eps)

        if inner_case.use_gravity:
            m_t = inner_case.make_m_t(d)
        else:
            m_t = None

        f_res = inner_case.make_f_res(
            solve_dofs=None,
            p_d=p_d,
            eps=eps,
            hg=hg,
            f_ext_follower_n=dv.f_ext_follower,
            f_ext_dead_n=dv.f_ext_dead,
            thrust_n=dv_or(dv.thrust_t, thrust),
            dynamic=False,
            m_t=m_t,
            c_l=None,
            c_l_lumped=None,
            v=None,
            v_dot=None,
        )[0]

        return StructureFullStates(
            hg=hg,
            varphi=varphi,
            eps=eps,
            f_elem=f_elem,
            f_res=f_res.reshape(-1, 6),
            v=None,
            v_dot=None,
        )

    OPTIONAL_JACOBIANS_DEFAULT = OptionalJacobians(True, True, True, True)

    def static_adjoint(
            self,
            structure: StructureCase,
            objective: StructureObjectiveFunction,
            optional_jacobians: OptionalJacobians | None = OPTIONAL_JACOBIANS_DEFAULT,
            ad_mode: ADMode = "reverse",
    ) -> tuple[StructureDesignVariables, Array]:
        r"""
        Computes the static adjoint of the structure, which is used to compute gradients of the loss with respect to
        the structure's parameters.
        :param structure: StructureCase containing the current state of the structure.
        :param objective: Objective function that takes the structure and design variables and returns an array
        :param optional_jacobians: OptionalJacobians object specifying which Jacobians to compute.
        :param ad_mode: Flag on which to use of the forward or reverse adjoint.
        :return: Gradient of objective function output with respect to design variables, and adjoint states.
        """

        solve_dofs = jnp.array(
            get_solve_dofs(n_dof=self.n_dof, prescribed_dofs=structure.prescribed_dofs)
        )

        if optional_jacobians is not None:
            self.optional_jacobians = optional_jacobians

        # Recover original global dead force: structure.f_ext_dead is stored in local frame as
        # f_local = R^T @ f_global, so f_global = R @ f_local
        rmat = structure.hg[:, :3, :3]
        f_ext_dead_global = (
            transform_nodal_vect(structure.f_ext_dead, rmat)
            if structure.f_ext_dead is not None
            else None
        )

        # make design variables for current state of structure
        dv = StructureDesignVariables(
            x0=self.x0_reference,
            orientation_euler=self.orientation_euler,
            k_cs=self.k_cs,
            m_cs=self._m_cs,
            m_lumped=self.m_lumped if self.use_lumped_mass else None,
            f_ext_follower=structure.f_ext_follower,
            f_ext_dead=f_ext_dead_global,
            thrust_t=structure.thrust,
            f_shape=(),
        )

        struct_states = structure.get_full_states()

        # find shape of objective function output without evaluating function
        f_properties = jax.eval_shape(lambda: objective(struct_states, dv, None))
        f_shape = f_properties.shape
        n_f = f_properties.size
        n_x = dv.n_x
        n_u = len(solve_dofs)
        n_u_full = self.n_dof

        # gradient of objective w.r.t. minimal states
        p_f_p_n, p_f_p_x = jax.jacrev(
            lambda varphi_, dv_: objective(
                self._structural_states_res_from_dv_varphi(
                    dv=dv_, varphi=varphi_, thrust=structure.thrust
                ),
                dv_,
                None,
            ),
            argnums=(0, 1),
            allow_int=True,
        )(structure.varphi, dv)

        p_f_p_n = p_f_p_n.reshape(n_f, n_u_full)[:, solve_dofs]  # (n_f, n_u)
        p_f_p_x = p_f_p_x.ravel_jacobian(n_f, n_x)  # (n_f, n_x)

        # gradient of residual w.r.t. design variables and minimal states
        def _res_from_dv_varphi(dv_, varphi_):
            return self._structural_states_res_from_dv_varphi(
                dv=dv_, varphi=varphi_, thrust=structure.thrust
            ).f_res.ravel()

        res_jac = (
            jax.jacfwd(_res_from_dv_varphi, argnums=(0, 1))
            if n_u > n_x
            else jax.jacrev(_res_from_dv_varphi, argnums=(0, 1), allow_int=True)
        )
        p_res_p_x, p_res_p_varphi = res_jac(dv, structure.varphi)

        p_res_p_x = p_res_p_x.ravel_jacobian(n_u_full, n_x)[solve_dofs, :]  # (n_u, n_x)
        p_res_p_varphi = p_res_p_varphi.reshape(n_u_full, n_u_full)[
            jnp.ix_(solve_dofs, solve_dofs)
        ]  # (n_u, n_u)

        if ad_mode == "forward":
            # forward mode
            adj = jnp.linalg.solve(p_res_p_varphi, p_res_p_x)  # (n_u, n_x)
            rhs = p_f_p_n @ adj  # (n_f, n_x)
        elif ad_mode == "reverse":
            # reverse mode
            adj = jnp.linalg.solve(p_res_p_varphi.T, p_f_p_n.T).T  # (n_f, n_u)
            rhs = adj @ p_res_p_x  # (n_f, n_x)
        else:
            raise ValueError("AD mode must be either 'forward' or 'reverse'")

        return StructureDesignVariables(
            **dv.from_adjoint(f_shape, p_f_p_x - rhs), f_shape=f_shape
        ), adj

    def varphi_res_func(
            self,
            varphi_nm1: Array,
            varphi_n: Array,
            v_nm1: Array,
            a_nm1: Array,
            a_n: Array,
            solve_dofs: tuple[int, ...],
    ) -> Array:
        varphi_nm1, varphi_n, v_nm1, a_nm1, a_n = (
            a.reshape(-1, 6) for a in (varphi_nm1, varphi_n, v_nm1, a_nm1, a_n)
        )

        # time integrator parameters
        dt = self.time_integrator.dt
        beta = self.time_integrator.beta

        phi_n = dt * v_nm1 + (0.5 - beta) * dt * dt * a_nm1 + beta * dt * dt * a_n
        return vmap(
            lambda vp_n, vp_nm1, phi: log_se3(
                exp_se3(-vp_n) @ exp_se3(vp_nm1) @ exp_se3(phi)
            ),
            0,
            0,
            0,
        )(varphi_n, varphi_nm1, phi_n).ravel()[jnp.array(solve_dofs)]

    def v_res_func(
            self,
            v_nm1: Array,
            v_n: Array,
            a_nm1: Array,
            a_n: Array,
            solve_dofs: tuple[int, ...],
    ) -> Array:
        # time integrator parameters
        dt = self.time_integrator.dt
        gamma = self.time_integrator.gamma

        v_res = (v_nm1 + (1.0 - gamma) * dt * a_nm1 + gamma * dt * a_n - v_n).ravel()[
            jnp.array(solve_dofs)
        ]

        # scale by gamma_prime to scale order of magnitude for a better conditioned problem
        return v_res / self.time_integrator.gamma_prime

    def a_res_func(
            self,
            v_dot_nm1: Array,
            v_dot_n: Array,
            a_nm1: Array,
            a_n: Array,
            solve_dofs: tuple[int, ...],
    ) -> Array:
        # time integrator parameters
        alpha_f = self.time_integrator.alpha_f
        alpha_m = self.time_integrator.alpha_m

        a_res = (
                ((1.0 - alpha_f) * v_dot_n + alpha_f * v_dot_nm1 - alpha_m * a_nm1)
                / (1.0 - alpha_m)
                - a_n
        ).ravel()[jnp.array(solve_dofs)]

        # scale by gamma_prime to scale order of magnitude for a better conditioned problem
        return a_res / self.time_integrator.gamma_prime

    def v_dot_res_func(
            self,
            i_ts: int | Array,
            varphi_nm1: Array,
            varphi_n: Array,
            v_nm1: Array,
            v_n: Array,
            v_dot_nm1: Array,
            v_dot_n: Array,
            dv: StructureDesignVariables,
            f_aero_nm1: Array | None,
            f_aero_n: Array | None,
            thrust_t: dict[str, Array],
            solve_dofs: tuple[int, ...],
            approx_grads: bool,
            f_ext_dead_full: Array | None = None,
            f_ext_follower_full: Array | None = None,
    ) -> Array:
        varphi_nm1, varphi_n, v_nm1, v_n, v_dot_nm1, v_dot_n = (
            a.reshape(-1, 6)
            for a in (varphi_nm1, varphi_n, v_nm1, v_n, v_dot_nm1, v_dot_n)
        )
        f_aero_nm1 = f_aero_nm1.reshape(-1, 6) if f_aero_nm1 is not None else None
        f_aero_n = f_aero_n.reshape(-1, 6) if f_aero_n is not None else None

        solve_dofs_: Array = jnp.array(solve_dofs)

        # time integrator parameters
        alpha_f = self.time_integrator.alpha_f

        # updates to v_dot, which are obtained from relation to other states through structural problem
        inner_case = self.case_from_dv(
            dv=dv
        )  # allows for gradients w.r.t. design variables

        varphi_alpha = inner_case.time_integrator.compute_varphi_alpha(
            varphi_nm1=varphi_nm1, varphi_n=varphi_n
        )
        v_alpha = inner_case.time_integrator.compute_v_alpha(v_nm1=v_nm1, v_n=v_n)
        v_dot_alpha = inner_case.time_integrator.compute_v_dot_alpha(
            v_dot_nm1=v_dot_nm1, v_dot_n=v_dot_n
        )

        hg_alpha = inner_case.compute_hg_from_varphi(varphi_alpha)

        # obtain forces at alpha, fall back to the externally-passed full force arrays when gradient not requested
        f_ext_dead_: Array | None = dv_or(dv.f_ext_dead, f_ext_dead_full)
        f_ext_dead_alpha = (
            inner_case.time_integrator.compute_f_alpha(
                f_nm1=f_ext_dead_[i_ts - 1, ...], f_n=f_ext_dead_[i_ts, ...]
            )
            if f_ext_dead_ is not None
            else None
        )
        f_ext_follower_: Array | None = dv_or(dv.f_ext_follower, f_ext_follower_full)
        f_ext_follower_alpha = (
            inner_case.time_integrator.compute_f_alpha(
                f_nm1=f_ext_follower_[i_ts - 1, ...],
                f_n=f_ext_follower_[i_ts, ...],
            )
            if f_ext_follower_ is not None
            else None
        )

        # interpolated in the inertial frame, as in the primal
        if f_aero_n is not None and f_aero_nm1 is not None:
            hg_nm1 = inner_case.compute_hg_from_varphi(varphi_nm1)
            hg_n = inner_case.compute_hg_from_varphi(varphi_n)
            f_aero_alpha = inner_case.make_f_dead_ext(
                inner_case.time_integrator.compute_f_alpha(
                    f_nm1=transform_nodal_vect(f_aero_nm1, hg_nm1[:, :3, :3]),
                    f_n=transform_nodal_vect(f_aero_n, hg_n[:, :3, :3]),
                ),
                hg_alpha[:, :3, :3],
            )
        else:
            f_aero_alpha = None

        # if not included as a design variable, use the input value
        thrust_t_: dict[str, Array] = dv_or(dv.thrust_t, thrust_t)

        thrust_alpha: dict[str, Array] = {
            k: inner_case.time_integrator.compute_f_alpha(
                f_nm1=v[i_ts - 1], f_n=v[i_ts, ...]
            )
            for k, v in thrust_t_.items()
        }

        # find system properties at alpha
        (
            d_alpha,
            eps_alpha,
            f_dead_alpha,  # dead force in local frame
            _,
            f_grav_alpha,
            f_int_alpha,
            f_gyr_alpha,
            *_,
        ) = inner_case.resolve_forces(
            hg=hg_alpha,
            dynamic=True,
            f_ext_follower=f_ext_follower_alpha,
            f_ext_dead=f_ext_dead_alpha,
            f_ext_aero=None,  # this is None here, as we already have the aero force in the local frame
            thrust=thrust_alpha,
            v=v_alpha,
            v_dot=v_dot_alpha,
            approx_gradients=approx_grads,
        )

        # use stop gradient to prevent effective stiffness contribution
        m_t_alpha = inner_case.make_m_t(
            d=jax.lax.stop_gradient(d_alpha) if approx_grads else d_alpha
        )
        m_alpha = inner_case.assemble_matrix_from_entries(m_t_alpha)
        if inner_case.use_lumped_mass:
            m_alpha = inner_case.add_lumped_contributions_to_arr(
                arr=m_alpha, lumped_arr=inner_case.m_lumped
            )

        f_res_non_iner = f_int_alpha + f_gyr_alpha

        # damping force, so second order here.
        if inner_case.beta_k != 0.0 or inner_case.alpha_m != 0.0:
            k_t_damp = (
                inner_case.make_k_t_full(
                    d=d_alpha,
                    p_d=inner_case.make_p_d(d_alpha),
                    eps=eps_alpha,
                    f_ext_dead=f_ext_dead_alpha,
                    rmat=hg_alpha[:, :3, :3],
                    m_t=m_t_alpha,
                )
                if inner_case.beta_k != 0.0
                else None
            )
            f_res_non_iner = f_res_non_iner + inner_case._make_f_rayleigh_damp(
                m_t=m_t_alpha,
                k_t_assembled=k_t_damp
                if k_t_damp is not None
                else jnp.zeros((inner_case.n_dof, inner_case.n_dof)),
                v=v_alpha,
            ).reshape(-1, 6)

        if inner_case.nodal_constraints or inner_case.multibody_constraints:
            f_res_non_iner += inner_case.make_f_constraints(
                hg=hg_alpha, v=v_alpha, i_ts=i_ts
            )[0].reshape(-1, 6)

        f_res_non_iner += inner_case.add_thrust_force(
            force=jnp.zeros((inner_case.n_nodes, 6)), thrust=thrust_alpha
        )
        if inner_case.use_gravity:
            assert f_grav_alpha is not None, "Gravity enabled but no gravity force"
            f_res_non_iner += f_grav_alpha
        if (
                f_dead_alpha is not None
        ):  # use the output from the resolve forces function, as it's in the local frame
            f_res_non_iner += f_dead_alpha
        if f_ext_follower_alpha is not None:
            f_res_non_iner += f_ext_follower_alpha
        if f_aero_alpha is not None:
            f_res_non_iner += f_aero_alpha

        # from forcing residual, solve for v_dot which satisfies f_res=0
        # restrict solve to free DOFs to avoid prescribed-DOF reaction forces
        m_alpha = m_alpha[jnp.ix_(solve_dofs_, solve_dofs_)]

        # find the v_dot residual to satisfy the structural problem
        v_dot_res = f_res_non_iner.ravel()[solve_dofs_] / (1.0 - alpha_f) - m_alpha @ (
                alpha_f / (1.0 - alpha_f) * v_dot_nm1.ravel()[solve_dofs_]
                + v_dot_n.ravel()[solve_dofs_]
        )

        # scale by beta_prime to scale order of magnitude for a better conditioned problem
        v_dot_res /= self.time_integrator.beta_prime

        if self.n_holonomic_constraints:
            # add constraint contribution
            jac_h = inner_case._compute_holonomic_jacobian(
                hg_alpha, solve_dofs_, phi=None
            )
            g_val = inner_case._compute_holonomic_violation(hg_alpha)
            g_dot_val = jac_h @ v_alpha.ravel()[solve_dofs_]
            gram = jac_h @ jac_h.T
            range_component = jac_h.T @ jnp.linalg.solve(gram, jac_h @ v_dot_res)
            # Baumgarte stabilization: feed back the constraint's velocity-level
            # violation (g_dot) alongside its position-level violation (g)
            baumgarte_gain = 3.0
            v_dot_res = (
                    v_dot_res
                    - range_component
                    + jac_h.T
                    @ jnp.linalg.solve(gram, g_val)
                    / self.time_integrator.beta_prime
                    + baumgarte_gain
                    * jac_h.T
                    @ jnp.linalg.solve(gram, g_dot_val)
                    / self.time_integrator.gamma_prime
            )

        return v_dot_res

    def timestep_residual(
            self,
            i_ts: int | Array,
            q_nm1: StructureMinimalStates,
            q_n: StructureMinimalStates,
            dv_: StructureDesignVariables,
            thrust_t: dict[str, Array],
            solve_dofs: tuple[int, ...],
            approx_grads: bool,
            f_ext_dead_full: Array | None = None,
            f_ext_follower_full: Array | None = None,
    ) -> Array:
        r"""
        Routine to compute the full residual for the structural dynamic problem.
        :param i_ts: Time step index.
        :param q_nm1: Previous minimal state.
        :param q_n: Current minimal state.
        :param dv_: Design variables.
        :param thrust_t: Thrust time history, ``{key, (n_tstep, )}``.
        :param solve_dofs: Solve degrees of freedom.
        :param approx_grads: If true, block gradients from some parts of the solution.
        :param f_ext_dead_full: Full dead-force time history, used when ``dv_.f_ext_dead`` is ``None``.
        :param f_ext_follower_full: Full follower-force time history, used when ``dv_.f_ext_follower`` is ``None``.
        :return: Residual vector, ``(4 * n_solve_dof,)``.
        """
        return jnp.stack(
            (
                self.varphi_res_func(
                    varphi_nm1=q_nm1.varphi,
                    varphi_n=q_n.varphi,
                    v_nm1=q_nm1.v,
                    a_nm1=q_nm1.a,
                    a_n=q_n.a,
                    solve_dofs=solve_dofs,
                ),
                self.v_res_func(
                    v_nm1=q_nm1.v,
                    v_n=q_n.v,
                    a_nm1=q_nm1.a,
                    a_n=q_n.a,
                    solve_dofs=solve_dofs,
                ),
                self.v_dot_res_func(
                    i_ts=i_ts,
                    varphi_nm1=q_nm1.varphi,
                    varphi_n=q_n.varphi,
                    v_nm1=q_nm1.v,
                    v_n=q_n.v,
                    v_dot_nm1=q_nm1.v_dot,
                    v_dot_n=q_n.v_dot,
                    approx_grads=approx_grads,
                    f_aero_nm1=q_nm1.f_ext_aero,
                    f_aero_n=q_n.f_ext_aero,
                    thrust_t=thrust_t,
                    dv=dv_,
                    solve_dofs=solve_dofs,
                    f_ext_dead_full=f_ext_dead_full,
                    f_ext_follower_full=f_ext_follower_full,
                ),
                self.a_res_func(
                    v_dot_nm1=q_nm1.v_dot,
                    v_dot_n=q_n.v_dot,
                    a_nm1=q_nm1.a,
                    a_n=q_n.a,
                    solve_dofs=solve_dofs,
                ),
            ),
            axis=0,
        ).ravel()  # [4*n_free_dof]

    def timestep_residual_jacobians(
            self,
            i_ts: int | Array,
            q_nm1: StructureMinimalStates,
            q_n: StructureMinimalStates,
            f_ext_aero_nm1: Array | None,
            f_ext_aero_n: Array | None,
            dv: StructureDesignVariables,
            thrust_t: dict[str, Array],
            solve_dofs: tuple[int, ...],
            approx_grads: bool,
            mode: ADMode = "reverse",
            f_ext_dead_full: Array | None = None,
            f_ext_follower_full: Array | None = None,
    ) -> tuple[Array, Array, StructureDesignVariables, Array | None]:
        r"""
        Obtain the Jacobians of the structural residual.
        :param i_ts: Time step index.
        :param q_nm1: Previous minimal states.
        :param q_n: Current minimal states.
        :param f_ext_aero_nm1: Optional aerodynamic forcing for previous time step, ``(n_nodes, 6)``.
        :param f_ext_aero_n: Optional aerodynamic forcing for current time step, ``(n_nodes, 6)``.
        :param dv: Design variables.
        :param thrust_t: Thrust time history, ``{key, (n_tstep, )}``.
        :param solve_dofs: Index of degrees of freedom to solve for.
        :param approx_grads: If True, remove some gradient terms which are generally small.
        :param mode: AD mode used for Jacobian construction.
        :param f_ext_dead_full: Full dead-force time history, used when we aren't obtaining its gradient.
        :param f_ext_follower_full: Full follower-force time history, used when we aren't obtaining its gradient.
        :return: Jacobians with respect to the previous state, the current state, the design variables (for the
        ``v_dot`` residual only, as the others do not depend on them), and the current aerodynamic forces.
        """

        compute_f_aero_grads = f_ext_aero_nm1 is not None and f_ext_aero_n is not None
        jac_options = self.JAC_OPTIONS
        if compute_f_aero_grads:
            v_dot_options: JacOptions = {**jac_options["v_dot"], "f_aero_n": None}
            jac_options = {**jac_options, "v_dot": v_dot_options}

        # varphi
        d_varphi = jacrev_custom(
            func=self.varphi_res_func,
            jac_options=jac_options["varphi"],
            mode=mode,
        )(
            varphi_nm1=q_nm1.varphi.ravel(),
            varphi_n=q_n.varphi.ravel(),
            v_nm1=q_nm1.v.ravel(),
            a_nm1=q_nm1.a.ravel(),
            a_n=q_n.a.ravel(),
            solve_dofs=solve_dofs,
        )

        # velocity
        d_v = jacrev_custom(
            func=self.v_res_func,
            jac_options=jac_options["v"],
            mode=mode,
        )(
            v_nm1=q_nm1.v.ravel(),
            v_n=q_n.v.ravel(),
            a_nm1=q_nm1.a.ravel(),
            a_n=q_n.a.ravel(),
            solve_dofs=solve_dofs,
        )

        # acceleration
        d_v_dot = jacrev_custom(
            func=self.v_dot_res_func,
            jac_options=jac_options["v_dot"],
            mode=mode,
        )(
            i_ts=i_ts,
            varphi_nm1=q_nm1.varphi.ravel(),
            varphi_n=q_n.varphi.ravel(),
            v_nm1=q_nm1.v.ravel(),
            v_n=q_n.v.ravel(),
            v_dot_nm1=q_nm1.v_dot.ravel(),
            v_dot_n=q_n.v_dot.ravel(),
            dv=dv,
            f_aero_nm1=f_ext_aero_nm1.ravel() if compute_f_aero_grads else None,  # type: ignore
            f_aero_n=f_ext_aero_n.ravel() if compute_f_aero_grads else None,  # type: ignore
            thrust_t=thrust_t,
            solve_dofs=solve_dofs,
            approx_grads=approx_grads,
            f_ext_dead_full=f_ext_dead_full,
            f_ext_follower_full=f_ext_follower_full,
        )

        # pseudo-acceleration
        d_a = jacrev_custom(
            func=self.a_res_func,
            jac_options=jac_options["a"],
            mode=mode,
        )(
            v_dot_nm1=q_nm1.v_dot.ravel(),
            v_dot_n=q_n.v_dot.ravel(),
            a_nm1=q_nm1.a.ravel(),
            a_n=q_n.a.ravel(),
            solve_dofs=solve_dofs,
        )

        struct_sizes = (
            len(solve_dofs),
            len(solve_dofs),
            len(solve_dofs),
            len(solve_dofs),
        )

        nm1_keys = ("varphi_nm1", "v_nm1", "v_dot_nm1", "a_nm1")
        p_r_n_p_q_nm1 = construct_named_block_jacobian(
            entries=tuple(
                [
                    {k: v[:, solve_dofs] for k, v in jacs.items() if k in nm1_keys}
                    for jacs in (d_varphi, d_v, d_v_dot, d_a)
                ]
            ),
            keys=nm1_keys,
            widths=struct_sizes,
            heights=struct_sizes,
        )

        n_keys = ("varphi_n", "v_n", "v_dot_n", "a_n")
        p_r_n_p_q_n = construct_named_block_jacobian(
            entries=tuple(
                [
                    {k: v[:, solve_dofs] for k, v in jacs.items() if k in n_keys}
                    for jacs in (d_varphi, d_v, d_v_dot, d_a)
                ]
            ),
            keys=n_keys,
            widths=struct_sizes,
            heights=struct_sizes,
        )

        return p_r_n_p_q_nm1, p_r_n_p_q_n, d_v_dot["dv"], d_v_dot.get("f_aero_n")

    @jax.jit(static_argnums=(0, 1, 3, 4))
    def p_j(
            self,
            objective: StructureObjectiveFunction,
            i_ts: int,
            dv: StructureDesignVariables,
            dv_full: StructureDesignVariables,
            q_n: StructureMinimalStates,
    ) -> tuple[Array, StructureDesignVariables]:
        r"""
        Obtains Jacobians of the objective function.
        :param objective: Objective function.
        :param i_ts: Time step index.
        :param dv: Design variables.
        :param dv_full: Design variables which are defined for all entries.
        :param q_n: Current minimal states.
        :return: Jacobian with respect to minimal states and design variables.
        """

        def _j(q_n_mat: Array, dv_: StructureDesignVariables) -> Array:
            full_states = self.minimal_states_to_full_states(
                i_ts=i_ts,
                q=StructureMinimalStates.from_mat(q_n_mat),
                dv=dv_,
                dv_full=dv_full,
            )
            return jnp.atleast_1d(objective(full_states, dv_, i_ts))

        p_j_n_p_q_n, p_j_n_p_x = jax.jacrev(_j, argnums=(0, 1), allow_int=True)(
            q_n.to_mat(), dv
        )

        return p_j_n_p_q_n, p_j_n_p_x

    def adjoint_time_loop(
            self,
            rev_i_ts: int | Array,
            d_j_d_x: StructureDesignVariables,
            adj_np1: Array,
            adj_t_p_r_np1_p_q_n: Array,
            adj_full: Array | None,
            q_n: StructureMinimalStates,
            structure: StructureCase,
            objective: StructureObjectiveFunction,
            dv: StructureDesignVariables,
            dv_full: StructureDesignVariables,
            solve_dofs: tuple[int, ...],
            approx_grads: bool,
            i_ts_end: int | Array,
            solver_settings: AdjointSolverSettings,
    ) -> tuple[
        StructureDesignVariables, Array, Array, Array | None, StructureMinimalStates
    ]:
        r"""
        Solve for the adjoint at timestep n, given that at timestep n+1, and accumulate the design gradient.
        :param rev_i_ts: Reversed timestep index, as the JAX loop does not allow for reverse indexing.
        :param d_j_d_x: Design gradient to accumulate.
        :param adj_np1: Adjoint at the future step, ``(n_j, n_adj_dof)``.
        :param adj_t_p_r_np1_p_q_n: Product of the future adjoint and the Jacobian of the future residual with respect
        to the current state, ``(n_j, n_adj_dof)``.
        :param adj_full: Adjoint time history to update, ``(n_tstep + 1, n_j, n_adj_dof)``, or None to not save it.
        :param q_n: Current minimal states.
        :param structure: Dynamic structure solution.
        :param objective: Objective function.
        :param dv: Structure design variables.
        :param dv_full: Structure design variables which are defined for all entries.
        :param solve_dofs: Tuple of dof index to solve.
        :param approx_grads: Whether to approximate the gradient or not.
        :param i_ts_end: Largest time step index for which the adjoint is computed.
        :param solver_settings: Linear-solver settings.
        :return: Updated inputs for the next iteration, in the order of the first five carried arguments.
        """
        i_ts = i_ts_end - rev_i_ts  # index for timestep n, which decrements
        q_nm1 = structure.get_minimal_states(jnp.maximum(i_ts - 1, 0))
        n_j = adj_np1.shape[0]

        # Objective sensitivities
        p_j_n_p_q_n, p_j_n_p_x = self.p_j(
            objective=objective, i_ts=i_ts, dv=dv, dv_full=dv_full, q_n=q_n
        )

        def _to_solve_vec(mat: Array) -> Array:
            # collapse [4, n_nodes, 6] to [n_adj_dof]
            return mat.reshape(4, -1)[:, jnp.array(solve_dofs)].ravel()

        p_r_n_p_q_nm1, p_r_n_p_q_n, p_v_dot_res_p_dv, _ = self.timestep_residual_jacobians(
            i_ts=i_ts,
            q_n=q_n,
            q_nm1=q_nm1,
            f_ext_aero_nm1=None,
            f_ext_aero_n=None,
            dv=dv,
            thrust_t=structure.thrust,
            solve_dofs=solve_dofs,
            approx_grads=approx_grads,
            f_ext_dead_full=dv_full.f_ext_dead,
            f_ext_follower_full=dv_full.f_ext_follower,
        )
        b_rhs = -(
                jax.vmap(_to_solve_vec)(p_j_n_p_q_n.reshape(n_j, -1)) + adj_t_p_r_np1_p_q_n
        )  # (n_j, n_adj_dof)

        if solver_settings.matrix_free:
            def _residual(
                    q_n_: StructureMinimalStates,
                    q_nm1_: StructureMinimalStates,
                    dv_: StructureDesignVariables,
            ) -> Array:
                return self.timestep_residual(
                    i_ts=i_ts,
                    q_nm1=q_nm1_,
                    q_n=q_n_,
                    dv_=dv_,
                    thrust_t=structure.thrust,
                    solve_dofs=solve_dofs,
                    approx_grads=approx_grads,
                    f_ext_dead_full=dv_full.f_ext_dead,
                    f_ext_follower_full=dv_full.f_ext_follower,
                )

            _, pull = jax.vjp(_residual, q_n, q_nm1, dv)

            # holonomic multibody constraints make p_r_n_p_q_n severely ill-conditioned, so precondition with it
            adj_n, solve_converged = solver_settings.solve_gmres(
                matvec=lambda x: _to_solve_vec(pull(x)[0].to_mat()),
                rhs=b_rhs,
                x0=adj_np1,
                mat_precond=p_r_n_p_q_n,
                tol=1e-10,
            )
            _, q_nm1_cot, dv_grads = jax.vmap(pull)(adj_n)
            adj_t_p_r_n_p_q_nm1 = jax.vmap(lambda cot: _to_solve_vec(cot.to_mat()))(
                q_nm1_cot
            )
        else:
            adj_n = jnp.linalg.solve(p_r_n_p_q_n.T, b_rhs.T).T
            solve_converged = jnp.all(jnp.isfinite(adj_n))

            n_solve = len(solve_dofs)
            adj_t_p_r_n_p_q_nm1 = adj_n @ p_r_n_p_q_nm1
            dv_grads = p_v_dot_res_p_dv.premultiply_adj(
                adj_n[:, 2 * n_solve: 3 * n_solve]
            )

        d_j_d_x += dv_grads
        d_j_d_x += p_j_n_p_x

        if adj_full is not None:
            adj_full = adj_full.at[i_ts, ...].set(adj_n)

        AdjointStatus.print_message(
            i_ts=i_ts,
            t=structure.t[i_ts],
            converged=solve_converged,
            adj_norm=jnp.linalg.norm(adj_n),
            grad_norm=d_j_d_x.norm(),
        )

        return d_j_d_x, adj_n, adj_t_p_r_n_p_q_nm1, adj_full, q_nm1

    # Jacobian-options for jacrev_custom for the structural residuals (varphi, v, v_dot, a)
    JAC_OPTIONS: ClassVar[dict[str, JacOptions]] = {
        "varphi": dict.fromkeys(("varphi_nm1", "varphi_n", "v_nm1", "a_nm1", "a_n")),
        "v": dict.fromkeys(("v_nm1", "v_n", "a_nm1", "a_n")),
        "v_dot": dict.fromkeys(
            ("varphi_nm1", "varphi_n", "v_nm1", "v_n", "v_dot_nm1", "v_dot_n", "dv")
        ),
        "a": dict.fromkeys(("v_dot_nm1", "v_dot_n", "a_nm1", "a_n")),
    }

    GRADS_TO_COMPUTE_DEFAULT = StructureGradsToCompute(
        x0=False,
        k_cs=True,
        m_cs=True,
        m_lumped=False,
        f_ext_follower=False,
        f_ext_dead=False,
    )

    def dynamic_adjoint(
            self,
            structure: StructureCase,
            objective: StructureObjectiveFunction,
            dt: Array | float,
            p_q0_p_x: StructureDesignVariables | None = None,
            save_adjoint: bool = False,
            approx_grads: bool = False,
            grads_to_compute: StructureGradsToCompute = GRADS_TO_COMPUTE_DEFAULT,
            i_ts_adjoint_range: tuple[int | None, int | None] = (None, None),
            solver_settings: AdjointSolverSettings = DEFAULT_STRUCT_ADJOINT_SOLVER_SETTINGS,
    ) -> tuple[StructureDesignVariables, Array | None]:
        r"""
        Dynamic structure adjoint problem. This computes the gradient of the objective of the dynamic response with
        respect to design variables. The objective has structure
        :math:`J = \sum_{i=1}^N \left(j(\mathbf{x}, \mathbf{y}_i)\right)` where :math:`\mathbf{x}` are the design variables
        and :math:`\mathbf{y}` are the structural states at each timestep, which depend on the design variables through
        the dynamic structure equations. The gradient is computed by first solving a backward pass to obtain the grads
        states, and then using these to compute the gradient w.r.t. design variables in a forward pass.
        :param structure: Dynamic structure solution object.
        :param objective: Objective function :math:`j(\mathbf{x}, \mathbf{y}_i)`.
        :param dt: Timestep used for the ``base_dynamic_solve`` that produced ``structure``.
        :param p_q0_p_x: Optional Jacobian used to describe the sensitivities of the initial structural degrees of
        freedom to the design variables.
        :param save_adjoint: Whether to save the full adjoint vectors.
        :param approx_grads: If true, some gradient contributions which are assumed to be near-zero are removed to
        decrease computational cost.
        :param grads_to_compute: Design variables with which to compute design gradients for.
        :param solver_settings: Linear-solver settings for the adjoint sweep (matrix-free vs direct, GMRES
        options). See :class:`~flapjax.utils.data_structures.AdjointSolverSettings`.
        :param i_ts_adjoint_range: Optional ``(start, end)`` window of time step indices over which the objective
        contributes to the gradient. ``start`` defaults to the first step (``1``) when ``None``; defining a start
        time step that is nonzero will skip the initial state adjoint contribution. ``end``, when ``None`` (the
        default), is auto-detected as the last time step at which ``objective`` has a non-zero gradient.
        :return: Objective gradient :math:`\frac{dJ}{d\mathbf{x}}` and adjoint states
        """

        self.time_integrator = TimeIntegrator(
            spectral_radius=self.spectral_radius, dt=jnp.array(dt)
        )

        dv = self.get_design_variables(
            struct_case=structure,
            thrust_t=structure.thrust,
            grads_to_compute=grads_to_compute,
        )

        dv_full = self.get_design_variables(
            struct_case=structure, thrust_t=structure.thrust, grads_to_compute=None
        )

        struct_states_init = structure.get_full_states(i_ts=0)

        j_properties = jax.eval_shape(
            lambda: jnp.atleast_1d(objective(struct_states_init, dv, None))
        )
        j_shape = j_properties.shape
        n_j = j_properties.size

        # assemble
        solve_dofs: tuple[int, ...] = tuple(
            int(i)
            for i in get_solve_dofs(
                n_dof=self.n_dof, prescribed_dofs=structure.prescribed_dofs
            )
        )

        dv_grad_init = dv.zeros_like(f_shape=j_shape)

        n_adj_dof = 4 * (
                self.n_dof - len(structure.prescribed_dofs)
        )  # number of adjoint degrees of freedom

        # check adjoint window
        i_ts_start_adj_, i_ts_end_adj_ = resolve_adjoint_i_ts_range(
            n_tstep=structure.n_tstep,
            i_ts_adjoint_range=i_ts_adjoint_range,
            get_full_states=lambda i_ts: structure.get_full_states(i_ts=i_ts),
            objective=objective,
            dv=dv,
        )
        n_adj_iters = i_ts_end_adj_ - i_ts_start_adj_ + 1

        # wrap in a local JIT so structure/aero_dv become closure constants
        @jax.jit
        def adjoint_step(rev_i_ts_: int, args_: tuple) -> tuple:
            return self.adjoint_time_loop(
                rev_i_ts_,
                *args_,
                structure=structure,
                objective=objective,
                dv=dv,
                dv_full=dv_full,
                solve_dofs=solve_dofs,
                approx_grads=approx_grads,
                i_ts_end=i_ts_end_adj_,
                solver_settings=solver_settings,
            )

        AdjointStatus.print_header(matrix_free=solver_settings.matrix_free)

        # pass through time steps backwards to obtain adjoints
        d_j_d_x, _, adj_t_p_r1_p_q0, adj, _ = jax.lax.fori_loop(
            lower=0,
            upper=n_adj_iters,
            body_fun=adjoint_step,
            init_val=(
                dv_grad_init,
                jnp.zeros((n_j, n_adj_dof)),
                jnp.zeros((n_j, n_adj_dof)),
                jnp.zeros((structure.n_tstep + 1, n_j, n_adj_dof))
                if save_adjoint
                else None,
                structure.get_minimal_states(i_ts_end_adj_),
            ),
        )

        AdjointStatus.print_line()

        # solve initial timestep adjoint, as there is no r0. Skipped when the adjoint window truncates early time steps
        if i_ts_start_adj_ <= 1:
            p_j0_p_q0, p_j0_p_x = self.p_j(
                objective=objective,
                i_ts=0,
                dv=dv,
                dv_full=dv_full,
                q_n=structure.get_minimal_states(0),
            )
            p_j0_solve = (
                p_j0_p_q0.reshape(n_j, 4, -1, 6)
                .reshape(n_j, 4, -1)[..., jnp.array(solve_dofs)]
                .reshape(n_j, -1)
            )

            adj0 = -p_j0_solve - adj_t_p_r1_p_q0

            # add initial direct sensitivity
            d_j_d_x += p_j0_p_x

            # include initial state sensitivity
            if p_q0_p_x is not None:
                d_j_d_x += p_q0_p_x.premultiply_adj(-adj0)
        else:
            adj0 = jnp.zeros((n_j, n_adj_dof))

        # restore original shape of j, and cut off zeros for past-end timestep
        if adj is not None:
            adj = adj.at[0, ...].set(adj0)
            return d_j_d_x, adj.reshape(adj.shape[0], *j_shape, *adj.shape[2:])[:-1]
        else:
            return d_j_d_x, None
