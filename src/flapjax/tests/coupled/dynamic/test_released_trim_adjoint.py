import jax
import pytest
from jax import Array
from jax import numpy as jnp

from flapjax.aero.flowfields import OneMinusCosineFlowField
from flapjax.aero.gradients.data_structures import AeroGradsToCompute
from flapjax.coupled.gradients.data_structures import (
    AeroelasticGradsToCompute,
    TrimCondition,
)
from flapjax.models.simple_hale.simple_hale import generate_simple_hale
from flapjax.structure.gradients.data_structures import StructureGradsToCompute
from flapjax.structure.utils import get_solve_dofs
from flapjax.utils.data_structures import (
    AdjointSolverSettings,
    ConvergenceSettings,
    TrimSolverSettings,
)

N_TSTEP = 7
TRIM = {
    "zero_force_dofs": (0, 2, 4),
    "trim_cs": "elevator",
    "thrust_nodes": "thrust",
    "trim_orientation": "y",
}
CONDITION = TrimCondition(prescribed_dofs=jnp.arange(6), **TRIM)
GRADS = AeroelasticGradsToCompute(
    structure=StructureGradsToCompute(k_cs=True, m_cs=True, m_lumped=True),
    aero=AeroGradsToCompute(zeta_b0=False),
)


def _fly(scale: float = 1.0):
    """Trim, release and fly through a gust, with all section and lumped masses scaled."""
    hale = generate_simple_hale(
        flowfield=OneMinusCosineFlowField(
            u_inf=jnp.array((10.0, 0.0, 0.0)),
            rho=1.225,
            relative_motion=True,
            gust_length=10.0,
            gust_amplitude=2.0,
            gust_x0=jnp.array((-2.0, 0.0, 0.0)),
        ),
        m_wing=2,
        n_half_wing=4,
        n_fuselage=2,
        n_fin=2,
        n_half_tail=2,
        m_tail=2,
        m_star=4,
    )
    hale.set_design_variables(
        m_cs=hale.structure.m_cs * scale, m_lumped=hale.structure.m_lumped * scale
    )
    settings = ConvergenceSettings(
        max_n_iter=60,
        rel_disp_tol=1e-10,
        abs_disp_tol=1e-12,
        rel_force_tol=1e-10,
        abs_force_tol=1e-12,
    )
    hale.structure.struct_convergence_settings = settings
    hale.fsi_convergence_settings = settings

    static_sol, trim_vars, hale = hale.trim(
        prescribed_dofs=jnp.arange(6),
        **TRIM,
        horseshoe=False,
        solver_settings=TrimSolverSettings(f_abs_tolerance=1e-7, max_iter=200),
    )
    init = hale.initialise_dynamic(static_case=static_sol, prescribed_dofs=())
    dynamic_sol = hale.dynamic_solve(
        init_case=init, prescribed_dofs=(), n_tstep=N_TSTEP
    )
    return hale, static_sol, trim_vars, dynamic_sol


def _objective(states, _, i_ts) -> Array:
    return jnp.where(
        jnp.asarray(i_ts) == N_TSTEP - 1, states.structure.f_elem[0, 4], 0.0
    )


class TestReleasedTrimAdjoint:
    @classmethod
    def setup_class(cls):
        cls.hale, cls.static_sol, cls.trim_vars, cls.dynamic_sol = _fly()

    def test_matches_finite_difference(self):
        """Gradient through trim, release and gust response, against finite differences of the whole chain."""
        grad = self.hale.dynamic_adjoint(
            case=self.dynamic_sol,
            objective=_objective,
            grads_to_compute=GRADS,
            approx_grads=False,
            i_ts_adjoint_range=(1, N_TSTEP - 1),
            initial_trim=CONDITION,
        )[0]
        assert grad.structure.thrust_t is None
        assert grad.aero.cs_ang_t is None
        adj = jnp.sum(grad.structure.m_cs[0] * self.hale.structure.m_cs) + jnp.sum(
            grad.structure.m_lumped[0] * self.hale.structure.m_lumped
        )

        eps = 1e-4
        plus, minus = (
            _fly(1.0 + sign * eps)[3].structure.f_elem[-1, 0, 4] for sign in (1, -1)
        )
        assert jnp.allclose(adj, (plus - minus) / (2 * eps), rtol=2e-3)

    @pytest.mark.parametrize("matrix_free", (True, False))
    def test_contraction_matches_forward_sensitivities(self, matrix_free: bool):
        n_dof = self.hale.structure.n_dof
        key_varphi, key_y = jax.random.split(jax.random.PRNGKey(0))
        seed_varphi = jax.random.normal(key_varphi, (2, n_dof))
        seed_y = jax.random.normal(key_y, (2, 3))
        kwargs = {
            "case": self.static_sol,
            "trim_variables": self.trim_vars,
            "grads_to_compute": GRADS,
            **TRIM,
        }
        d_varphi = self.hale.initial_state_sensitivity(**kwargs)
        sens = self.hale.trim_sensitivity(**kwargs)
        d_y = (
            sens.cs_ang["elevator"],
            sens.thrust["thrust"],
            sens.trim_angles["y"],
        )
        solve_dofs = jnp.array(
            get_solve_dofs(n_dof=n_dof, prescribed_dofs=CONDITION.prescribed_dofs)
        )
        dv = self.hale.get_design_variables(
            case=self.static_sol, grads_to_compute=GRADS
        )

        contracted, _ = self.hale._equilibrium_vjp(
            case=self.static_sol,
            dv=self.hale.get_design_variables(
                case=self.static_sol,
                grads_to_compute=self.hale._trim_ift_grads(GRADS),
            ),
            seed_varphi=seed_varphi,
            horseshoe=False,
            solver_settings=AdjointSolverSettings(matrix_free=matrix_free),
            trim=CONDITION,
            seed_y=seed_y,
        )
        for name in ("k_cs", "m_cs", "m_lumped"):
            columns = self.hale._dv_column_indices(dv, {name})
            expected = seed_varphi[:, solve_dofs] @ d_varphi[
                :, columns
            ] + seed_y @ jnp.stack([getattr(y.structure, name).ravel() for y in d_y])
            actual = getattr(contracted.structure, name).reshape(2, -1)
            assert jnp.linalg.norm(actual - expected) <= 1e-7 * jnp.linalg.norm(
                expected
            )

    def test_dt_gradient_unsupported(self):
        with pytest.raises(NotImplementedError):
            self.hale.dynamic_adjoint(
                case=self.dynamic_sol,
                objective=_objective,
                grads_to_compute=AeroelasticGradsToCompute(
                    aero=AeroGradsToCompute(dt=True)
                ),
            )

    def test_adjoint_trim_matches_finite_difference(self):
        """Adjoint trim from a perturbed orientation recovers the finite difference trim in a few Newton steps."""
        hale = self.hale.with_design_variables(
            orientation_euler=self.hale.structure.orientation_euler
                              + jnp.array((0.0, 0.05, 0.0)),
            skip_checks=True,
        )
        hale.aero.flowfield.relative_motion = True  # undo the release
        static_sol, trim_vars, _ = hale.trim(
            prescribed_dofs=jnp.arange(6),
            **TRIM,
            solver_settings=TrimSolverSettings(
                method="adjoint", f_abs_tolerance=1e-6, relaxation=1.0, max_iter=6
            ),
        )
        f_clamp = static_sol.structure.f_res.ravel()[jnp.array(TRIM["zero_force_dofs"])]
        assert jnp.max(jnp.abs(f_clamp)) < 1e-6
        for name in ("cs_ang", "thrust", "trim_angles"):
            for k, v in getattr(self.trim_vars, name).items():
                assert jnp.allclose(getattr(trim_vars, name)[k], v, rtol=1e-6)
