from __future__ import annotations

import numpy as np
from jax import numpy as jnp

from flapjax.aero.flowfields import ConstantFlowField
from flapjax.models.goland_wing.goland_wing import CHORD, generate_goland_wing
from flapjax.utils.data_structures import ModalFilter

# the density behind the published three-dimensional results for this wing
RHO = 1.02
U_LINEARISE = 165.0
U_SWEEP = jnp.linspace(150.0, 180.0, 7)

# Three-dimensional aerodynamic models in the literature put flutter onset between 159.5 and 174.2 m/s
U_FLUTTER_BOUNDS = (158.0, 175.0)
F_FLUTTER_BOUNDS = (10.0, 12.0)


class TestGolandFlutter:
    r"""Flutter onset of the Goland wing against the published three-dimensional results."""

    @classmethod
    def setup_class(cls) -> None:
        wing = generate_goland_wing(
            n_nodes=13,
            m=8,
            m_star=40,
            flowfield=ConstantFlowField(
                u_inf=jnp.array((U_LINEARISE, 0.0, 0.0)), rho=RHO, relative_motion=True
            ),
        )
        reference = wing.static_solve(prescribed_dofs=tuple(range(6)), horseshoe=False)
        linear = wing.linearise(reference=reference, skip_checks=True, batch_size=8)

        # at zero incidence without gravity the equilibrium is undeformed at every speed, so a single
        # linearisation rescales exactly onto the whole sweep
        evals, _ = linear.modal_rescaled(
            velocity=U_SWEEP,
            density=RHO,
            chord=CHORD,
            mode_filter=ModalFilter(
                n_modes=6, freq_range=(0.0, 25.0), damp_range=(-0.5, 0.5)
            ),
        )
        evals = np.asarray(evals)
        zeta = -evals.real / np.abs(evals)
        freq = np.abs(evals.imag) / (2.0 * np.pi)

        # the chordwise bending branch carries no aerodynamic force in a flat-plate lattice, so its
        # damping is zero to machine precision and it would dominate the minimum-damping search
        zeta = np.where(np.abs(zeta) > 1e-8, zeta, np.inf)
        i_vel = np.arange(U_SWEEP.size)
        i_crit = zeta.argmin(axis=1)

        cls.u = np.asarray(U_SWEEP)
        cls.min_zeta = zeta[i_vel, i_crit]
        cls.crit_freq = freq[i_vel, i_crit]

    def test_flutter_speed(self) -> None:
        r"""Flutter onset must sit within the spread of the published three-dimensional results."""
        i = int(np.flatnonzero(self.min_zeta[1:] <= 0.0)[0])
        u_flutter = self.u[i] + (0.0 - self.min_zeta[i]) / (
                self.min_zeta[i + 1] - self.min_zeta[i]
        ) * (self.u[i + 1] - self.u[i])

        assert U_FLUTTER_BOUNDS[0] < u_flutter < U_FLUTTER_BOUNDS[1], (
            f"flutter speed {u_flutter:.1f} m/s outside {U_FLUTTER_BOUNDS} m/s"
        )

    def test_flutter_frequency(self) -> None:
        r"""The flutter mechanism must be the bending-torsion coalescence at around 11 Hz."""
        i = int(np.flatnonzero(self.min_zeta[1:] <= 0.0)[0])
        f_flutter = float(np.interp(0.0, -self.min_zeta[i: i + 2], self.crit_freq[i: i + 2]))

        assert F_FLUTTER_BOUNDS[0] < f_flutter < F_FLUTTER_BOUNDS[1], (
            f"flutter frequency {f_flutter:.2f} Hz outside {F_FLUTTER_BOUNDS} Hz"
        )
