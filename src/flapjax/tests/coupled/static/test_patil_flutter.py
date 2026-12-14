from __future__ import annotations

import numpy as np
from jax import numpy as jnp

from flapjax.aero.flowfields import ConstantFlowField
from flapjax.models.patil_wing.patil_wing import CHORD, RHO, generate_patil_wing
from flapjax.utils.data_structures import ModalFilter

U_LINEARISE = 32.0
U_SWEEP = jnp.linspace(28.0, 38.0, 11)

# bounds from existing result scatter
U_FLUTTER_BOUNDS = (31.0, 34.0)
OMEGA_FLUTTER_BOUNDS = (20.0, 25.0)


class TestPatilFlutter:
    r"""Flutter onset of the clamped Patil wing against the published results."""

    @classmethod
    def setup_class(cls) -> None:
        wing = generate_patil_wing(
            n_nodes=13,
            m=8,
            m_star=80,
            flowfield=ConstantFlowField(
                u_inf=jnp.array((U_LINEARISE, 0.0, 0.0)),
                rho=RHO,
                relative_motion=True,
            ),
        )
        reference = wing.static_solve(prescribed_dofs=tuple(range(6)), horseshoe=False)
        linear = wing.linearise(reference=reference, skip_checks=True, batch_size=8)
        evals, _ = linear.modal_rescaled(
            velocity=U_SWEEP,
            density=RHO,
            chord=CHORD,
            mode_filter=ModalFilter(
                n_modes=8, freq_range=(0.0, 12.0), damp_range=(-0.6, 0.6)
            ),
        )
        evals = np.asarray(evals)
        zeta = -evals.real / np.abs(evals)
        freq = np.abs(evals.imag) / (2.0 * np.pi)

        # the in-plane mode will always have zero damping
        zeta = np.where(np.abs(zeta) > 1e-8, zeta, np.inf)
        i_vel = np.arange(U_SWEEP.size)
        i_crit = zeta.argmin(axis=1)

        cls.u = np.asarray(U_SWEEP)
        cls.min_zeta = zeta[i_vel, i_crit]
        cls.crit_freq = freq[i_vel, i_crit]

    def test_flutter_speed(self) -> None:
        r"""Flutter onset must sit within the spread of the published results."""
        i = int(np.flatnonzero(self.min_zeta[1:] <= 0.0)[0])
        u_flutter = self.u[i] + (0.0 - self.min_zeta[i]) / (
                self.min_zeta[i + 1] - self.min_zeta[i]
        ) * (self.u[i + 1] - self.u[i])

        assert U_FLUTTER_BOUNDS[0] < u_flutter < U_FLUTTER_BOUNDS[1], (
            f"flutter speed {u_flutter:.1f} m/s outside {U_FLUTTER_BOUNDS} m/s"
        )

    def test_flutter_frequency(self) -> None:
        r"""The flutter mechanism must be the bending-torsion coalescence at around 22.6 rad/s."""
        i = int(np.flatnonzero(self.min_zeta[1:] <= 0.0)[0])
        f_flutter = float(
            np.interp(0.0, -self.min_zeta[i: i + 2], self.crit_freq[i: i + 2])
        )
        omega_flutter = 2.0 * np.pi * f_flutter

        assert OMEGA_FLUTTER_BOUNDS[0] < omega_flutter < OMEGA_FLUTTER_BOUNDS[1], (
            f"flutter frequency {omega_flutter:.2f} rad/s outside {OMEGA_FLUTTER_BOUNDS} rad/s"
        )
