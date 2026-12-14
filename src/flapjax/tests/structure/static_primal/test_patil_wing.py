from __future__ import annotations

import numpy as np
import pytest
from jax import numpy as jnp

from flapjax.models.patil_wing.patil_wing import SEMI_SPAN, generate_patil_wing

# undeformed wing frequencies
FREQS_PATIL = (2.243, 14.056, 31.046, 31.718, 39.356)

# tip vertical displacement and spanwise shortening (m) under a vertical tip force
TIP_LOAD_CASES = [
    pytest.param(False, 25.0, 1.687, -0.107, id="dead_25N"),
    pytest.param(False, 100.0, 5.865, -1.355, id="dead_100N"),
    pytest.param(False, 200.0, 8.993, -3.449, id="dead_200N"),
    pytest.param(True, 25.0, 1.700, -0.109, id="follower_25N"),
    pytest.param(True, 100.0, 6.409, -1.650, id="follower_100N"),
    pytest.param(True, 200.0, 10.754, -5.622, id="follower_200N"),
]


class TestPatilWing:
    r"""Structural response of the clamped Patil wing against the published beam results."""

    def test_natural_frequencies(self) -> None:
        r"""The first five clamped frequencies must match Patil's analytical beam solution."""
        wing = generate_patil_wing(n_nodes=33, m=4, m_star=4)
        reference = wing.structure.reference_configuration(
            use_f_ext_follower=False,
            use_f_ext_dead=False,
            use_f_aero=False,
            use_f_grav=False,
            prescribed_dofs=tuple(range(6)),
        )
        freqs, *_ = wing.structure.modal(case=reference, n_modes=8)
        omega = 2.0 * np.pi * np.asarray(freqs[: len(FREQS_PATIL)])

        assert np.allclose(omega, FREQS_PATIL, rtol=5e-3), (
            f"expected {FREQS_PATIL} rad/s, got {np.array2string(omega, precision=3)}"
        )

    def test_full_span_sections(self) -> None:
        r"""
        The full-span configuration carries the same sections, so clamping it at the centreline must recover the
        same frequencies as the half wing.
        """
        wing = generate_patil_wing(n_nodes=49, m=4, m_star=4, full_span=True)
        mid = wing.structure.n_nodes // 2
        reference = wing.structure.reference_configuration(
            use_f_ext_follower=False,
            use_f_ext_dead=False,
            use_f_aero=False,
            use_f_grav=False,
            prescribed_dofs=tuple(range(6 * mid, 6 * mid + 6)),
        )
        freqs, *_ = wing.structure.modal(case=reference, n_modes=12)
        omega = 2.0 * np.pi * np.asarray(freqs)

        # the full-span model is symmetric, so every cantilever mode appears as a symmetric/antisymmetric pair
        distinct: list[float] = []
        for value in omega:
            if not distinct or abs(value - distinct[-1]) / value > 1e-3:
                distinct.append(float(value))

        assert np.allclose(distinct[: len(FREQS_PATIL)], FREQS_PATIL, rtol=1e-2), (
            f"expected {FREQS_PATIL} rad/s, got "
            f"{np.array2string(np.array(distinct[: len(FREQS_PATIL)]), precision=3)}"
        )

    @pytest.mark.parametrize("follower, load, z_ref, shortening_ref", TIP_LOAD_CASES)
    def test_tip_load(
            self, follower: bool, load: float, z_ref: float, shortening_ref: float
    ) -> None:
        r"""
        Tip displacement and spanwise shortening under dead and follower vertical tip loads.
        """
        wing = generate_patil_wing(n_nodes=17, m=4, m_star=4)
        f_ext = jnp.zeros((wing.structure.n_nodes, 6)).at[-1, 2].set(load)

        result = wing.structure.static_solve(
            prescribed_dofs=jnp.arange(6),
            f_ext_dead=None if follower else f_ext,
            f_ext_follower=f_ext if follower else None,
            load_steps=10,
        )

        z_tip = float(result.x[-1, 2])
        shortening = float(result.x[-1, 1] - SEMI_SPAN)

        assert np.isclose(z_tip, z_ref, rtol=1e-2), (
            f"expected tip displacement {z_ref} m, got {z_tip:.4f} m"
        )
        assert np.isclose(shortening, shortening_ref, rtol=1e-2), (
            f"expected tip shortening {shortening_ref} m, got {shortening:.4f} m"
        )
