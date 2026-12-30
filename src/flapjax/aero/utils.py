from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, overload

import jax
from jax import Array, vmap
from jax import numpy as jnp
from jax.lax import cond

if TYPE_CHECKING:
    from flapjax.aero import AeroCase
from flapjax.algebra.array_utils import ArrayList, neighbour_average, split_to_vertex
from flapjax.algebra.base import finite_difference
from flapjax.algebra.so3 import exp_so3
from flapjax.utils.constants import EPSILON, R_CUTOFF
from flapjax.utils.utils import index_to_arr

type KernelFunction = Callable[[Array, Array], Array]

# function of (alpha, polar_data) -> (cl, cd, cm) for a single surface, where alpha is per-strip.
# Any of the three may be returned as None, which keeps the UVLM's own value for this component
type PolarFunction = Callable[
    [Array, Any], tuple[Array | None, Array | None, Array | None]
]

# Local "spanwise" axis shared by control-surface hinges (add_control_surface) and built-in geometric twist
# (make_rectangular_grid): both are rotations of the local chord/camber (x, z) section about this axis.
HINGE_AXIS_DEFAULT = jnp.array((0.0, 1.0, 0.0))


def make_rectangular_grid(
        m: int,
        n: int,
        chord: Array | float,
        ea: Array | float,
        camber_line: tuple[Array, Array] | None = None,
        twist: Array | float = 0.0,
        quarter_panel_chord_offset: bool = True,
) -> Array:
    r"""
    Create a rectangular aerodynamic grid.
    :param m: Number of panels in the chordwise direction.
    :param n: Number of panels in the spanwise direction.
    :param chord: Surface chord length.
    :param ea: Elastic axis location as fraction of chord.
    :param camber_line: Optional mean camber line as a pair ``(x/c, z/c)`` of equal-length vectors, giving
    the camber-line height at a set of chordwise stations, with ``x/c`` running from 0 (leading edge)
    to 1 (trailing edge). If None (default), the section is a flat plate.
    :param twist: Built-in geometric twist angle in radians, uniform over the whole grid, applied by rotating the
    local chord/camber section about the local spanwise axis (``HINGE_AXIS_DEFAULT``). This is a purely
    aerodynamic incidence offset: unlike a beam's ``y_vector``-defined twist (which only reorients the
    structural cross-section's stiffness/mass axes), it actually changes the panels' angle of attack, since a
    uniform twist produces no curvature for the structural solver to pick up on its own. Default 0 (no twist).
    :param quarter_panel_chord_offset: If True, shift the whole grid by a quarter of one panel's
    chord width towards the trailing edge, placing the panel vertices at the standard VLM offset.
    :return: Local grid points for planar wing, ``(zeta_m, zeta_n, 3)``.
    """

    x_over_c = jnp.linspace(0.0, 1.0, m + 1)
    grid = jnp.zeros((m + 1, n + 1, 3))
    offset = 0.25 * chord / m if quarter_panel_chord_offset else 0.0
    grid = grid.at[..., 0].set((x_over_c * chord - ea * chord + offset)[:, None])
    if camber_line is not None:
        camber_x, camber_z = camber_line
        z_over_c = jnp.interp(x_over_c, camber_x, camber_z)
        grid = grid.at[..., 2].set((z_over_c * chord)[:, None])
    rmat = exp_so3(HINGE_AXIS_DEFAULT * twist)
    grid = jnp.einsum("ij,mnj->mni", rmat, grid)
    return grid


def add_control_surface(
        grid: Array,
        angle: Array,
        m_slice: Array | Sequence[int] | slice,
        n_slice: Array | Sequence[int] | slice,
        hinge_axis: Array = HINGE_AXIS_DEFAULT,
) -> Array:
    r"""
    Add a control surface to a panel grid.
    :param grid: Grid without deflection of this surface, ``(zeta_m, zeta_n, 3)``.
    :param angle: Angle in radians through which the control surface will be deflected.
    :param m_slice: Slice of chordwise strips to include in the control surface.
    :param n_slice: Slice of spanwise strips to include in the control surface.
    :param hinge_axis: Axis of the hinge surface in the local frame, ``(3, )``.
    :return: Deflected aerodynamic grid, ``(zeta_m, zeta_n, 3)``.
    """

    m_slice_arr: Array = index_to_arr(index=m_slice, n_entries=grid.shape[0])
    n_slice_arr: Array = index_to_arr(index=n_slice, n_entries=grid.shape[1])

    # grid for deflected surfaces
    grid_out = grid

    def inner_func(n_idx: Array) -> Array:
        hinge_point = grid[m_slice_arr[0], n_idx, :]  # (3, )

        crv = hinge_axis * angle  # cartesian rotation vector for surface, (3, ).
        rmat = exp_so3(crv)  # rotation matrix for rotating surface

        # transform coordinates to rotate control surface
        return (
                jnp.einsum(
                    "ij,hj->hi",
                    rmat,
                    (grid[m_slice_arr, n_idx, :] - hinge_point[None, :]),
                )
                + hinge_point[None, :]
        )

    # update grid
    return grid_out.at[jnp.ix_(m_slice_arr, n_slice_arr, jnp.arange(3))].set(
        vmap(inner_func, in_axes=0, out_axes=1)(n_slice_arr)
    )


def compute_surf_c(zeta: Array) -> Array:
    r"""
    Compute the colocation points for a given grid of points on a single surface.
    :param zeta: Grid of points, ``(..., zeta_m, zeta_n, 3)``.
    :return: Colocation points, ``(..., m, n, 3)``.
    """
    return neighbour_average(zeta, axes=(-3, -2))


def compute_surf_nc(zeta: Array) -> Array:
    r"""
    Compute the surface normal vectors for a given grid of points on a single surface. These have length equal to the
    area of their corresponding panel.
    :param zeta: Grid of points, ``(..., zeta_m, zeta_n, 3)``.
    :return: Normal vectors, ``(..., m, n, 3)``.
    """
    diag1 = zeta[..., 1:, 1:, :] - zeta[..., :-1, :-1, :]
    diag2 = zeta[..., 1:, :-1, :] - zeta[..., :-1, 1:, :]
    return 0.5 * jnp.cross(diag1, diag2)


def compute_c(zetas: ArrayList) -> ArrayList:
    r"""
    Compute the colocation points for a list of surface grids.
    :param zetas: Grids of points, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :return: Colocation points ``(n_surf ,)(m, n, 3)``.
    """
    return ArrayList([compute_surf_c(zeta) for zeta in zetas])


def compute_nc(zetas: ArrayList) -> ArrayList:
    r"""
    Compute the surface normal vectors for a list of surface grids.
    :param zetas: Grids of points, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :return: Normal vectors ``(n_surf, )(m, n, 3)``.
    """
    return ArrayList([compute_surf_nc(zeta) for zeta in zetas])


def _on_mirror_plane(
        points: Array, mirror_point: Array, mirror_normal: Array, tol: float = EPSILON
) -> Array:
    r"""
    Check whether every point in ``points`` lies on the plane defined by ``mirror_point``/``mirror_normal``.
    :param points: Points to test, ``(..., 3)``.
    :param mirror_point: Point on the plane, ``(3, )``.
    :param mirror_normal: Unit normal of the plane, ``(3, )``.
    :param tol: Absolute distance tolerance.
    :return: Scalar boolean.
    """
    dist = jnp.einsum("...k,k->...", points - mirror_point, mirror_normal)
    return jnp.all(jnp.abs(dist) < tol)


def compute_mirror_edges(
        zeta_b_ref: ArrayList, mirror_point: Array | None, mirror_normal: Array | None
) -> tuple[ArrayList, ArrayList]:
    r"""
    Determine which surfaces have an edge coinciding with a mirror plane.
    :param zeta_b_ref: Reference bound grid coordinates, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param mirror_point: Point on mirror plane, ``(3, )``. If None (together with ``mirror_normal``), no surface
    is considered to have a mirrored edge.
    :param mirror_normal: Normal vector to mirror across, ``(3, )``.
    :return: Per-surface booleans for the low and high spanwise edges, each ``(n_surf, )()``.
    """
    if mirror_point is None or mirror_normal is None:
        not_mirrored = jnp.array(False)
        return (
            ArrayList([not_mirrored for _ in zeta_b_ref]),
            ArrayList([not_mirrored for _ in zeta_b_ref]),
        )
    return (
        ArrayList(
            [
                _on_mirror_plane(zeta[:, 0, :], mirror_point, mirror_normal)
                for zeta in zeta_b_ref
            ]
        ),
        ArrayList(
            [
                _on_mirror_plane(zeta[:, -1, :], mirror_point, mirror_normal)
                for zeta in zeta_b_ref
            ]
        ),
    )


def _mirror_vector(v: Array, mirror_normal: Array) -> Array:
    r"""
    Reflect a vector field direction about a plane with the given unit normal.
    :param v: Vector(s) to reflect, ``(..., 3)``.
    :param mirror_normal: Unit normal of the mirror plane, ``(3, )``.
    :return: Reflected vector(s), ``(..., 3)``.
    """
    dot_n = jnp.einsum("...k,k->...", v, mirror_normal)
    return v - 2.0 * dot_n[..., None] * mirror_normal


def _mirror_ghost_force(
        zeta_b_surf: Array,
        mp_dot_spanwise: Array,
        gamma_spanwise_edge: Array,
        rho: Array,
        v_func: Callable[[Array], Array],
        mirror_point: Array,
        mirror_normal: Array,
        low: bool,
) -> Array:
    r"""
    Force contributed to a spanwise-boundary vertex column by its mirror-image neighbour, i.e. the panel that
    would exist just across a mirror/symmetry plane coincident with that boundary.
    :param zeta_b_surf: Bound grid coordinates for this surface, ``(zeta_m, zeta_n, 3)``.
    :param mp_dot_spanwise: Bound grid velocity at spanwise-filament midpoints, ``(zeta_m, gamma_n, 3)``.
    :param gamma_spanwise_edge: Spanwise bound-vortex strength at the boundary panel, ``(zeta_m, )``.
    :param rho: Flow density.
    :param v_func: Total velocity as a function of coordinate (already mirror-aware).
    :param mirror_point: Point on the mirror plane, ``(3, )``.
    :param mirror_normal: Unit normal of the mirror plane, ``(3, )``.
    :param low: If True, treat the ``n=0`` edge as the mirror boundary; otherwise the ``n=-1`` edge.
    :return: Force to add to the boundary vertex column, ``(zeta_m, 3)``.
    """
    if low:
        boundary_node = zeta_b_surf[:, 0, :]
        inner_node = zeta_b_surf[:, 1, :]
        mp_dot_edge = mp_dot_spanwise[:, 0, :]
    else:
        boundary_node = zeta_b_surf[:, -1, :]
        inner_node = zeta_b_surf[:, -2, :]
        mp_dot_edge = mp_dot_spanwise[:, -1, :]

    ghost_node = mirror_grid(inner_node[:, None, :], mirror_point, mirror_normal)[
        :, 0, :
    ]
    r_ghost = boundary_node - ghost_node if low else ghost_node - boundary_node

    mp_ghost = 0.5 * (boundary_node + ghost_node)
    v_rel_ghost = v_func(mp_ghost[:, None, :])[:, 0, :] - _mirror_vector(
        mp_dot_edge, mirror_normal
    )

    return 0.5 * rho * gamma_spanwise_edge[:, None] * jnp.cross(v_rel_ghost, r_ghost)


def eval_points_batched(
        v_func: Callable[[Array], Array], xs: Sequence[Array]
) -> list[Array]:
    r"""
    Evaluate a velocity function once over several point arrays, rather than once per array, so that its compiled
    kernels are not duplicated per surface.
    :param v_func: Velocity as a function of position, ``(..., 3) -> (..., 3)``.
    :param xs: Point arrays, each ``(..., 3)``.
    :return: Velocities, with the shapes of ``xs``.
    """
    if not len(xs):
        return []
    v = v_func(jnp.concatenate([x.reshape(-1, 3) for x in xs])[None])[0]
    out, start = [], 0
    for x in xs:
        n = x.size // 3
        out.append(v[start: start + n].reshape(x.shape))
        start += n
    return out


def _strip_mid(zeta_surf: Array) -> Array:
    # mid-chord point of each spanwise strip, (n, 3)
    zeta_le = zeta_surf[0, :, :]
    zeta_te = zeta_surf[-1, :, :]
    le_j = 0.5 * (zeta_le[:-1, :] + zeta_le[1:, :])
    te_j = 0.5 * (zeta_te[:-1, :] + zeta_te[1:, :])
    return 0.5 * (le_j + te_j)


def compute_steady_forcing(
        zeta_b: ArrayList,
        zeta_dot_b: ArrayList | None,
        gamma_b: ArrayList,
        gamma_w: ArrayList,
        rho: Array,
        v_func: Callable[[Array], Array],
        v_inputs: ArrayList | None,
        mirror_point: Array | None = None,
        mirror_normal: Array | None = None,
        mirror_edge_low: ArrayList | None = None,
        mirror_edge_high: ArrayList | None = None,
) -> ArrayList:
    r"""
    Calculate steady aerodynamic forcing for all surfaces at specified time step.
    :param zeta_b: Bound grid coordinates, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param zeta_dot_b: Bound grid velocities, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param gamma_b: Bound grid circulation, ``(n_surf, )(m, n)``
    :param gamma_w: Wake grid circulation, ``(n_surf, )(m, n)``
    :param rho: Flow field density.
    :param v_func: Total velocity as a function of coordinate.
    :param v_inputs: Additive inputs for total velocity on bound grid vertex, used for the linear solver for custom
    perturbations.
    :param mirror_point: Point on mirror plane, ``(3, )``.
    :param mirror_normal: Normal vector to mirror across, ``(3, )``.
    :param mirror_edge_low: Per-surface booleans marking whether that surface's ``n=0`` edge lies on the mirror
    plane, ``(n_surf, )()``.
    :param mirror_edge_high: As ``mirror_edge_low``, for the ``n=-1`` edge.
    """

    has_mirror = mirror_point is not None and mirror_normal is not None
    if has_mirror and (mirror_edge_low is None or mirror_edge_high is None):
        raise ValueError(
            "mirror_edge_low/mirror_edge_high must be provided (e.g. via compute_mirror_edges) "
            "whenever mirror_point/mirror_normal are given."
        )
    f_steady = ArrayList([])

    zeta_dot_bs_: list[Array | None] = [None] * len(zeta_b)
    if zeta_dot_b is not None:
        zeta_dot_bs_ = list(zeta_dot_b)

    if v_inputs is None:
        v_inputs_ = [None] * len(zeta_b)
    else:
        v_inputs_ = v_inputs

    mirror_edge_low_ = (
        mirror_edge_low if mirror_edge_low is not None else [None] * len(zeta_b)
    )
    mirror_edge_high_ = (
        mirror_edge_high if mirror_edge_high is not None else [None] * len(zeta_b)
    )

    # midpoints of every surface, (gamma_m, gamma_n+1, 3) chordwise and (gamma_m+1, gamma_n, 3) spanwise
    mps = [
        mp
        for z in zeta_b
        for mp in (neighbour_average(z, axes=0), neighbour_average(z, axes=1))
    ]
    v_mps = eval_points_batched(v_func, mps)

    for i_surf, (
            zeta_b_surf,
            zeta_dot_b_surf,
            gamma_b_surf,
            gamma_w_surf,
            v_input_surf,
            on_plane_low,
            on_plane_high,
    ) in enumerate(
        zip(
            zeta_b,
            zeta_dot_bs_,
            gamma_b,
            gamma_w,
            v_inputs_,
            mirror_edge_low_,
            mirror_edge_high_,
        )
    ):
        assert zeta_dot_b_surf is not None

        mp_dot_chordwise = neighbour_average(
            zeta_dot_b_surf, axes=0
        )  # (gamma_m, gamma_n+1, 3)
        mp_dot_spanwise = neighbour_average(
            zeta_dot_b_surf, axes=1
        )  # (gamma_m+1, gamma_n, 3)

        # relative flow velocities at midpoints
        v_rel_chordwise = (
                v_mps[2 * i_surf] - mp_dot_chordwise
        )  # (gamma_m, gamma_n+1, 3)
        v_rel_spanwise = (
                v_mps[2 * i_surf + 1] - mp_dot_spanwise
        )  # (gamma_m+1, gamma_n, 3)

        # add any input_ velocities
        if v_input_surf is not None:
            v_rel_chordwise += neighbour_average(v_input_surf, axes=0)
            v_rel_spanwise += neighbour_average(v_input_surf, axes=1)

        # equivalent strengths of filaments
        gamma_chordwise = jnp.zeros(
            v_rel_chordwise.shape[:-1]
        )  # (gamma_m, gamma_n+1, 3)
        gamma_chordwise = gamma_chordwise.at[:, :-1].set(gamma_b_surf)
        gamma_chordwise = gamma_chordwise.at[:, 1:].add(-gamma_b_surf)
        gamma_spanwise = jnp.zeros(v_rel_spanwise.shape[:-1])  # (gamma_m+1, gamma_n, 3)
        gamma_spanwise = gamma_spanwise.at[:-1, :].set(-gamma_b_surf)
        gamma_spanwise = gamma_spanwise.at[1:, :].add(gamma_b_surf)

        # add first wake gamma
        if gamma_w_surf.shape[0] > 0:
            gamma_spanwise = gamma_spanwise.at[-1, :].add(-gamma_w_surf[0, :])

        if has_mirror:
            assert mirror_point is not None and mirror_normal is not None
            # a spanwise edge lying exactly on the mirror plane carries no shed trailing vortex
            gamma_chordwise = gamma_chordwise.at[:, 0].set(
                jnp.where(on_plane_low, 0.0, gamma_chordwise[:, 0])
            )
            gamma_chordwise = gamma_chordwise.at[:, -1].set(
                jnp.where(on_plane_high, 0.0, gamma_chordwise[:, -1])
            )

        # filament vectors (from zeta_b_fil, which may differ from the midpoint geometry)
        r_chordwise = (
                zeta_b_surf[1:, :, :] - zeta_b_surf[:-1, :, :]
        )  # (gamma_m, gamma_n+1, 3)
        r_spanwise = (
                zeta_b_surf[:, 1:, :] - zeta_b_surf[:, :-1, :]
        )  # (gamma_m+1, gamma_n, 3)

        # forces from each set of filaments
        f_chordwise = rho * jnp.einsum(
            "ij,ijk->ijk",
            gamma_chordwise,
            jnp.cross(v_rel_chordwise, r_chordwise),
        )  # (gamma_m, gamma_n+1, 3)
        f_spanwise = rho * jnp.einsum(
            "ij,ijk->ijk", gamma_spanwise, jnp.cross(v_rel_spanwise, r_spanwise)
        )  # (gamma_m+1, gamma_n, 3)

        f_surf = split_to_vertex(f_chordwise, 0) + split_to_vertex(
            f_spanwise, 1
        )  # (gamma_m+1, gamma_n+1, 3)

        if has_mirror:
            assert mirror_point is not None and mirror_normal is not None
            # a spanwise edge on the mirror plane is shared with the image surface, and should receive the force from
            # the image's bound vortex
            f_ghost_low = _mirror_ghost_force(
                zeta_b_surf=zeta_b_surf,
                mp_dot_spanwise=mp_dot_spanwise,
                gamma_spanwise_edge=gamma_spanwise[:, 0],
                rho=rho,
                v_func=v_func,
                mirror_point=mirror_point,
                mirror_normal=mirror_normal,
                low=True,
            )
            f_surf = f_surf.at[:, 0, :].add(jnp.where(on_plane_low, f_ghost_low, 0.0))

            f_ghost_high = _mirror_ghost_force(
                zeta_b_surf=zeta_b_surf,
                mp_dot_spanwise=mp_dot_spanwise,
                gamma_spanwise_edge=gamma_spanwise[:, -1],
                rho=rho,
                v_func=v_func,
                mirror_point=mirror_point,
                mirror_normal=mirror_normal,
                low=False,
            )
            f_surf = f_surf.at[:, -1, :].add(
                jnp.where(on_plane_high, f_ghost_high, 0.0)
            )

        f_steady.append(f_surf)
    return f_steady


def strip_sum(f_surf: Array) -> Array:
    r"""
    Sum vertex forcing onto spanwise strips so that the strip totals add back up to the surface total.

    :param f_surf: Vertex forcing for one surface, ``(zeta_m, zeta_n, 3)``.
    :return: Per-strip force, ``(n, 3)`` with ``n = zeta_n - 1``.
    """
    return strip_distribute(f_surf).sum(axis=0)


def strip_mid_value(field: Array) -> Array:
    r"""
    Value of a vertex field at each strip's midpoint, averaged over the four bounding corners in the same way the
    strip centre itself is built from the grid.

    :param field: Vertex-valued field for one surface, ``(zeta_m, zeta_n, 3)``.
    :return: Per-strip midpoint value, ``(n, 3)`` with ``n = zeta_n - 1``.
    """
    le = 0.5 * (field[0, :-1, :] + field[0, 1:, :])
    te = 0.5 * (field[-1, :-1, :] + field[-1, 1:, :])
    return 0.5 * (le + te)


def strip_distribute(f_surf: Array) -> Array:
    r"""
    Attribute vertex forcing to spanwise strips, keeping the chordwise axis resolved.

    :param f_surf: Vertex forcing for one surface, ``(zeta_m, zeta_n, 3)``.
    :return: Per-strip forcing at each chordwise station, ``(zeta_m, n, 3)`` with ``n = zeta_n - 1``.
    """
    f_strip = neighbour_average(f_surf, axes=1)  # (zeta_m, n, 3)
    f_strip = f_strip.at[:, 0, :].add(0.5 * f_surf[:, 0, :])
    f_strip = f_strip.at[:, -1, :].add(0.5 * f_surf[:, -1, :])
    return f_strip


def strip_alpha(
        zeta_b: ArrayList,
        f_steady: ArrayList,
        v_func: Callable[[Array], Array],
        rho: Array,
        beta: Array,
        zeta_b_dot: ArrayList | None = None,
) -> ArrayList:
    r"""
    Compute the per-strip effective angle of attack from the UVLM sectional forcing. For each spanwise strip, the strip
    total force is projected onto the local lift direction to obtain the strip lift coefficient. The angle of attack is
    found by using a Prandtl-Glauert-corrected lift slope of ``2 * pi / beta``, since
    ``f_steady`` already reflects any compressibility correction applied to the circulation.

    :param zeta_b: Bound grid coordinates, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param f_steady: Steady forcing, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param v_func: Reference velocity as a function of position, ``(..., 3) -> (..., 3)``.
    :param rho: Flow density.
    :param beta: Prandtl-Glauert compressibility factor, ``()``.
    :param zeta_b_dot: Optional bound grid vertex velocities, ``(n_surf, )(zeta_m, zeta_n, 3)``. When given, the
        strip reference velocity is the air velocity relative to the surface.
    :return: Per-surface strip angle of attack, ``(n_surf, )(n_strip,)``.
    """
    alphas = ArrayList([])
    zeta_b_dot_ = zeta_b_dot if zeta_b_dot is not None else [None] * len(zeta_b)
    v_refs = eval_points_batched(v_func, [_strip_mid(z) for z in zeta_b])
    for zeta_surf, f_surf, zd_surf, v_ref_surf in zip(
            zeta_b, f_steady, zeta_b_dot_, v_refs
    ):
        # find mid-panel chord length
        zeta_le = zeta_surf[0, :, :]
        zeta_te = zeta_surf[-1, :, :]
        le_j = 0.5 * (zeta_le[:-1, :] + zeta_le[1:, :])
        te_j = 0.5 * (zeta_te[:-1, :] + zeta_te[1:, :])

        chord_vec = te_j - le_j  # (n, 3)
        c_len = jnp.linalg.norm(chord_vec, axis=-1)  # (n)

        span_vec = 0.5 * (
                (zeta_le[1:, :] + zeta_te[1:, :]) - (zeta_le[:-1, :] + zeta_te[:-1, :])
        )  # (n, 3)
        b_len = jnp.linalg.norm(span_vec, axis=-1)  # (n)
        e_s = span_vec / b_len[:, None]  # unit vector in span direction

        # air velocity relative to the surface at mid-strip
        v_ref = v_ref_surf
        if zd_surf is not None:
            v_ref -= strip_mid_value(zd_surf)
        v_mag2 = jnp.sum(v_ref * v_ref, axis=-1)

        # Guarded for a strip with no flow over it, which returns zero incidence
        e_l_vec = jnp.cross(v_ref, e_s)  # vector in lift direction
        e_l_mag = jnp.linalg.norm(e_l_vec, axis=-1, keepdims=True)
        e_l_ok = e_l_mag > EPSILON
        e_l = jnp.where(e_l_ok, e_l_vec / jnp.where(e_l_ok, e_l_mag, 1.0), 0.0)

        f_strip = strip_sum(f_surf)
        q = 0.5 * rho * v_mag2

        # correct from 2 pi / beta lift slope to custom input
        denom = q * c_len * b_len
        denom_ok = jnp.abs(denom) > EPSILON
        cl_uvlm = jnp.where(
            denom_ok,
            jnp.sum(f_strip * e_l, axis=-1) / jnp.where(denom_ok, denom, 1.0),
            0.0,
        )
        alphas.append(cl_uvlm * beta / (2.0 * jnp.pi))
    return alphas


def apply_polar_correction(
        zeta_b: ArrayList,
        f_steady: ArrayList,
        v_func: Callable[[Array], Array],
        rho: Array,
        beta: Array,
        polar_data: Sequence[Any | None],
        polar_function: Sequence[PolarFunction | None],
        alpha: ArrayList | None = None,
        zeta_b_dot: ArrayList | None = None,
) -> tuple[ArrayList, ArrayList, ArrayList, ArrayList, ArrayList]:
    r"""
    Replace UVLM strip forcing with a sectional force built from tabulated airfoil polars. This method uses the UVLM to
    compute the strip-wise angles of attack, before obtaining the new forces from the passed polar databases.

    For each surface where a polar database is provided, and for each spanwise strip, we firstly compute the strip
    forcing in the global frame. This forcing can then be converted into the local strip coordinate frame. We
    compute the velocity at the mid-strip point, from which we can calculate the lift coefficient. By assuming a
    Prandtl-Glauert-corrected ``2*pi/beta`` potential flow lift slope, we can correct the forcing from
    ``polar_function``'s output for lift, drag and moment. To correct the output, we distribute the forcing back onto
    the grid in a way which satisfies the moment and force balance.
    :param zeta_b: Bound grid coordinates, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param f_steady: Steady vertex forcing, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param v_func: Reference velocity as a function of position, ``(..., 3) -> (..., 3)``.
    :param rho: Flow density.
    :param beta: Prandtl-Glauert compressibility factor, ``()``.
    :param polar_data: Per-surface polar database, length ``n_surf``. Each entry is either ``None`` (no
        correction for that surface) or an arbitrary data structure.
    :param polar_function: Per-surface function mapping ``(alpha, polar_data) -> (cl, cd, cm)`` about the
        quarter-chord, length ``n_surf``,  where it expects database of the same type as the corresponding entry in
        ``polar_data``. Set to ``None`` for surfaces with no polar correction. Any individual coefficient may also
        be returned as ``None``, keeping the UVLM's own value for that component. A kept ``cm`` is scaled by
        ``cl / cl_uvlm`` so the moment matches the lift applied; a kept ``cd`` is not.
    :param alpha: Optional precomputed per-strip angle of attack, ``(n_surf, )(n_strip,)``. If
        ``None``, computed internally.
    :param zeta_b_dot: Optional bound grid vertex velocities, ``(n_surf, )(zeta_m, zeta_n, 3)``, used to reference
        lift and drag to the air velocity relative to the surface.
    :return: Corrected vertex forcing, ``(n_surf, )(zeta_m, zeta_n, 3)``; per-strip lift scale factors,
        ``(n_surf, )(n, )``, which can be used to scale the circulation strengths if requested; and the
        per-strip lift, drag and moment coefficients sampled from the polars, ``(n_surf, )(n, )`` each.
    """
    if alpha is None:
        # compute the angles of attack for each strip if not passed
        alpha = strip_alpha(
            zeta_b=zeta_b,
            f_steady=f_steady,
            v_func=v_func,
            rho=rho,
            beta=beta,
            zeta_b_dot=zeta_b_dot,
        )
    zeta_b_dot_ = zeta_b_dot if zeta_b_dot is not None else [None] * len(zeta_b)

    f_out = ArrayList([])
    lift_scale_out = ArrayList([])
    cl_out = ArrayList([])
    cd_out = ArrayList([])
    cm_out = ArrayList([])
    i_corrected = [i for i, d in enumerate(polar_data) if d is not None]
    v_refs = dict(
        zip(i_corrected, eval_points_batched(v_func, [_strip_mid(zeta_b[i]) for i in i_corrected]))
    )
    for i_surf, (zeta_surf, f_surf, database, func, alpha_surf, zd_surf) in enumerate(
            zip(zeta_b, f_steady, polar_data, polar_function, alpha, zeta_b_dot_)
    ):
        n = zeta_surf.shape[1] - 1

        if database is None:
            # no correction to apply
            f_out.append(f_surf)
            lift_scale_out.append(jnp.ones(n))
            cl_out.append(2.0 * jnp.pi * alpha_surf / beta)
            cd_out.append(jnp.zeros(n))
            cm_out.append(jnp.zeros(n))
            continue

        zeta_m = zeta_surf.shape[0]
        m = zeta_m - 1

        # find leading and trailing edges of centre of strip
        zeta_le = zeta_surf[0, :, :]
        zeta_te = zeta_surf[-1, :, :]
        le_j = 0.5 * (zeta_le[:-1, :] + zeta_le[1:, :])
        te_j = 0.5 * (zeta_te[:-1, :] + zeta_te[1:, :])

        chord_vec = te_j - le_j
        c_len = jnp.linalg.norm(chord_vec, axis=-1)  # chord of strips, (n, ).
        e_c = chord_vec / c_len[:, None]  # unit vector in chordwise direction, (n, 3)

        span_vec = 0.5 * (
                (zeta_le[1:, :] + zeta_te[1:, :]) - (zeta_le[:-1, :] + zeta_te[:-1, :])
        )
        b_len = jnp.linalg.norm(span_vec, axis=-1)  # span of strips, (n, ).
        e_s = span_vec / b_len[:, None]  # unit vector in spanwise direction, (n, 3)

        e_n = jnp.cross(e_c, e_s)
        e_n /= jnp.linalg.norm(
            e_n, axis=-1, keepdims=True
        )  # unit vector in normal direction, (n, 3)

        # air velocity relative to the surface at mid-strip
        v_ref = v_refs[i_surf]
        if zd_surf is not None:
            v_ref -= strip_mid_value(zd_surf)
        v_mag2 = jnp.sum(v_ref * v_ref, axis=-1)
        v_mag = jnp.sqrt(v_mag2)
        q = 0.5 * rho * v_mag2

        # Guarded, a strip with no flow over it otherwise divides by zero
        e_l_vec = jnp.cross(v_ref, e_s)
        e_l_mag = jnp.linalg.norm(e_l_vec, axis=-1, keepdims=True)
        e_l_ok = e_l_mag > EPSILON
        e_l = jnp.where(e_l_ok, e_l_vec / jnp.where(e_l_ok, e_l_mag, 1.0), 0.0)

        v_ok = v_mag[:, None] > EPSILON
        e_d = jnp.where(v_ok, v_ref / jnp.where(v_ok, v_mag[:, None], 1.0), 0.0)

        # A zero-q strip carries no force, so we guard
        qcb = q * c_len * b_len
        qcb_ok = jnp.abs(qcb) > EPSILON
        qcb_safe = jnp.where(qcb_ok, qcb, 1.0)

        # sample the polar database via this surface's evaluation function
        assert func is not None
        cl_p, cd_p, cm_p = func(alpha_surf, database)

        cl_uvlm = 2.0 * jnp.pi * alpha_surf / beta
        if cl_p is None:
            cl_p = cl_uvlm
        cm_passthrough = cm_p is None
        if cd_p is None or cm_p is None:
            # the UVLM's own strip resultants, attributed with the edge columns at full weight
            f_chord = strip_distribute(f_surf)  # (zeta_m, n, 3)
            if cd_p is None:
                # streamwise component, which is where the UVLM's induced drag lives
                cd_p = jnp.where(
                    qcb_ok, jnp.sum(f_chord.sum(axis=0) * e_d, axis=-1) / qcb_safe, 0.0
                )
            if cm_p is None:
                # pitching moment about the quarter chord, resolved about the spanwise axis, which
                # is the axis the forcing couple below acts about. The spanwise offset between a
                # promoted edge column and the strip midline contributes nothing to this component.
                r_chord = neighbour_average(zeta_surf, axes=1)  # (zeta_m, n, 3)
                qc_point = le_j + 0.25 * chord_vec  # (n, 3)
                m_strip = jnp.cross(r_chord - qc_point[None, :, :], f_chord).sum(axis=0)
                cm_p = jnp.where(
                    qcb_ok, jnp.sum(m_strip * e_s, axis=-1) / (qcb_safe * c_len), 0.0
                )

        # lift scale factor cl_polar / cl_uvlm with cl_uvlm = 2 pi alpha / beta
        lift_scale = jnp.where(jnp.abs(cl_uvlm) > EPSILON, cl_p / cl_uvlm, 1.0)

        if cm_passthrough:
            cm_p *= lift_scale

        lift_scale_out.append(lift_scale)
        cl_out.append(cl_p)
        cd_out.append(cd_p)
        cm_out.append(cm_p)
        f_lump = qcb[:, None] * (cl_p[:, None] * e_l + cd_p[:, None] * e_d)
        f_couple = (qcb * cm_p)[:, None] * e_n  # rotate back into normal direction

        # chordwise triangular weights placing the lumped force at c/4
        chord_fracs = jnp.linspace(0.0, 1.0, zeta_m)
        w_chord = jnp.clip(1.0 - jnp.abs(chord_fracs - 0.25) * m, 0.0, 1.0)

        f_corrected = jnp.zeros_like(f_surf)

        # split force across the two bounding spanwise vertex columns
        lump_contrib = 0.5 * w_chord[:, None, None] * f_lump[None, :, :]
        f_corrected = f_corrected.at[:, :-1, :].add(lump_contrib)
        f_corrected = f_corrected.at[:, 1:, :].add(lump_contrib)

        # correct for moment with LE/TE opposing forces
        couple_contrib = 0.5 * f_couple
        f_corrected = f_corrected.at[0, :-1, :].add(couple_contrib)
        f_corrected = f_corrected.at[0, 1:, :].add(couple_contrib)
        f_corrected = f_corrected.at[-1, :-1, :].add(-couple_contrib)
        f_corrected = f_corrected.at[-1, 1:, :].add(-couple_contrib)

        f_out.append(f_corrected)

    return f_out, lift_scale_out, cl_out, cd_out, cm_out


def propagate_surf_wake(
        gamma_b_nm1: Array,
        gamma_w_nm1: Array,
        zeta_b_n: Array,
        zeta_w_nm1: Array,
        delta_w: Array | None,
        v_func: Callable[[Array], Array],
        dt: Array,
        frozen_wake: bool,
        linearise_variable_wake: bool = False,
) -> tuple[Array | None, Array]:
    r"""
    Convect the wake at some given velocity for a single surface from timestep n-1 to timestep n. This step includes
    convection from the trailing edge and culling the downstream data.
    :param gamma_b_nm1: Bound circulation at time step n-1, ``(m, n)``.
    :param gamma_w_nm1: Wake circulation at time step n-1, ``(m_star, n)``.
    :param zeta_b_n: Bound grid at time step n, ``(zeta_m, zeta_n, 3)``.
    :param zeta_w_nm1: Wake grid at time step n-1, ``(zeta_m_star, zeta_n, 3)``.
    :param delta_w: Desired wake discretisation, ``(zeta_m_star, 3)``, or None for uniform.
    :param v_func: Function that computes the velocity as a function of coordinate, ``(3, )`` -> ``(3, )``.
    :param dt: Time step length.
    :param frozen_wake: If true, the grid stays constant with time. Used in the linearised case.
    :param linearise_variable_wake: If true, block gradients through the arc-length computation so that
        the re-discretisation is treated as a linear operator when differentiated.
    :return: New wake grid and circulation, ``(zeta_m_star, zeta_n, 3)``, ``(m_star, n)``.
    """

    # trailing edge positions and circulations
    zeta_te = zeta_b_n[-1, ...]  # (zeta_n, 3)
    gamma_te = gamma_b_nm1[-1, ...]  # (gamma_n)

    # variable wake discretisation also depends on the final element
    if delta_w is not None:
        zeta_base = zeta_w_nm1  # (zeta_w_m, zeta_n, 3)
        gamma_base = gamma_w_nm1  # (gamma_w_m, gamma_n)
    else:
        zeta_base = zeta_w_nm1[:-1, ...]  # (zeta_w_m - 1, zeta_n, 3)
        gamma_base = gamma_w_nm1[:-1, ...]  # (gamma_w_m - 1, gamma_n)

    # values at t=n+1 before re-discretisation
    gamma_w_n = jnp.concatenate(
        (gamma_te[None, ...], gamma_base), axis=0
    )  # (gamma_w_m+1 | gamma_w_m, gamma_n)

    # if the wake is free, this should be embedded here
    v = v_func(zeta_base)  # (zeta_w_m | zeta_w_m-1, zeta_n, 3)

    # wake coordinates at t=n+1 before re-discretisation
    zeta_w_n = jnp.concatenate(
        (zeta_te[None, :, :], zeta_base + dt * v), axis=0
    )  # (zeta_w_m+1 | zeta_w_m, zeta_n, 3)

    if delta_w is not None:
        # streamline coordinates before re-discretisation
        s_zeta_w = jnp.concatenate(
            (
                jnp.zeros((1, zeta_te.shape[0])),  # (1, zeta_n)
                jnp.cumsum(
                    jnp.linalg.norm(
                        zeta_w_n[1:, ...] - zeta_w_n[:-1, ...], axis=-1
                    ),  # (zeta_w_m+1, zeta_n)
                    axis=0,
                ),  # (zeta_w_m, zeta_n)
            ),
            axis=0,
        )  # distance along each wake filament for each point (zeta_w_m + 1, zeta_n]

        if linearise_variable_wake:
            s_zeta_w = jax.lax.stop_gradient(s_zeta_w)

        # consider gamma to be at midpoints of zeta
        s_gamma_w = neighbour_average(s_zeta_w, axes=(0, 1))

        # vertex coordinates along desired discretised streamline, (m_star + 1)
        s_zeta_w_discretisation = jnp.concatenate((jnp.zeros(1), jnp.cumsum(delta_w)))

        # midpoint coordinates along desired discretised streamline, (m_star)
        s_gamma_w_discretisation = neighbour_average(s_zeta_w_discretisation, axes=(0,))

        # re-discretise coordinates onto desired grid
        zeta_w_n = vmap(
            vmap(jnp.interp, in_axes=(None, 0, 0), out_axes=1),
            in_axes=(None, None, 1),
            out_axes=2,
        )(
            s_zeta_w_discretisation, s_zeta_w.T, jnp.transpose(zeta_w_n, (1, 2, 0))
        )  # (zeta_w_m, zeta_n, 3)

        # re-discretise gamma onto desired grid
        gamma_w_n = vmap(jnp.interp, in_axes=(None, 0, 0), out_axes=1)(
            s_gamma_w_discretisation, s_gamma_w.T, gamma_w_n.T
        )  # (zeta_w_m, zeta_n, 3)

    # logic for edge case where there is no wake
    if gamma_w_nm1.size == 0:
        gamma_w_n = jnp.zeros_like(gamma_w_nm1)

    if frozen_wake:
        return None, gamma_w_n
    else:
        return zeta_w_n, gamma_w_n


@overload
def propagate_wake(
        gamma_b_nm1: ArrayList,
        gamma_w_nm1: ArrayList,
        zeta_b_n: ArrayList,
        zeta_w_nm1: ArrayList,
        delta_w: Sequence[Array | None],
        v_func: Callable[[Array], Array],
        dt: Array,
        frozen_wake: Literal[True],
        linearise_variable_wake: bool,
) -> tuple[None, ArrayList]: ...


@overload
def propagate_wake(
        gamma_b_nm1: ArrayList,
        gamma_w_nm1: ArrayList,
        zeta_b_n: ArrayList,
        zeta_w_nm1: ArrayList,
        delta_w: Sequence[Array | None],
        v_func: Callable[[Array], Array],
        dt: Array,
        frozen_wake: Literal[False],
        linearise_variable_wake: bool,
) -> tuple[ArrayList, ArrayList]: ...


def propagate_wake(
        gamma_b_nm1: ArrayList,
        gamma_w_nm1: ArrayList,
        zeta_b_n: ArrayList,
        zeta_w_nm1: ArrayList,
        delta_w: Sequence[Array | None],
        v_func: Callable[[Array], Array],
        dt: Array,
        frozen_wake: bool,
        linearise_variable_wake: bool = False,
) -> tuple[ArrayList | None, ArrayList]:
    r"""
    Convect the wake for all surfaces.
    :param gamma_b_nm1: Bound circulation at time step n-1, ``(n_surf, )(m, n)``.
    :param gamma_w_nm1: Wake circulation at time step n-1, ``(n_surf, )(m_star, n)``.
    :param zeta_b_n: Bound grid at time step n, ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param zeta_w_nm1: Wake grid at time step n-1, ``(n_surf, )(zeta_m_star, zeta_n, 3)``.
    :param delta_w: Desired wake discretisation, ``(n_surf, )(zeta_m_star, 3)`` or None for uniform.
    :param v_func: Function that computes the velocity, ``(3, )`` -> ``(3, )``.
    :param dt: Time step length.
    :param frozen_wake: If true, the grid stays constant with time, useful in the linearised case.
    :param linearise_variable_wake: If true, block gradients through the arc-length computation so that
        the re-discretisation is treated as a linear operator when differentiated with jax.jvp.
    :return: New wake grid and circulation, ``(n_surf, )(zeta_m_star, zeta_n, 3)``, ``(n_surf, )(m_star, n)``.
    """

    n_surf = len(gamma_b_nm1)
    zeta_w_n: ArrayList | None = ArrayList([]) if not frozen_wake else None
    gamma_w_n = ArrayList([])

    # convection velocity of every surface's wake in one evaluation, at the same points propagate_surf_wake samples
    v_bases = eval_points_batched(
        v_func,
        [
            zeta_w_nm1[i] if delta_w[i] is not None else zeta_w_nm1[i][:-1, ...]
            for i in range(n_surf)
        ],
    )

    for i_surf in range(n_surf):
        surf_zeta_w, surf_gamma_w = propagate_surf_wake(
            gamma_b_nm1=gamma_b_nm1[i_surf],
            gamma_w_nm1=gamma_w_nm1[i_surf],
            zeta_b_n=zeta_b_n[i_surf],
            zeta_w_nm1=zeta_w_nm1[i_surf],
            delta_w=delta_w[i_surf],
            v_func=lambda _x, v_=v_bases[i_surf]: v_,
            dt=dt,
            frozen_wake=frozen_wake,
            linearise_variable_wake=linearise_variable_wake,
        )
        if zeta_w_n is not None:
            assert surf_zeta_w is not None
            zeta_w_n.append(surf_zeta_w)
        gamma_w_n.append(surf_gamma_w)
    return zeta_w_n, gamma_w_n


def biot_savart(x: Array, y: Array) -> Array:
    r"""
    Biot-Savart kernel without any smoothing or cutoff.
    :param x: Target point, ``(3, )``.
    :param y: Filament endpoints, ``(2, 3)``.
    :return: Influence at target point, ``(3, )``.
    """
    r0 = y[1, :] - y[0, :]
    r1 = x - y[0, :]
    r2 = x - y[1, :]
    r1_x_r2 = jnp.cross(r1, r2)
    diff_r = r1 / jnp.linalg.norm(r1) - r2 / jnp.linalg.norm(r2)
    return r1_x_r2 / (jnp.inner(r1_x_r2, r1_x_r2) * 4.0 * jnp.pi) * jnp.dot(r0, diff_r)


def make_unit_epsilon(r: Array) -> Array:
    r"""
    Differentiable function to obtain a unit vector that is defined for all ``r``. As ``r`` -> 0, the output approaches
    zero instead of being undefined. Autodiff of this form matches a custom JVP to floating-point noise but transposes
    to a much cheaper VJP under reverse-mode.
    :param r: Vector to be normalised, ``(3, )``.
    :return: Unit vector, ``(3, )``.
    """
    return r / jnp.sqrt(jnp.sum(r ** 2) + EPSILON ** 2)


def biot_savart_epsilon(x: Array, y: Array) -> Array:
    r"""
    Biot-Savart kernel with epsilon term added to remove singularity.

    :param x: Target point, ``(3, )``.
    :param y: Filament endpoints, ``(2, 3)``.
    :return: Influence at target point, ``(3, )``.
    """
    r0 = y[1, :] - y[0, :]
    r1 = x - y[0, :]
    r2 = x - y[1, :]
    inv_n1 = jax.lax.rsqrt(jnp.sum(r1 * r1) + EPSILON * EPSILON)
    inv_n2 = jax.lax.rsqrt(jnp.sum(r2 * r2) + EPSILON * EPSILON)
    diff_r = r1 * inv_n1 - r2 * inv_n2
    r1_x_r2 = jnp.cross(r1, r2)
    r0_sq = jnp.sum(r0 * r0)
    denom = jnp.sum(r1_x_r2 * r1_x_r2) + EPSILON * r0_sq * r0_sq
    return r1_x_r2 * (jnp.dot(r0, diff_r) / (4.0 * jnp.pi * denom))


def biot_savart_epsilon_batched(x: Array, y: Array) -> tuple[Array, Array, Array]:
    r"""
    :func:`biot_savart_epsilon` for every target-filament pair, held as separate components so that the compiled loops
    vectorise.
    :param x: Target points, ``(n_x, 3)``.
    :param y: Filament endpoints, ``(n_fil, 2, 3)``.
    :return: Influence components, ``(3, )(n_x, n_fil)``.
    """
    x0, x1, x2 = (x[:, None, i] for i in range(3))
    a0, a1, a2 = (y[:, 0, i] for i in range(3))
    b0, b1, b2 = (y[:, 1, i] for i in range(3))
    l0, l1, l2 = b0 - a0, b1 - a1, b2 - a2
    p0, p1, p2 = x0 - a0, x1 - a1, x2 - a2
    q0, q1, q2 = x0 - b0, x1 - b1, x2 - b2
    inv_p = jax.lax.rsqrt(p0 * p0 + p1 * p1 + p2 * p2 + EPSILON * EPSILON)
    inv_q = jax.lax.rsqrt(q0 * q0 + q1 * q1 + q2 * q2 + EPSILON * EPSILON)
    c0 = p1 * q2 - p2 * q1
    c1 = p2 * q0 - p0 * q2
    c2 = p0 * q1 - p1 * q0
    l_sq = l0 * l0 + l1 * l1 + l2 * l2
    denom = c0 * c0 + c1 * c1 + c2 * c2 + EPSILON * l_sq * l_sq
    dot = (
            l0 * (p0 * inv_p - q0 * inv_q)
            + l1 * (p1 * inv_p - q1 * inv_q)
            + l2 * (p2 * inv_p - q2 * inv_q)
    )
    s = dot / (4.0 * jnp.pi * denom)
    return c0 * s, c1 * s, c2 * s


def biot_savart_cutoff(x: Array, y: Array) -> Array:
    r"""
    Biot-Savart kernel with truncation radius to remove singularity.
    :param x: Target point, ``(3, )``.
    :param y: Filament endpoints, ``(2, 3)``.
    :return: Influence at target point, ``(3, )``.
    """
    r0 = y[1, :] - y[0, :]
    r1 = x - y[0, :]
    r2 = x - y[1, :]

    sm = jnp.inner(r0, r1) / jnp.inner(r0, y[1, :] - y[0, :])
    m = y[0, :] + sm * (y[1, :] - y[0, :])
    r = jnp.linalg.norm(x - m)  # radial distance

    def _kernel_value() -> Array:
        # Compute the standard Biot-Savart kernel, called only if r > R_CUTOFF
        r1_x_r2 = jnp.cross(r1, r2)
        r1_x_r2_unit2 = r1_x_r2 / (jnp.inner(r1_x_r2, r1_x_r2))
        diff_r = make_unit_epsilon(r1) - make_unit_epsilon(r2)
        return r1_x_r2_unit2 / (4.0 * jnp.pi) * jnp.dot(r0, diff_r)

    return cond((r > R_CUTOFF), _kernel_value, lambda: jnp.zeros(3))


def mirror_grid(zeta: Array, mirror_point: Array, mirror_normal: Array) -> Array:
    """
    Mirror a grid of points across a plane defined by a point and a normal vector.
    :param zeta: Grid of points, ``(zeta_m, zeta_n, 3)``.
    :param mirror_point: Point in mirror plane, ``(3, )``.
    :param mirror_normal: Normal vector of mirror plane, ``(3, )``. Should be normalised.
    :return: Mirrored grid of points, ``(zeta_m, zeta_n, 3)``.
    """
    diff = zeta - mirror_point[None, None, :]  # (zeta_m, zeta_n, 3)
    diff_n = jnp.einsum("ijk,k->ij", diff, mirror_normal)  # (zeta_m, zeta_n)
    return (
            zeta - 2.0 * diff_n[:, :, None] * mirror_normal[None, None, :]
    )  # (zeta_m, zeta_n, 3)


def prandtl_glauert_transform(zeta: Array, u_inf_dir: Array, beta: Array) -> Array:
    r"""
    Apply the Prandtl-Glauert transform, used to map compressible-flow geometry onto its
    incompressible-equivalent for solving the ordinary (incompressible) UVLM equations. Components parallel to
    the freestream direction are unchanged; components perpendicular to the freestream are scaled by
    ``beta = sqrt(1 - M^2)``.
    :param zeta: Points or velocities to transform, ``(..., 3)``.
    :param u_inf_dir: Unit freestream direction, ``(3, )``.
    :param beta: Prandtl-Glauert compressibility factor, ``()``.
    :return: Transformed points or velocities, ``(..., 3)``.
    """
    r_par = jnp.einsum("...k,k->...", zeta, u_inf_dir)[..., None] * u_inf_dir
    return zeta + (beta - 1.0) * (zeta - r_par)


def project_forcing_to_beam(
        f_total: ArrayList,
        rmat: Array,
        dof_mapping: ArrayList,
        zeta_b0: ArrayList,
        mirror_edge_low: ArrayList | None = None,
        mirror_edge_high: ArrayList | None = None,
        beam_m: Sequence[bool] | None = None,
) -> Array:
    r"""
    Project aerodynamic forcing at specified time step onto the beam grid. Returned forces are in the global frame.
    :param f_total: Total force on aerodynamic grid, ``(n_surf, )(m+1, n+1, 3)``
    :param rmat: Rotation matrix for each node relative to reference, ``(n_nodes, 3, 3)``.
    :param zeta_b0: Local coordinates of the aerodynamic grid, including control surface deflections,
    ``(n_surf, )(zeta_m, zeta_n, 3)``.
    :param dof_mapping: Mapping between aero and beam discretisations.
    :param mirror_edge_low: Per-surface booleans marking whether that surface's ``n=0`` edge lies on a mirror
    plane, ``(n_surf, )()``. Where True, that vertex column's force is halved before being projected onto the beam.
    :param mirror_edge_high: As ``mirror_edge_low``, for the ``n=-1`` edge.
    :param beam_m: Per-surface flag, ``(n_surf, )``: if True, that surface's beam-mapped axis is ``m``
        instead of ``n``.
    :return: Steady and unsteady forcing projected onto the beam grid, ``(n_nodes, 6)``
    """

    n_nodes = rmat.shape[0]
    result = jnp.zeros((n_nodes, 6))

    mirror_edge_low_ = (
        mirror_edge_low if mirror_edge_low is not None else [None] * len(f_total)
    )
    mirror_edge_high_ = (
        mirror_edge_high if mirror_edge_high is not None else [None] * len(f_total)
    )
    beam_m_ = beam_m if beam_m is not None else [False] * len(f_total)

    for i_surf, (f_surf, on_plane_low, on_plane_high, beam_m_surf) in enumerate(
            zip(f_total, mirror_edge_low_, mirror_edge_high_, beam_m_)
    ):
        if on_plane_low is not None:
            f_surf = f_surf.at[:, 0, :].multiply(jnp.where(on_plane_low, 0.5, 1.0))
        if on_plane_high is not None:
            f_surf = f_surf.at[:, -1, :].multiply(jnp.where(on_plane_high, 0.5, 1.0))

        if beam_m_surf:
            # each m station is rigidly attached to its own beam node
            this_rmat = rmat[dof_mapping[i_surf], ...]  # (zeta_m, 3, 3)
            r_x0 = jnp.einsum(
                "mjk,mnk->mnj", this_rmat, zeta_b0[i_surf]
            )  # relative distance (zeta_m, zeta_n, 3)

            result = result.at[dof_mapping[i_surf], :3].add(f_surf.sum(axis=1))
            result = result.at[dof_mapping[i_surf], 3:].add(
                jnp.cross(r_x0, f_surf).sum(axis=1)
            )
        else:
            # rotate relative distances to get moment arms
            this_rmat = rmat[dof_mapping[i_surf], ...]  # (zeta_n, 3, 3)
            r_x0 = jnp.einsum(
                "ijk,lik->lij", this_rmat, zeta_b0[i_surf]
            )  # relative distance (zeta_n, zeta_m, 3)

            result = result.at[dof_mapping[i_surf], :3].add(
                f_surf.sum(axis=0)
            )  # forcing is sum along strip (zeta_n, 3)
            result = result.at[dof_mapping[i_surf], 3:].add(
                jnp.cross(r_x0, f_surf).sum(axis=0)
            )  # moment is cross(r, f) summed along strip (zeta_n, 3)
    return result


def cs_ang_to_cs_vel(cs_ang_t: dict[str, Array], dt: float | Array) -> dict[str, Array]:
    r"""
    Approximate control surfaces velocities from the time series of their angles using finite differences.
    :param cs_ang_t: Time history of control surface angle, ``{name, (n_tstep, )}``.
    :param dt: Time step length.
    :return: Control surface velocity, ``{name, (n_tstep, )}``.
    """
    cs_vel_t = {}
    for k, v in cs_ang_t.items():
        n_tstep = v.shape[0]
        cs_vel_t[k] = vmap(
            lambda i_ts: finite_difference(
                i_=i_ts,
                data=v,  # noqa: B023
                delta=jnp.array(dt),
                axis=0,
            ),
            in_axes=0,
            out_axes=0,
        )(jnp.arange(n_tstep))
    return cs_vel_t


def cs_vel_to_cs_ang(cs_vel_t: dict[str, Array], dt: float | Array) -> dict[str, Array]:
    r"""
    Approximate control surfaces angles from the time series of their velocities using finite differences.
    :param cs_vel_t: Time history of control surface velocity, ``{name, (n_tstep, )}``.
    :param dt: Time step length.
    :return: Control surface angle, ``{name, (n_tstep, )}``.
    """
    cs_ang_t = {}
    for k, v in cs_vel_t.items():
        cs_ang_t[k] = jnp.cumsum(v, axis=0) * dt
    return cs_ang_t


class DynamicAeroSolver(Protocol):
    r"""
    Required methods for a dynamic aerodynamic solver that can be coupled into the structural solver.
    """

    include_unsteady_force: bool

    def deflected_zeta_b0(self, cs_ang: dict[str, Array]) -> ArrayList: ...

    def case_solve(
            self,
            case: AeroCase,
            i_ts: int,
            hg_n: Array | None,
            hg_nm1: Array | None,
            hg_dot_n: Array | None,
            static: bool,
            horseshoe: bool,
            cs_ang_n: dict[str, Array],
            cs_ang_nm1: dict[str, Array] | None,
            cs_vel_n: dict[str, Array] | None,
    ) -> AeroCase: ...
