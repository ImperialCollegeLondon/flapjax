from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
from jax import Array, vmap
from jax import numpy as jnp

from flapjax.aero.utils import (
    KernelFunction,
    biot_savart_epsilon,
    biot_savart_epsilon_batched,
    mirror_grid,
)
from flapjax.algebra.array_utils import ArrayList, block_axis

# Budget, in bytes, for the influence block one mapped batch is allowed to materialise
AIC_BATCH_BYTES: int = 32 * 1024 ** 2


def resolve_batch_size(
        batch_size: int | None, n_targets: int, n_sources: int
) -> int | None:
    """
    Resolve the batch size handed to ``jax.lax.map`` for a Biot-Savart pass.

    An explicit ``batch_size`` is passed through untouched. ``None`` means "auto": vectorise over
    every target at once unless that would exceed :data:`AIC_BATCH_BYTES`, in which case use the
    largest batch that fits.
    :param batch_size: Requested batch size, or None to size it automatically.
    :param n_targets: Number of target points the map runs over.
    :param n_sources: Number of source filaments each target is evaluated against.
    :return: Batch size for ``jax.lax.map``.
    """
    if batch_size is not None:
        return batch_size
    if n_targets == 0 or n_sources == 0:
        return None
    bytes_per_target = n_sources * 3 * 8  # (3, ) float64 influence per source filament
    return min(n_targets, max(1, AIC_BATCH_BYTES // bytes_per_target))


def compute_aic_sys(
        zetas: ArrayList,
        cs: ArrayList,
        ns: ArrayList,
        kernels: Sequence[KernelFunction],
        batch_size: int | None,
        mirror_point: Array | None,
        mirror_normal: Array | None,
        exclude_edges: Sequence[tuple[bool, bool]] | None = None,
) -> list[list[Array]]:
    """
    Compute the AIC matrix for a system of elements. Returns a list of AIC matrices, one for each element.
    :param zetas: List of source points to compute the AIC from, ``(n_source,)(zeta_m, zeta_n, 3)``.
    :param cs: List of target points to compute the AIC at, ``(n_target,)(c_m, c_n, 3)``.
    :param ns: Bound normal vectors, ``(c_m, c_n, 3)``. If None, no projection will be done.
    :param kernels: List of kernel functions to use for each source surface, ``(n_source, )``.
    :param batch_size: Batch size for vectorising AIC computations, or None to size it automatically.
    :param mirror_normal: Normal vector to mirror across, ``(3, )``. If None, no mirroring will be done.
    :param mirror_point: Point on mirror plane, ``(3, )``. If None, no mirroring will be done.
    :param exclude_edges: Per-source-surface ``(low, high)`` edge-exclusion flags, ``(n_source, )``. If None, no
        exclusion is applied.
    :return: Nested sequences of AIC matrices, ``(n_target,)(n_source, c_m, c_n, zeta_m, zeta_n, 3)``, or
    ``(n_target,)(n_source,)(c_m, c_n, zeta_m, zeta_n)`` if projected onto normals.
    """

    exclude_edges_ = (
        exclude_edges if exclude_edges is not None else [(False, False)] * len(zetas)
    )
    if not len(cs):
        return []
    project = all(n is not None for n in ns)
    tail = () if project else (3,)

    # every target and every source filament is evaluated in one Biot-Savart pass per kernel, rather than one per
    # (target, source) pair, which keeps the number of compiled kernels independent of the number of surfaces
    pts = jnp.concatenate([c.reshape(-1, 3) for c in cs])
    nrm = jnp.concatenate([n.reshape(-1, 3) for n in ns]) if project else None
    n_pts = pts.shape[0]

    aic_src = [
        jnp.zeros((n_pts, zeta.shape[0] - 1, zeta.shape[1] - 1, *tail), dtype=pts.dtype)
        for zeta in zetas
    ]

    groups = _group_sources(zetas, kernels, mirror_point, mirror_normal)
    for kernel, entries in groups:
        if not n_pts:
            break
        fils = jnp.concatenate([f for e in entries for f in (e.m_fil, e.n_fil)])
        infl = _influence_rows(pts, nrm, fils, kernel, batch_size)  # (n_pts, n_fil[, 3])

        offset = 0
        for e in entries:
            m_panels, n_panels = e.shape
            n_m = m_panels * (n_panels + 1)
            n_n = (m_panels + 1) * n_panels
            m_infl = infl[:, offset: offset + n_m].reshape(n_pts, m_panels, n_panels + 1, *tail)
            n_infl = infl[:, offset + n_m: offset + n_m + n_n].reshape(
                n_pts, m_panels + 1, n_panels, *tail
            )
            offset += n_m + n_n
            low, high = exclude_edges_[e.i_src]
            if low:
                m_infl = m_infl.at[:, :, 0].set(0.0)
            if high:
                m_infl = m_infl.at[:, :, -1].set(0.0)
            aic_src[e.i_src] += e.sign * (
                    -jnp.diff(m_infl, axis=2) + jnp.diff(n_infl, axis=1)
            )

    aic_mats = []
    start = 0
    for c in cs:
        c_m, c_n = c.shape[:2]
        aic_mats.append(
            [
                a[start: start + c_m * c_n].reshape(c_m, c_n, *a.shape[1:])
                for a in aic_src
            ]
        )
        start += c_m * c_n
    return aic_mats


class _SourceEntry(NamedTuple):
    i_src: int
    sign: float
    shape: tuple[int, int]
    m_fil: Array
    n_fil: Array


def _group_sources(
        zetas: Sequence[Array],
        kernels: Sequence[KernelFunction],
        mirror_point: Array | None,
        mirror_normal: Array | None,
) -> list[tuple[KernelFunction, list[_SourceEntry]]]:
    r"""
    Split each source grid into its m- and n-direction filaments, including any mirror image (with a sign of -1), and
    group them by kernel.
    :param zetas: Source grids, ``(n_source,)(zeta_m, zeta_n, 3)``.
    :param kernels: Kernel per source grid, ``(n_source, )``.
    :param mirror_point: Point on mirror plane, ``(3, )``, or None.
    :param mirror_normal: Mirror plane normal, ``(3, )``, or None.
    :return: ``(kernel, entries)`` pairs, in first-appearance order of each kernel.
    """
    groups: dict[KernelFunction, list[_SourceEntry]] = {}
    for i_src, (zeta, kernel) in enumerate(zip(zetas, kernels)):
        m_panels, n_panels = zeta.shape[0] - 1, zeta.shape[1] - 1
        if m_panels <= 0 or n_panels <= 0:
            continue
        images = [(zeta, 1.0)]
        if mirror_point is not None and mirror_normal is not None:
            images.append(
                (mirror_grid(zeta=zeta, mirror_point=mirror_point, mirror_normal=mirror_normal), -1.0)
            )
        for zeta_i, sign in images:
            groups.setdefault(kernel, []).append(
                _SourceEntry(
                    i_src=i_src,
                    sign=sign,
                    shape=(m_panels, n_panels),
                    m_fil=jnp.stack((zeta_i[:-1, :, :], zeta_i[1:, :, :]), axis=-2).reshape(-1, 2, 3),
                    n_fil=jnp.stack((zeta_i[:, :-1, :], zeta_i[:, 1:, :]), axis=-2).reshape(-1, 2, 3),
                )
            )
    return list(groups.items())


def _kernel_block(
        x: Array, fils: Array, kernel: KernelFunction
) -> tuple[Array, Array, Array]:
    r"""
    Influence components of every filament on a block of target points.
    :param x: Target points, ``(n_x, 3)``.
    :param fils: Filament end points, ``(n_fil, 2, 3)``.
    :param kernel: Kernel function.
    :return: Influence components, ``(3, )(n_x, n_fil)``.
    """
    if kernel is biot_savart_epsilon:
        return biot_savart_epsilon_batched(x, fils)
    infl = vmap(vmap(kernel, (None, 0)), (0, None))(x, fils)
    return infl[..., 0], infl[..., 1], infl[..., 2]


def _map_blocks(func: Callable, xs: tuple, n_x: int, block: int | None) -> Array:
    r"""
    Evaluate ``func`` over blocks of targets, rematerialising each block when differentiated.
    :param func: Function of target arrays with leading axis ``n_block``.
    :param xs: Target arrays, each with leading axis ``n_x``.
    :param n_x: Number of targets.
    :param block: Block size, or None for a single block.
    :return: Concatenated results, with leading axis ``n_x``.
    """
    func = jax.checkpoint(func)
    if block is None or block >= n_x:
        return func(xs)
    n_full = n_x // block
    head = jax.tree.map(
        lambda a: a[: n_full * block].reshape(n_full, block, *a.shape[1:]), xs
    )
    out = jax.lax.map(func, head)
    out = out.reshape(n_full * block, *out.shape[2:])
    if n_full * block == n_x:
        return out
    return jnp.concatenate((out, func(jax.tree.map(lambda a: a[n_full * block:], xs))))


def _influence_rows(
        x: Array, n: Array | None, fils: Array, kernel: KernelFunction, batch_size: int | None
) -> Array:
    r"""
    Influence of every filament on every target point.
    :param x: Target points, ``(n_x, 3)``.
    :param n: Normals at the target points, ``(n_x, 3)``, or None for no projection.
    :param fils: Filament end points, ``(n_fil, 2, 3)``.
    :param kernel: Kernel function.
    :param batch_size: Batch size for vectorising AIC computations, or None to size it automatically.
    :return: ``(n_x, n_fil)``, or ``(n_x, n_fil, 3)`` if ``n`` is None.
    """

    def block(args: tuple) -> Array:
        xb, nb = args
        v = _kernel_block(xb, fils, kernel)
        if nb is None:
            return jnp.stack(v, axis=-1)
        return v[0] * nb[:, 0, None] + v[1] * nb[:, 1, None] + v[2] * nb[:, 2, None]

    n_x = x.shape[0]
    return _map_blocks(
        block,
        (x, n),
        n_x,
        resolve_batch_size(batch_size, n_targets=n_x, n_sources=fils.shape[0]),
    )


def reshape_aic_sys(aic_mat: Array) -> Array:
    r"""
    Reshape an AIC matrix such that the source and target dimensions are flattened.
    :param aic_mat: Input AIC matrix, ``(c_m, c_n, zeta_m, zeta_n)`` or ``(c_m, c_n, zeta_m, zeta_n, 3)``.
    :return: Reshaped AIC matrix, ``(c_m*c_n, zeta_m*zeta_n)`` or ``(c_m*c_n, zeta_m*zeta_n, 3)``.
    """
    shape = aic_mat.shape
    return aic_mat.reshape([shape[0] * shape[1], shape[2] * shape[3]])


def assemble_aic_sys(aic_mats: Sequence[Sequence[Array]]) -> Array:
    r"""
    Assemble a nested sequence of AIC matrices into a single AIC matrix.
    :param aic_mats: Nested sequence of AIC matrices, ``(n_target,)(n_source,)(c_m, c_n, zeta_m, zeta_n)`` or ``(n_target,)(n_source,)(c_m, c_n, zeta_m, zeta_n, 3)``.
    :return: Assembled AIC matrix, ``(c_tot, zeta_tot)`` or ``(c_tot, zeta_tot, 3)``.
    """
    aic_mats_reshaped = [
        [reshape_aic_sys(aic) for aic in aic_row] for aic_row in aic_mats
    ]
    return block_axis(aic_mats_reshaped, axes=(0, 1))


def compute_aic_solve(
        cs: ArrayList,
        ns: ArrayList,
        zetas_b: ArrayList,
        zetas_w: ArrayList | None,
        kernels_b: Sequence[KernelFunction],
        kernels_w: Sequence[KernelFunction] | None,
        batch_size: int | None,
        mirror_point: Array | None,
        mirror_normal: Array | None,
        exclude_edges: Sequence[tuple[bool, bool]] | None = None,
) -> Array:
    r"""
    Compute the AIC matrix used for the UVLM solve step.
    :param cs: List of target points to compute the AIC at, ``(n_target,)(c_m, c_n, 3)``.
    :param ns: Bound normal vectors, ``(n_target,)(c_m, c_n, 3)``. If None, no projection will be done.
    :param zetas_b: Bound aerodynamic grids, ``(n_source,)(zeta_m, zeta_n, 3)``.
    :param zetas_w: Wake aerodynamic grids, ``(n_source,)(zeta_m_star, zeta_n, 3)``. This is only passed in the static case,
    as in the dynamic case the wake influence is instead included in the boundary conditions.
    :param kernels_b: Bound grid kernels.
    :param kernels_w: Wake grid kernels.
    :param batch_size: Batch size for vectorising AIC computations, or None to size it automatically.
    :param mirror_normal: Normal vector to mirror across, ``(3, )``. If None, no mirroring will be done.
    :param mirror_point: Point on mirror plane, ``(3, )``. If None, no mirroring will be done.
    :param exclude_edges: Per-surface ``(low, high)`` edge-exclusion flags, ``(n_source, )``, applied only to the
        wake source grid of each surface. If None, no exclusion is applied.
    :return: Square AIC matrix for the solve step, ``(c_tot, zeta_tot)``.
    """
    aic_b_mats = compute_aic_sys(
        cs=cs,
        ns=ns,
        zetas=zetas_b,
        kernels=kernels_b,
        batch_size=batch_size,
        mirror_point=mirror_point,
        mirror_normal=mirror_normal,
    )

    if zetas_w is not None:
        if kernels_w is None:
            raise ValueError("kernels_w must not be None")
        aic_w_mats = compute_aic_sys(
            cs=cs,
            ns=ns,
            zetas=zetas_w,
            kernels=kernels_w,
            batch_size=batch_size,
            mirror_point=mirror_point,
            mirror_normal=mirror_normal,
            exclude_edges=exclude_edges,
        )

        aic_b_mats = add_wake_influence(aic_b_mats, aic_w_mats)

    return assemble_aic_sys(aic_b_mats)


def add_wake_influence(
        aic_bs: list[list[Array]], aic_ws: list[list[Array]]
) -> list[list[Array]]:
    r"""
    Lump the wake influence onto the last column of the bound AIC matrices. This captures the steady Kutta condition
    by ensuring that the trailing edge panels have the same strength as all wake panels along a streamline.
    :param aic_bs: Bound influence matrices, ``(n_target,)(n_source,)(c_m, c_n, zeta_m, zeta_n, 3)``.
    :param aic_ws: Wake influence matrices, ``(n_target,)(n_source,)(c_m, c_n, zeta_m_star, zeta_n, 3)``.
    :return: Updated bound influence matrices, ``(n_target,)(n_source,)(c_m, c_n, zeta_m, zeta_n, 3)``.
    """
    for i in range(len(aic_bs)):
        for j in range(len(aic_bs[i])):
            aic_bs[i][j] = (
                aic_bs[i][j].at[:, :, -1, :].add(jnp.sum(aic_ws[i][j], axis=2))
            )
    return aic_bs


def compute_v_ind[T: Array | ArrayList](
        cs: T,
        zetas: ArrayList,
        gammas: ArrayList,
        kernels: Sequence[KernelFunction],
        mirror_point: Array | None,
        mirror_normal: Array | None,
        batch_size: int | None,
        exclude_edges: Sequence[tuple[bool, bool]] | None = None,
) -> T:
    """
    Compute the induced velocity by multiple surfaces of aerodynamic elements at one or multiple grids of points in
    space. This is done without materialising the full AIC matrix, instead directly computing its contraction with the circulation strength.
    :param cs: Points at which to sample the velocity, ``(c_m, c_n, 3)`` or ``(n_target,)(c_m, c_n, 3)``.
    :param zetas: Filament grid, ``(n_source,)(zeta_m, zeta_n, 3)``.
    :param gammas: Circulation strengths, ``(n_source,)(zeta_m, zeta_n)``.
    :param kernels: Kernel function.
    :param mirror_point: Mirror point, ``(3, )``. If None, no mirroring will be done.
    :param mirror_normal: Normal mirror vector, ``(3, )``. If None, no mirroring will be done.
    :param batch_size: Batch size for vectorising AIC computations, or None to size it automatically.
    :param exclude_edges: Per-source-surface ``(low, high)`` edge-exclusion flags.
    :return: Array or ArrayList of induced velocity, ``(c_m, c_n, 3)`` or ``(n_target,)(c_m, c_n, 3)``.
    """

    # convert cs to an ArrayList. If it is an Array, we will convert back before returning.
    cs_: ArrayList = ArrayList([cs]) if isinstance(cs, Array) else cs
    if not len(cs_):
        return cs

    exclude_edges_ = (
        exclude_edges if exclude_edges is not None else [(False, False)] * len(zetas)
    )

    # all targets against all sources in one pass per kernel, see compute_aic_sys
    pts = jnp.concatenate([c.reshape(-1, 3) for c in cs_])
    v_flat = jnp.zeros_like(pts)
    groups = _group_sources(zetas, kernels, mirror_point, mirror_normal)
    for kernel, entries in groups:
        if not pts.shape[0]:
            break
        fils, gams = [], []
        for e in entries:
            gamma = gammas[e.i_src]
            gamma_eff_m = jnp.diff(jnp.pad(gamma, ((0, 0), (1, 1))), axis=1)  # [m, n+1]
            low, high = exclude_edges_[e.i_src]
            if low:
                gamma_eff_m = gamma_eff_m.at[:, 0].set(0.0)
            if high:
                gamma_eff_m = gamma_eff_m.at[:, -1].set(0.0)
            gamma_eff_n = -jnp.diff(jnp.pad(gamma, ((1, 1), (0, 0))), axis=0)  # [m+1, n]
            fils += [e.m_fil, e.n_fil]
            gams += [e.sign * gamma_eff_m.ravel(), e.sign * gamma_eff_n.ravel()]
        v_flat += _v_ind_rows(
            pts, jnp.concatenate(fils), jnp.concatenate(gams), kernel, batch_size
        )

    v = ArrayList([])
    start = 0
    for c in cs_:
        n_c = c.size // 3
        v.append(v_flat[start: start + n_c].reshape(c.shape))
        start += n_c

    return v[0] if isinstance(cs, Array) else v


def _v_ind_rows(
        x: Array, fils: Array, gammas: Array, kernel: KernelFunction, batch_size: int | None
) -> Array:
    r"""
    Velocity induced at each target point by a set of filaments, without materialising the AIC.
    :param x: Target points, ``(n_pts, 3)``.
    :param fils: Filament end points, ``(n_fil, 2, 3)``.
    :param gammas: Filament circulations, ``(n_fil, )``.
    :param kernel: Kernel function.
    :param batch_size: Batch size for vectorising AIC computations, or None to size it automatically.
    :return: Induced velocity, ``(n_pts, 3)``.
    """

    def block(xb: Array) -> Array:
        return jnp.stack([v @ gammas for v in _kernel_block(xb, fils, kernel)], axis=-1)

    n_x = x.shape[0]
    return _map_blocks(
        block,
        x,
        n_x,
        resolve_batch_size(batch_size, n_targets=n_x, n_sources=fils.shape[0]),
    )
