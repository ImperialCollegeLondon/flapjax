from __future__ import annotations

import os
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from jax import Array
from jax import numpy as jnp

from flapjax.utils.data_structures import DesignVariableEntries, DesignVariables
from flapjax.utils.utils import make_pytree

if TYPE_CHECKING:
    from flapjax.structure.data_structures import StructureCase


@make_pytree
@dataclass
class StructureFullStates:
    _static: ClassVar[tuple[str, ...]] = ()

    v: Array | None
    v_dot: Array | None
    varphi: Array
    hg: Array
    eps: Array
    f_elem: Array
    f_res: Array  # residual forcing at nodes, added as it is used for trim

    @property
    def x(self) -> Array:
        return self.hg[:, :3, 3]

    @property
    def rmat(self) -> Array:
        return self.hg[:, :3, :3]


@dataclass(frozen=True)
class StructureGradsToCompute:
    x0: bool = False
    orientation_euler: bool = False
    k_cs: bool = True
    m_cs: bool = True
    m_lumped: bool = False
    f_ext_follower: bool = False
    f_ext_dead: bool = False
    thrust_t: bool = False


@make_pytree
class StructureDesignVariables(DesignVariables):
    _static: ClassVar[tuple[str, ...]] = ("f_shape", "f_size", "n_x", "shapes")

    def __init__(
            self,
            x0: Array | None,
            orientation_euler: Array | None,
            k_cs: Array | None,
            m_cs: Array | None,
            m_lumped: Array | None,
            f_ext_follower: Array | None,
            f_ext_dead: Array | None,
            thrust_t: dict[str, Array] | None,
            f_shape: tuple[int, ...],
    ):
        super().__init__()
        self.x0: Array | None = x0
        self.orientation_euler: Array | None = orientation_euler
        self.k_cs: Array | None = k_cs
        self.m_cs: Array | None = m_cs
        self.m_lumped: Array | None = m_lumped
        self.f_ext_follower: Array | None = f_ext_follower
        self.f_ext_dead: Array | None = f_ext_dead
        self.thrust_t: dict[str, Array] | None = thrust_t
        self.f_shape: tuple[int, ...] = f_shape
        self.f_size: int = prod(f_shape)

        self.shapes = self.get_shapes()
        self.mapping, self.n_x = self.make_index_mapping()

    def plot(
            self,
            case: StructureCase,
            directory: os.PathLike | str,
            n_interp: int = 0,
    ) -> Path:

        # local import to defer vtk
        from flapjax.plotting.beam import plot_beam_to_vtk

        if self.f_size != 1:
            raise ValueError("Can only plot gradients for scalar objective functions.")

        d_f_d_f_follower = (
            jnp.einsum("ijk,...ik->ij", case.hg[:, :3, :3], self.f_ext_follower[:, :3])
            if self.f_ext_follower is not None
            else None
        )
        d_f_d_m_follower = (
            jnp.einsum("ijk,...ik->ij", case.hg[:, :3, :3], self.f_ext_follower[:, 3:])
            if self.f_ext_follower is not None
            else None
        )
        d_f_d_f_dead = (
            jnp.einsum("ijk,...ik->ij", case.hg[:, :3, :3], self.f_ext_dead[:, :3])
            if self.f_ext_dead is not None
            else None
        )
        d_f_d_m_dead = (
            jnp.einsum("ijk,...ik->ij", case.hg[:, :3, :3], self.f_ext_dead[:, 3:])
            if self.f_ext_dead is not None
            else None
        )
        d_f_d_x0 = (
            jnp.einsum("ijk,...ik->ij", case.hg[:, :3, :3], self.x0)
            if self.x0 is not None
            else None
        )

        node_num = jnp.arange(case.hg.shape[0])  # (n_nodes, )
        elem_num = jnp.arange(len(case.conn))  # (n_elems, )

        node_scalar_data = {"node_number": node_num}
        node_vector_data = {
            "d_f_d_f_follower": d_f_d_f_follower,
            "d_f_d_m_follower": d_f_d_m_follower,
            "d_f_d_f_dead": d_f_d_f_dead,
            "d_f_d_m_dead": d_f_d_m_dead,
            "d_f_d_x0": d_f_d_x0,
        }
        cell_scalar_data = {"element_number": elem_num}
        cell_vector_data = {}

        Path(directory).mkdir(parents=True, exist_ok=True)
        file_name = Path(directory).joinpath("beam_gradient")  # default file name
        return plot_beam_to_vtk(
            hg=case.hg,
            conn=jnp.array(case.conn),
            o0=case.o0,
            n_interp=n_interp,
            filename=file_name,
            i_ts=None,
            node_scalar_data=node_scalar_data,
            node_vector_data=node_vector_data,
            cell_scalar_data=cell_scalar_data,
            cell_vector_data=cell_vector_data,
        )

    def to_dict(self) -> DesignVariableEntries:
        return {
            "x0": self.x0,
            "orientation_euler": self.orientation_euler,
            "k_cs": self.k_cs,
            "m_cs": self.m_cs,
            "m_lumped": self.m_lumped,
            "f_ext_follower": self.f_ext_follower,
            "f_ext_dead": self.f_ext_dead,
            "thrust_t": self.thrust_t,
        }
