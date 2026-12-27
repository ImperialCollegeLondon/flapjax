from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ClassVar, Self, cast

from jax import Array

from flapjax.aero.data_structures import AeroCase
from flapjax.aero.gradients.data_structures import AeroDesignVariables
from flapjax.algebra.array_utils import ArrayList
from flapjax.structure.data_structures import (
    AeroelasticCase,
    AeroelasticFullStates,
    AeroelasticMinimalStates,
    StructureCase,
)
from flapjax.structure.gradients.data_structures import StructureDesignVariables
from flapjax.utils.data_structures import DesignVariableEntries, DesignVariables
from flapjax.utils.utils import make_pytree

# re-export for API stability
__all__ = [
    "AeroelasticCase",
    "AeroelasticDesignVariables",
    "AeroelasticFullStates",
    "AeroelasticMinimalStates",
]


@make_pytree
class AeroelasticDesignVariables(DesignVariables):
    _static: ClassVar[tuple[str, ...]] = ("shapes", "n_x")

    def __init__(
            self,
            structure_dv: StructureDesignVariables,
            aero_dv: AeroDesignVariables,
    ):
        super().__init__()
        self.structure: StructureDesignVariables = structure_dv
        self.aero: AeroDesignVariables = aero_dv

        self.shapes = self.get_shapes()
        self.mapping, self.n_x = self.make_index_mapping()

    def to_dict(self) -> DesignVariableEntries:
        return {
            **(self.structure.to_dict() if self.structure is not None else {}),
            **(self.aero.to_dict() if self.aero is not None else {}),
        }

    def split_adjoint(
            self,
            d_f_d_x: DesignVariableEntries,
            f_shape: tuple[int, ...],
    ) -> AeroelasticDesignVariables:
        struct_dv = StructureDesignVariables(
            **{k: v for k, v in d_f_d_x.items() if k in self.structure.to_dict()},
            f_shape=f_shape,
        )
        aero_dv = AeroDesignVariables(
            **{k: v for k, v in d_f_d_x.items() if k in self.aero.to_dict()},
            f_shape=f_shape,
        )
        return AeroelasticDesignVariables(structure_dv=struct_dv, aero_dv=aero_dv)

    def map(
            self, func: Callable[[Array], Array], f_shape: tuple[int, ...]
    ) -> AeroelasticDesignVariables:
        return AeroelasticDesignVariables(
            structure_dv=self.structure.map(func, f_shape=f_shape),
            aero_dv=self.aero.map(func, f_shape=f_shape),
        )

    def select_from(
            self, other: AeroelasticDesignVariables, f_shape: tuple[int, ...]
    ) -> AeroelasticDesignVariables:
        return AeroelasticDesignVariables(
            structure_dv=self.structure.select_from(other.structure, f_shape=f_shape),
            aero_dv=self.aero.select_from(other.aero, f_shape=f_shape),
        )

    def __iadd__(self, other: AeroelasticDesignVariables) -> Self:
        self.structure += other.structure
        self.aero += other.aero
        return self

    @classmethod
    def concatenate(cls, *dvs: DesignVariables) -> Self:
        ae_dvs = cast(tuple[AeroelasticDesignVariables, ...], dvs)
        aero_dv = AeroDesignVariables.concatenate(*[dv.aero for dv in ae_dvs])
        structure_dv = StructureDesignVariables.concatenate(
            *[dv.structure for dv in ae_dvs]
        )
        return cls(aero_dv=aero_dv, structure_dv=structure_dv)

    def plot(
            self,
            case: AeroelasticCase,
            i_ts: int | None,
            directory: os.PathLike | str,
    ) -> Sequence[Path]:
        paths = []

        if case.is_batched:
            if i_ts is None:
                raise ValueError("Time step index must be specified")
            struct_snapshot: StructureCase = case.structure[i_ts]
            aero_snapshot: AeroCase = case.aero[i_ts]
        else:
            struct_snapshot = case.structure
            aero_snapshot = case.aero

        if self.structure is not None:
            paths.append(
                self.structure.plot(
                    case=struct_snapshot, directory=directory, n_interp=0
                )
            )
        if self.aero is not None:
            rmat_nodal = ArrayList(
                [struct_snapshot.hg[mp, :3, :3] for mp in case.aero.dof_mapping]
            )
            paths.extend(
                self.aero.plot(
                    aero_snapshot, directory=directory, rmat_nodal=rmat_nodal
                )
            )
        return paths
