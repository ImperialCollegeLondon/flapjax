from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import prod
from operator import add
from typing import Any, ClassVar, Literal, Self

import numpy as np
from jax import Array, vmap
from jax import numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve
from jax.scipy.sparse.linalg import gmres

from flapjax.algebra.array_utils import ArrayList, ArrayListShape, check_arr_shape
from flapjax.utils.print_utils import (
    jax_print,
    print_table_line,
    print_table_title,
    warn,
)
from flapjax.utils.utils import make_pytree


@dataclass
class ConvergenceSettings:
    max_n_iter: int | None
    rel_disp_tol: float | None
    abs_disp_tol: float | None
    rel_force_tol: float | None
    abs_force_tol: float | None
    # Under-relaxation of the iteration
    relaxation: float = 1.0
    fsi_aitken: bool = False
    omega_min: float = 1e-2


@dataclass(frozen=True)
class TrimSolverSettings:
    r"""
    Iteration settings for the trim solver.

    Separates how the trim is solved from what is being trimmed (the DOFs, control surfaces
    and thrust nodes, which stay on :meth:`CoupledAeroelastic.trim` itself).

    :param method: ``"adjoint"`` rebuilds the trim Jacobian each iteration via the adjoint method.
        ``"finite_difference"`` approximates the Jacobian with a forward finite-difference sweep,
        and is usually faster for a small number of trim variables.
    :param f_abs_tolerance: Absolute maximum force residual at the clamped nodes for convergence.
    :param relaxation: Relaxation factor for updates to the trim degrees of freedom.
    :param broyden_fd_step: Step size for the finite-difference bootstrap of the Broyden Jacobian.
    :param max_iter: Maximum number of trim iterations. A warning is emitted if the routine fails
        to converge within this limit.
    """

    method: Literal["adjoint", "finite_difference"] = "finite_difference"
    f_abs_tolerance: float = 1e-2
    relaxation: float = 0.9
    broyden_fd_step: float = 1e-3
    max_iter: int = 100


DEFAULT_TRIM_SOLVER_SETTINGS = TrimSolverSettings()


@dataclass(frozen=True)
class ModalFilter:
    r"""
    Selection and ordering criteria for picking modes out of an eigenvalue spectrum.

    Shared by :meth:`LinearCoupled.modal` and :meth:`LinearCoupled.modal_rescaled`. Frozen so that instances are
    hashable and can be passed as a static argument to ``jax.jit``.

    :param n_modes: Number of modes to keep. If None, all eigenvalues are returned. Slots left over
        once every mode satisfying the filter has been placed are padded with NaN.
    :param freq_range: (min, max) natural frequency window in Hz. Modes outside are pushed past the
        truncation and dropped when ``n_modes`` is set.
    :param damp_range: (min, max) damping-ratio window, treated the same way as ``freq_range``.
    :param min_struct_content: Minimum fraction of eigenvector energy that must live in the beam
        ``(q, q_dot)`` states, in ``[0, 1]``. Modes below this threshold (typically wake convection
        modes) are pushed past the truncation.
    :param remove_complex_conjugate: If True, one mode from each complex-conjugate pair is dropped.
    :param sort: Ordering applied before truncation, either ``"frequency"`` or ``"damping"``.
    """

    n_modes: int | None = None
    freq_range: tuple[float, float] = (0.0, float("inf"))
    damp_range: tuple[float, float] = (-float("inf"), float("inf"))
    min_struct_content: float = 0.0
    remove_complex_conjugate: bool = True
    sort: Literal["frequency", "damping"] = "frequency"


DEFAULT_MODAL_FILTER = ModalFilter()


@dataclass(frozen=True)
class ModalOutputSettings:
    r"""
    Plotting and VTK-export options for a modal analysis.

    :param plot_eigvals: If True, plot the eigenvalues with Matplotlib.
    :param plot_xlim: Range of the real component used for plotting.
    :param plot_ylim: Range of the imaginary component used for plotting.
    :param n_plot_vtk: Number of modes (starting from the most damped) to write to VTK. 0 disables
        VTK output.
    :param vtu_directory: Directory for the VTU files.
    :param n_phase: Number of phase samples of the complex eigenvector to plot per mode.
    :param n_interp: Number of interpolation points to add along each beam element in the VTU output.
    :param max_disp: Maximum linear displacement used to normalise the plotted mode shape.
    :param max_ang: Maximum angular displacement used to normalise the plotted mode shape.
    :param max_gamma: Maximum circulation used to normalise the plotted mode shape.
    """

    plot_eigvals: bool = False
    plot_xlim: tuple[float, float] = (-500.0, 50.0)
    plot_ylim: tuple[float, float] = (-400.0, 400.0)
    n_plot_vtk: int = 0
    vtu_directory: str = "./modal"
    n_phase: int = 8
    n_interp: int = 0
    max_disp: float = 0.2
    max_ang: float = 0.2
    max_gamma: float = 100.0


DEFAULT_MODAL_OUTPUT = ModalOutputSettings()


@dataclass(frozen=True)
class AdjointSolverSettings:
    r"""
    Linear-solver settings for the time-domain and coupled static discrete adjoints.
    Frozen so that instances are hashable and can be passed as a static argument to ``jax.jit``.

    :param matrix_free: If True, solve the reduced structural adjoint system with GMRES using a
        matrix-free matvec instead of materialising its Jacobian via ``jax.jacrev``. If False, solve
        it directly via a dense factorisation.
    :param gmres_mode: If ``matrix_free``, sets the solve method for GMRES.
    :param gmres_warm_start: If True, use the previous timestep's structural adjoint vector as the
        first guess for the current value. Otherwise, initialise with the zero vector. Unused by the
        static adjoint.
    :param gmres_precond: If True and ``preconditioner`` is None, precondition the GMRES solve with
        the LU factorisation of the current step's structure-only Jacobian.
    :param gmres_restart: Number of times to restart the GMRES algorithm.
    :param preconditioner: Optional preconditioner callable operating on the reduced structural
        adjoint vector (size ``4 * n_solve``: ``varphi``, ``v``, ``v_dot``, ``a``; or ``n_solve`` for
        the static adjoint), used in place of
        the default structure-Jacobian preconditioner. Intended for profiling.
    :param include_initial_state_grad: If False, skip the initial-equilibrium sensitivity
        contribution. Intended for profiling only.
    """

    matrix_free: bool = True
    gmres_mode: Literal["batched", "incremental"] = "incremental"
    gmres_warm_start: bool = True
    gmres_precond: bool = True
    gmres_restart: int = 50
    preconditioner: Callable[[Array], Array] | None = None
    include_initial_state_grad: bool = True

    def solve_gmres(
            self,
            matvec: Callable[[Array], Array],
            rhs: Array,
            x0: Array,
            mat_precond: Array,
            tol: float,
    ) -> tuple[Array, Array]:
        r"""
        Solve ``mat.T @ x = b`` for each row ``b`` of ``rhs`` with GMRES.
        :param matvec: Product of ``mat.T`` with a vector, ``(n, )``.
        :param rhs: Right-hand sides, ``(n_rhs, n)``.
        :param x0: Initial guesses used if ``gmres_warm_start``, ``(n_rhs, n)``.
        :param mat_precond: Approximation of ``mat`` whose LU factorisation is the default preconditioner, ``(n, n)``.
        :param tol: Relative and absolute tolerance.
        :return: Solutions, ``(n_rhs, n)``, and whether every solve succeeded.
        """
        precond = self.preconditioner
        if precond is None and self.gmres_precond:
            precond = partial(lu_solve, lu_factor(mat_precond), trans=1)

        def _solve_row(b_row: Array, x0_row: Array) -> tuple[Array, Array]:
            # noinspection not-iterable
            x, info = gmres(
                matvec,
                b_row,
                x0=x0_row if self.gmres_warm_start else None,
                tol=tol,
                atol=tol,
                restart=self.gmres_restart,
                maxiter=50,
                M=precond,
                solve_method=self.gmres_mode,
            )
            return x, info

        x, info = vmap(_solve_row)(rhs, x0)
        return x, jnp.all(info == 0)


DEFAULT_ADJOINT_SOLVER_SETTINGS = AdjointSolverSettings()
r"""Default adjoint solver settings for the coupled aeroelastic adjoint (matrix-free GMRES)."""

DEFAULT_STRUCT_ADJOINT_SOLVER_SETTINGS = AdjointSolverSettings(matrix_free=False)
r"""Default adjoint solver settings for the structure-only adjoint (direct dense solve)."""


@make_pytree
class ConvergenceStatus:
    _static: ClassVar[tuple[str, ...]] = ("convergence_settings",)

    def __init__(self, convergence_settings: ConvergenceSettings):
        r"""
        Object to track convergence status of an iterative solver based on absolute and relative tolerances. Absolute
        convergence is measured for the delta vector, while relative convergence is measured as the ratio of the maximum
        element in the delta vector to the total vector.
        :param convergence_settings: Convergence settings object containing tolerances and maximum iteration count for
        convergence failure.
        """

        # make sure settings allow for loop to be broken
        if (
                convergence_settings.rel_disp_tol is None
                and convergence_settings.abs_disp_tol is None
                and convergence_settings.rel_force_tol is None
                and convergence_settings.abs_force_tol is None
        ):
            if convergence_settings.max_n_iter is None:
                raise ValueError(
                    "No convergence criteria provided, at least one tolerance or maximum iteration count "
                    "must be specified."
                )
            warn(
                "No convergence tolerances provided, will iterate until maximum iteration counter."
            )

        # base parameters
        self.i_iter: Array = jnp.zeros((), dtype=int)
        self.convergence_settings: ConvergenceSettings = convergence_settings

        # store residual values
        self.rel_disp_val: Array = jnp.zeros(())
        self.abs_disp_val: Array = jnp.zeros(())
        self.rel_force_val: Array = jnp.zeros(())
        self.abs_force_val: Array = jnp.zeros(())

        # convergence status
        self.converged: Array = jnp.zeros((), dtype=bool)
        self.converged_abs_disp: Array = jnp.zeros((), dtype=bool)
        self.converged_rel_disp: Array = jnp.zeros((), dtype=bool)
        self.converged_rel_force: Array = jnp.zeros((), dtype=bool)
        self.converged_abs_force: Array = jnp.zeros((), dtype=bool)

        # flags for other convergence failure modes
        self.final_iter: Array = jnp.zeros((), dtype=bool)
        self.has_nan: Array = jnp.zeros((), dtype=bool)

    def update(
            self,
            delta_disp: Array | None,
            total_disp: Array | None,
            delta_force: Array | None,
            total_force: Array | None,
    ) -> None:
        r"""
        :param delta_disp: Difference in displacement vector between current and previous iteration.
        :param total_disp: Total displacement for time step, used for relative convergence calculation, typically the
        current solution vector.
        :param delta_force: Residual force vector, used for force convergence calculation.
        :param total_force: Total force vector for time step, used for relative convergence calculation.
        """
        # update iteration counter
        self.i_iter += 1

        # check absolute displacement convergence
        if delta_disp is not None:
            self.abs_disp_val = jnp.linalg.norm(delta_disp)

            # NaNs are checked for with displacement magnitude
            self.has_nan = jnp.isnan(delta_disp).any()

        if self.convergence_settings.abs_disp_tol is not None:
            self.converged_abs_disp = (
                    self.abs_disp_val < self.convergence_settings.abs_disp_tol
            )

        # check relative displacement convergence:
        if self.convergence_settings.rel_disp_tol is not None:
            if total_disp is None:
                raise ValueError("total_disp cannot be None")
            max_total_elem = jnp.linalg.norm(total_disp)
            self.rel_disp_val = self.abs_disp_val / max_total_elem
            self.converged_rel_disp = (
                    jnp.nan_to_num(self.rel_disp_val, True, jnp.inf)
                    < self.convergence_settings.rel_disp_tol
            )

        if (
                self.convergence_settings.abs_force_tol is not None
                or self.convergence_settings.rel_force_tol is not None
        ):
            if delta_force is None:
                raise ValueError("delta_force cannot be None")
            self.abs_force_val = jnp.linalg.norm(delta_force)

        # check absolute force convergence
        if self.convergence_settings.abs_force_tol is not None:
            self.converged_abs_force = (
                    self.abs_force_val < self.convergence_settings.abs_force_tol
            )

        # check relative force convergence:
        if self.convergence_settings.rel_force_tol is not None:
            if total_force is None:
                raise ValueError("total_force cannot be None")
            max_total_elem = jnp.abs(total_force).max()
            self.rel_force_val = self.abs_force_val / max_total_elem
            self.converged_rel_force = (
                    jnp.nan_to_num(self.rel_force_val, True, jnp.inf)
                    < self.convergence_settings.rel_force_tol
            )

        # find convergence status of numerics (excluding failure modes such as max iterations or nans)
        self.converged = (
                                 self.converged_rel_disp
                                 | self.converged_abs_disp
                                 | self.converged_rel_force
                                 | self.converged_abs_force
                         ) & (self.i_iter > 0)

        # check for failure modes
        if self.convergence_settings.max_n_iter is not None:
            self.final_iter = self.i_iter >= self.convergence_settings.max_n_iter

    def get_status(self) -> Array:
        """Get overall convergence status."""
        return self.converged | self.has_nan | self.final_iter

    def reset_status(self) -> None:
        r"""
        Reset convergence status for next load step, setting all convergence flags to False.
        """
        false_ = jnp.zeros((), dtype=bool)
        zero_ = jnp.zeros(())
        self.converged = false_
        self.converged_abs_disp = false_
        self.converged_rel_disp = false_
        self.converged_rel_force = false_
        self.converged_abs_force = false_
        self.rel_disp_val = zero_
        self.abs_disp_val = zero_
        self.rel_force_val = zero_
        self.abs_force_val = zero_
        self.has_nan = false_
        self.final_iter = false_
        self.i_iter = jnp.zeros((), dtype=int)

    def _print_convergence_message(
            self,
            label: str,
            i_ts: int | None,
            t: Array | None,
            i_load_step: int | None,
    ) -> None:
        parts: list[str] = ["|"]
        kw: dict[str, Array | int] = {
            "i_iter": self.i_iter,
            "conv": self.converged,
            "rel_disp_val": self.rel_disp_val,
            "abs_disp_val": self.abs_disp_val,
            "rel_force_val": self.rel_force_val,
            "abs_force_val": self.abs_force_val,
        }
        if t is not None:
            parts.append("{i_ts:<8} | {t:.03e} |")
            kw["i_ts"] = i_ts  # type: ignore[assignment]
            kw["t"] = t
        if label == "Struct":
            parts.append("Struct: {i_iter:<3} |")
        else:
            parts.append("FSI: {i_iter:<3}    |")
        parts.append("{conv!s:<5} | {rel_disp_val:.03e} | {abs_disp_val:.03e} |")
        parts.append("{rel_force_val:.03e} | {abs_force_val:.03e} |")
        if i_load_step is not None:
            parts.append("{i_load_step:<2}        |")
            kw["i_load_step"] = i_load_step
        else:
            parts.append("          |")
        jax_print(" ".join(parts), verbose_level="normal", **kw)

    def print_struct_message(
            self, i_ts: int | None, t: Array | None, i_load_step: int
    ) -> None:
        """Print convergence message for structure based on status."""
        self._print_convergence_message("Struct", i_ts, t, i_load_step)

    def print_fsi_message(self, i_ts: int | None, t: Array | None) -> None:
        """Print convergence message for FSI based on status."""
        self._print_convergence_message("FSI", i_ts, t, None)

    @classmethod
    def print_header(cls, dynamic: bool) -> None:
        if dynamic:
            print_table_title(title="Dynamic Solve", inner_width=104)
            jax_print(
                "| Timestep |   Time    |    Iter     | Conv  | Rel Disp  | Abs Disp  | Rel Force | Abs Force | Load Step |",
                verbose_level="normal",
            )
        else:
            print_table_title(title="Static Solve", inner_width=81)
            jax_print(
                "|    Iter     | Conv  | Rel Disp  | Abs Disp  | Rel Force | Abs Force | Load Step |",
                verbose_level="normal",
            )
        cls.print_line(dynamic=dynamic)

    @staticmethod
    def print_line(dynamic: bool) -> None:
        print_table_line(inner_width=104 if dynamic else 81)


class AdjointStatus:
    r"""
    Console table for the backward sweep of the time-domain discrete adjoint.
    """

    _INNER_WIDTH: ClassVar[int] = 54

    @classmethod
    def print_header(cls, matrix_free: bool) -> None:
        print_table_title(
            title=f"Dynamic Adjoint ({'GMRES' if matrix_free else 'Direct'})",
            inner_width=cls._INNER_WIDTH,
        )
        jax_print(
            "| Timestep |   Time    | Conv  | Adj Norm  | Grad Norm |",
            verbose_level="normal",
        )
        cls.print_line()

    @staticmethod
    def print_message(
            i_ts: int | Array,
            t: Array,
            converged: Array,
            adj_norm: Array,
            grad_norm: Array,
    ) -> None:
        r"""
        Print one row of the adjoint sweep.
        :param i_ts: Time step index, which decrements along the sweep.
        :param t: Time at ``i_ts``.
        :param converged: Exit status of the adjoint linear solve: GMRES convergence when matrix-free,
        otherwise that the direct solve returned a finite adjoint.
        :param adj_norm: Norm of the adjoint vector at this time step.
        :param grad_norm: Norm of the design gradient accumulated so far.
        """
        jax_print(
            "| {i_ts:<8} | {t:.03e} | {conv!s:<5} | {adj_norm:.03e} | {grad_norm:.03e} |",
            i_ts=i_ts,
            t=t,
            conv=converged,
            adj_norm=adj_norm,
            grad_norm=grad_norm,
            verbose_level="normal",
        )

    @classmethod
    def print_line(cls) -> None:
        print_table_line(inner_width=cls._INNER_WIDTH)


type DesignVariableEntries = dict[str, Any]


def _map_entry(func: Callable[..., Array], entry: Any, *others: Any) -> Any:
    r"""
    Apply ``func`` to each array of a design variable entry, along with the matching arrays of ``others``.
    """
    if entry is None:
        return None
    if isinstance(entry, dict):
        return {k: func(v, *(o[k] for o in others)) for k, v in entry.items()}
    if isinstance(entry, ArrayList):
        return ArrayList([func(*vals) for vals in zip(entry, *others)])
    return func(entry, *others)


class DesignVariables:
    def __init__(self):
        # should only be used in child classes
        self.shapes: DesignVariableEntries = {}
        self.mapping: DesignVariableEntries = {}

    def to_dict(self) -> DesignVariableEntries:
        # should only be used in child classes
        return {}

    def map(self, func: Callable[[Array], Array], f_shape: tuple[int, ...]) -> Self:
        r"""
        Apply a function to every populated array.
        :param func: Function to apply to each array.
        :param f_shape: Leading objective axes of the arrays returned by ``func``.
        :return: New design variables, with unpopulated entries left as None.
        """
        entries = {k: _map_entry(func, v) for k, v in self.to_dict().items()}
        return type(self)(**entries, f_shape=f_shape)  # type: ignore

    def select_from(self, other: Self, f_shape: tuple[int, ...]) -> Self:
        r"""
        Rebuild ``other``, such as a vmapped cotangent, keeping only the entries populated in ``self``.
        :param other: Design variables to take the entries from.
        :param f_shape: Leading objective axes of ``other``.
        :return: New design variables with consistent shape bookkeeping.
        """
        entries = {
            k: getattr(other, k) if v is not None else None
            for k, v in self.to_dict().items()
        }
        return type(self)(**entries, f_shape=f_shape)  # type: ignore

    def zeros_like(self, f_shape: tuple[int, ...] = ()) -> Self:
        r"""
        Zero gradient of an objective of shape ``f_shape`` with respect to these design variables.
        """
        return self.map(lambda v: jnp.zeros((*f_shape, *v.shape)), f_shape=f_shape)

    def premultiply_adj(self, adj: Array) -> Self:
        r"""
        Contract the leading axis of every entry with an adjoint.
        :param adj: Adjoint, ``(n_f, n_adj)``.
        :return: Adjoint-Jacobian product, with ``n_f`` leading rows.
        """
        return self.map(
            lambda v: jnp.einsum("ij,j...->i...", adj, v), f_shape=(adj.shape[0],)
        )

    def with_f_shape(self, f_shape: tuple[int, ...]) -> Self:
        r"""
        Reshape the single leading axis of every entry to ``f_shape``.
        """
        return self.map(lambda v: v.reshape(*f_shape, *v.shape[1:]), f_shape=f_shape)

    def __iadd__(self, other: Self) -> Self:
        other_entries = other.to_dict()
        for name, entry in self.to_dict().items():
            if entry is not None:
                assert other_entries[name] is not None
                setattr(self, name, _map_entry(add, entry, other_entries[name]))
        return self

    def get_shapes(self) -> DesignVariableEntries:
        def _elem_shape(
                elem: Array | ArrayList | dict[str, Array | ArrayList] | None,
        ) -> (
                tuple[int, ...]
                | ArrayListShape
                | dict[str, tuple[int, ...] | ArrayListShape]
                | None
        ):
            if elem is None:
                return None
            elif isinstance(elem, dict):
                sub_dict = OrderedDict()
                for k_, v in sorted(elem.items()):
                    sub_dict[k_] = v.shape
                return sub_dict
            else:
                return elem.shape

        out_dict = OrderedDict()
        for k, var in self.to_dict().items():
            out_dict[k] = _elem_shape(var)

        return out_dict

    def make_index_mapping(self) -> tuple[DesignVariableEntries, int]:
        mapping = OrderedDict()
        cnt = 0
        for name, shape in self.shapes.items():
            if shape is not None:
                if isinstance(shape, tuple):
                    var_size = prod(shape)
                    mapping[name] = np.arange(cnt, cnt + var_size).reshape(shape)
                    cnt += var_size
                elif isinstance(shape, ArrayListShape):
                    sub_mappings = []
                    for i_arr in range(shape.n_arrays):
                        var_size = prod(shape.shapes[i_arr])
                        sub_mappings.append(
                            np.arange(cnt, cnt + var_size).reshape(shape.shapes[i_arr])
                        )
                        cnt += var_size
                    mapping[name] = ArrayList(sub_mappings)
                elif isinstance(shape, OrderedDict):
                    sub_mappings = OrderedDict()
                    for k, v in shape.items():
                        var_size = prod(v)
                        sub_mappings[k] = np.arange(cnt, cnt + var_size).reshape(v)
                        cnt += var_size
                    mapping[name] = sub_mappings
                else:
                    raise ValueError("Invalid shape type in DesignVariables.")
            else:
                mapping[name] = None
        return mapping, cnt

    def ravel_jacobian(self, f_size: int, x_size: int) -> Array:
        def _inner_ravel(
                var: Array | ArrayList | dict[str, Array | ArrayList],
        ) -> Array | None:
            if isinstance(var, Array):
                return var.reshape(f_size, -1)
            elif isinstance(var, ArrayList):
                sub_parts: list[Array] = []
                for sub_var in var:
                    sub_r = _inner_ravel(sub_var)
                    if sub_r is not None:
                        sub_parts.append(sub_r)
                return jnp.concatenate(sub_parts, axis=-1)
            elif isinstance(var, dict):
                if not var:
                    return None
                dict_parts: list[Array] = []
                for k in sorted(var.keys()):
                    dict_r = _inner_ravel(var[k])
                    if dict_r is not None:
                        dict_parts.append(dict_r)
                return jnp.concatenate(dict_parts, axis=-1)
            else:
                raise TypeError("Invalid variable type in DesignVariables.")

        parts: list[Array] = []
        for value in self.to_dict().values():
            if value is None:
                continue
            r = _inner_ravel(value)
            if r is not None:
                parts.append(r)
        arr = jnp.concatenate(parts, axis=1) if parts else jnp.zeros((f_size, 0))
        check_arr_shape(arr, (f_size, x_size), "Internal Jacobian")
        return arr

    def ravel(self) -> Array:
        parts: list[Array] = []
        for var in self.to_dict().values():
            if var is None:
                continue
            elif isinstance(var, Array | ArrayList):
                parts.append(var.ravel())
            elif isinstance(var, dict):
                parts.extend(var[k].ravel() for k in sorted(var))
            else:
                raise TypeError("Invalid variable type in DesignVariables.")
        return jnp.concatenate(parts) if parts else jnp.zeros(0)

    def reshape(self, *args: int) -> Array:
        return self.ravel().reshape(*args)

    def norm(self) -> Array:
        """Euclidean norm over every populated entry, or zero when none are populated."""
        if all(var is None for var in self.to_dict().values()):
            return jnp.zeros(())
        return jnp.linalg.norm(self.ravel())

    def from_adjoint(
            self, f_shape: tuple[int, ...], df_dx: Array
    ) -> DesignVariableEntries:
        out_dict = OrderedDict()
        for name in self.shapes:
            if (this_mapping := self.mapping[name]) is not None:
                if isinstance((this_shapes := self.shapes[name]), tuple):
                    out_dict[name] = df_dx[:, this_mapping].reshape(
                        *f_shape, *this_shapes
                    )
                elif isinstance((this_shapes := self.shapes[name]), ArrayListShape):
                    subarrays = []
                    for i_arr in range(this_shapes.n_arrays):
                        subarrays.append(
                            df_dx[:, this_mapping[i_arr]].reshape(
                                *f_shape, *this_shapes.shapes[i_arr]
                            )
                        )
                    out_dict[name] = ArrayList(subarrays)
                elif isinstance((this_shapes := self.shapes[name]), dict):
                    subarrays = OrderedDict()
                    for k, v in this_shapes.items():
                        subarrays[k] = df_dx[:, this_mapping[k]].reshape(*f_shape, *v)
                    out_dict[name] = subarrays
                else:
                    raise ValueError("Invalid shape type in DesignVariables.")
            else:
                out_dict[name] = None
        return out_dict

    def unravel_jacobian(self, jac: Array) -> Self:
        r"""
        Inverse of :meth:`ravel_jacobian`, with the column layout of these design variables.
        :param jac: Raveled Jacobian, ``(n_f, n_x)``.
        :return: Design variables with ``n_f`` leading rows.
        """
        f_shape = (jac.shape[0],)
        return self.split_adjoint(self.from_adjoint(f_shape, jac), f_shape=f_shape)

    def split_adjoint(
            self, d_f_d_x: DesignVariableEntries, f_shape: tuple[int, ...]
    ) -> Self:
        r"""
        Build design variables from a dictionary of gradients, as returned by :meth:`from_adjoint`.
        """
        return type(self)(**d_f_d_x, f_shape=f_shape)  # type: ignore

    @classmethod
    def concatenate(cls, *dvs: DesignVariables) -> Self:
        dict_dvs = [dv.to_dict() for dv in dvs]

        f_shape = 0
        out_dict = {}
        for key in dict_dvs[0]:
            if all(dict_dv[key] is None for dict_dv in dict_dvs):
                out_dict[key] = None
            elif all(isinstance(dict_dv[key], Array) for dict_dv in dict_dvs):
                out_dict[key] = jnp.concatenate(
                    [dict_dv[key] for dict_dv in dict_dvs],  # type: ignore
                    axis=0,
                )
                f_shape = out_dict[key].shape[0]
            elif all(isinstance(dict_dv[key], ArrayList) for dict_dv in dict_dvs):
                out_dict[key] = ArrayList(
                    [
                        jnp.concatenate(
                            [dict_dv[key][i_arr] for dict_dv in dict_dvs],  # type: ignore
                            axis=0,
                        )
                        for i_arr in range(len(dict_dvs[0][key]))  # type: ignore
                    ]
                )
                f_shape = out_dict[key][0].shape[0]
            elif all(isinstance(dict_dv[key], dict) for dict_dv in dict_dvs):
                out_dict[key] = {}
                for subkey in dict_dvs[0][key]:  # type: ignore
                    out_dict[key][subkey] = jnp.concatenate(
                        [dict_dv[key][subkey] for dict_dv in dict_dvs]  # type: ignore
                    )
                    f_shape = out_dict[key][subkey].shape[0]
            else:
                raise ValueError("Invalid shape type in DesignVariables.")
        return type(dvs[0])(**out_dict, f_shape=(f_shape,))  # type: ignore
