# Discrete adjoint

Gradient-based design and optimisation needs the sensitivity of some quantity of interest - peak wing root bending
moment in a gust, flutter onset speed, final-time strain energy - with respect to the design variables that describe
the model. Obtaining these by finite differences costs one full nonlinear solve per design variable, which is
prohibitive for the hundreds or thousands of variables a realistic structural parametrisation carries.

The adjoint method instead costs one linear solve per scalar objective, independent of the number of design variables.
This
is what makes a spanwise stiffness or mass distribution a tractable design space. FLAPJAX implements the discrete
adjoint: the equations differentiated are the ones the solver actually converged, not the continuous equations it
approximates, so the resulting gradient is the exact derivative of the discrete solution and matches finite
differences of the solver itself to round-off.

Throughout this page $\mathbf{x}$ denotes the vector of design variables, $\mathbf{u}$ the solved degrees of freedom,
and $J$ the objective. The structural, aerodynamic and coupled adjoints all live alongside their primal counterparts;
the coupled entry points are `static_adjoint()` and `dynamic_adjoint()` on `CoupledAeroelastic`.

## Design variables as a vector

The design variables are naturally a structured object - stiffness and mass libraries, nodal coordinates, grid
coordinates, flow conditions — rather than a flat vector, and are carried as a pytree (`AeroelasticDesignVariables`).

Which gradients are requested is controlled by a `*GradsToCompute` object. Sensitivities that are not asked for are
dropped from the design-variable vector entirely rather than computed and discarded, which can at times save
computation cost.

## Static adjoint

A converged static solve satisfies a residual

$$
\mathbf{r} (\mathbf{u}, \mathbf{x}) = \mathbf{0}
$$

on the free degrees of freedom. Differentiating this constraint and the objective $J (\mathbf{u}, \mathbf{x})$ with
respect to $\mathbf{x}$, and eliminating the unknown $d\mathbf{u}/d\mathbf{x}$, gives the adjoint system

$$
\left (\frac{\partial \mathbf{r}}{\partial \mathbf{u}}\right)^{\top} \pmb{\lambda} = \left (\frac{\partial J}{\partial \mathbf{u}}\right)^{\top}
$$

followed by the total derivative

$$
\frac{d J}{d \mathbf{x}} = \frac{\partial J}{\partial \mathbf{x}} - \pmb{\lambda}^{\top} \frac{\partial \mathbf{r}}{\partial \mathbf{x}}.
$$

The matrix being factorised, $\partial \mathbf{r} / \partial \mathbf{u}$, is the same tangent operator that the primal
Newton iteration drove to convergence — for the coupled problem, the full aeroelastic tangent rather than the
structural one alone. Every partial derivative above is obtained by automatic differentiation of the residual and
objective functions, so adding a new design variable or a new objective requires no new hand-derived Jacobians.

Two modes are available through the `ad_mode` argument. Reverse mode solves the system above, costing $n_f$ linear
solves for $n_f$ objective components and nothing per design variable — the usual adjoint. For the coupled problem these
solves use GMRES by default, preconditioned with the structural tangent, so
that $\partial \mathbf{r} / \partial \mathbf{u}$
is never assembled; pass `solver_settings=AdjointSolverSettings(matrix_free=False)` for a direct solve. Forward mode
instead solves
$\partial \mathbf{r} / \partial \mathbf{u} \, (d\mathbf{u}/d\mathbf{x}) = -\partial \mathbf{r}/\partial \mathbf{x}$ for
the full sensitivity field, costing $n_x$ solves, and is only worthwhile when $d\mathbf{u}/d\mathbf{x}$ itself is of
interest or there are more objective components than design variables. Reverse mode is the default.

## Dynamic adjoint

A time-domain solve is a sequence of coupled steps, each of which converged its own residual

$$
\mathbf{r}_n (\mathbf{q}_{n-1}, \mathbf{q}_n, \mathbf{x}) = \mathbf{0},
$$

linking the state $\mathbf{q}$ at consecutive steps. For an objective accumulated over the trajectory,
$J = \sum_n J_n$, the same elimination produces a *backward* recursion in the adjoint variables

$$
\left (\frac{\partial \mathbf{r}_n}{\partial \mathbf{q}_n}\right)^{\top} \pmb{\lambda}_n = -\left[\left (\frac{\partial J_n}{\partial \mathbf{q}_n}\right)^{\top} + \left (\frac{\partial \mathbf{r}_{n+1}}{\partial \mathbf{q}_n}\right)^{\top} \pmb{\lambda}_{n+1}\right]
$$

with the gradient accumulated along the way as

$$
\frac{d J}{d \mathbf{x}} = \sum_n \left[\frac{\partial J_n}{\partial \mathbf{x}} + \pmb{\lambda}_n^{\top} \frac{\partial \mathbf{r}_n}{\partial \mathbf{x}}\right].
$$

The sweep runs from the last time step back to the first, which is the opposite direction to the primal solve: each
step's adjoint needs the one after it. The primal trajectory is kept in the solution object and read back as the sweep
proceeds, while the aerodynamic pass inside each residual evaluation is wrapped in a checkpoint so that its
intermediates are rematerialised on demand rather than all held at once.

By default the sweep is restricted to the time steps that actually matter. A gust objective such as a peak load is
typically insensitive to everything after the peak, so `dynamic_adjoint` detects the last step at which the objective
has a non-zero gradient and starts there, and `i_ts_adjoint_range` allows the window to be set explicitly.

## Chaining trim and initial conditions

When a dynamic solve starts from a static equilibrium with the same prescribed degrees of freedom, such as a clamped
wing
in a gust, nothing extra is needed. `dynamic_adjoint` carries the cotangent of $\mathbf{q}_0$ back through the static
residual with one reverse-mode solve per objective component, so $d\mathbf{u}/d\mathbf{x}$ is never formed.

A common solver sequence for a free-flying aircraft is a trim, which determines thrust, control-surface deflections and
orientation; and then a dynamic solve released from that equilibrium. A design variable perturbs both, so the
sensitivity
of the final objective has to be propagated through the whole chain. Passing `initial_trim=TrimCondition(...)` to
`dynamic_adjoint`, with the arguments given to `trim`, does this in reverse mode.

Let $\mathbf{y}$ be the trim unknowns, and let the trim drive the clamp forces $\mathbf{r}_c$ to zero while the free
degrees
of freedom satisfy $\mathbf{r}_s = \mathbf{0}$. The dynamic sweep supplies the
cotangents $\partial J / \partial \mathbf{u}$ of
the initial deformation and $\partial J / \partial \mathbf{y}$ of the trim unknowns, the latter including their action
throughout the response. Eliminating both residuals gives

$$
\frac{d J}{d \mathbf{x}} = \frac{\partial J}{\partial \mathbf{x}} - \pmb{\lambda}^{\top} \frac{\partial \mathbf{r}_s}{\partial \mathbf{x}} - \pmb{\mu}^{\top} \frac{d \mathbf{r}_c}{d \mathbf{x}}, \qquad
\pmb{\mu}^{\top} = \left (\frac{\partial J}{\partial \mathbf{y}} - \pmb{\lambda}^{\top} \frac{\partial \mathbf{r}_s}{\partial \mathbf{y}}\right) \left (\frac{d \mathbf{r}_c}{d \mathbf{y}}\right)^{+},
$$

where $\pmb{\lambda}$ is the static adjoint of $\partial J / \partial \mathbf{u}$, and $d \mathbf{r}_c$ includes the
response of the free
degrees of freedom. This costs one static adjoint solve per objective component and per trimmed force, regardless of the
number of design variables.

The sensitivities themselves are available from `trim_sensitivity` and `initial_state_sensitivity`, which use the
implicit
function theorem in forward mode. Passing the latter to `dynamic_adjoint` as `p_varphi_p_x` accounts for the initial
deformation only, and omits the direct effect of the trim unknowns on the response.

By default `dynamic_adjoint` keeps every term. Passing `approx_grads=True` reduces cost by dropping some terms which are
usually small, in the structural Jacobians and in the dependence of the aerodynamic forces on the grid.

## Adjoints of the linearised system

The quantities obtained from a [linearised system](linear.md) have their own adjoints, which follow the same pattern
of differentiating the converged equations rather than the solver.

For stability, `stability_adjoint` differentiates an objective written in terms of the continuous-time eigenvalues.
The sensitivity of a simple eigenvalue to the system matrix is

$$
\frac{\partial \lambda_{d, i}}{\partial \mathbf{A}} = \frac{\pmb{\phi}_{L, i}\, \pmb{\phi}_{R, i}^{\top}}{\pmb{\phi}_{L, i}^{\top} \pmb{\phi}_{R, i}}
$$

for left and right eigenvectors $\pmb{\phi}_L, \pmb{\phi}_R$, which combines with $\lambda_c = \ln (\lambda_d) / h$ to
give the cotangent of $\mathbf{A}$. That cotangent is then pulled back through the assembly of $\mathbf{A}$ along two
paths: the direct dependence on the design variables, and the indirect dependence through the static equilibrium the
system was linearised about, which is closed with a static adjoint solve exactly as above.

For gust loads, `gust_frf_adjoint` does the same for an objective written in terms of the frequency response
$\mathbf{H} (\omega)$, such as the RMS wing root bending moment under a turbulence spectrum. Both routines return the
primal value alongside the gradient, so the objective does not need to be evaluated twice.

## Verifying gradients

The main adjoint paths in FLAPJAX are checked against finite differences of the primal solver in the test
suite, and the [tutorials](../tutorials/index.md) show the same comparison.
