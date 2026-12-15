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
computataion cost.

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
solves for $n_f$ objective components and nothing per design variable — the usual adjoint. Forward mode instead solves
$\partial \mathbf{r} / \partial \mathbf{u} \, (d\mathbf{u}/d\mathbf{x}) = -\partial \mathbf{r}/\partial \mathbf{x}$ for
the full sensitivity field, costing $n_x$ solves. Forward mode is generally more expensive, but is required when the
static sensitivities are to be fed into a subsequent dynamic adjoint, since what that needs is $d\mathbf{u}/d\mathbf{x}$
itself rather than its contraction against one
objective.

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

A common solver sequence for a free-flying aircraft is a trim, which determines thrust,
control-surface deflections and hinge angles; a static equilibrium at those settings; and then the dynamic solve
initialised from that equilibrium. A design variable perturbs all three, so the sensitivity of the final objective has
to be propagated through the whole chain.

Two helpers close this. `trim_sensitivity` differentiates the trim condition; by the implicit function theorem,
since the trim solver drives a residual to zero in exactly the same way the structural solve does, to give the
sensitivity of the trim variables to the design variables. `initial_state_sensitivity` then gives the sensitivity of
the dynamic initial condition to the design variables, which enters the dynamic adjoint as the $\mathbf{q}_0$ term
of the backward recursion.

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

Every adjoint path in FLAPJAX is checked against finite differences of the primal solver in the test
suite, and the [tutorials](../tutorials/index.md) show the same comparison.
