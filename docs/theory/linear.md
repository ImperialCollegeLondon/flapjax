# Linearised aeroelastic system

Many aeroelastic questions are properties of the system about an equilibrium rather than of the nonlinear time-domain
response itself: whether a mode is damped or divergent, at what speed flutter onsets, and how much wing root bending
moment a given turbulence spectrum produces. These are efficiently evaluated using a linear system about a converged
nonlinear static
solution.

The code is implemented in `LinearCoupled`, in [`flapjax.coupled.linear`](../reference/coupled.md), and is built by
calling `linearise()` on a coupled case with a converged static solution.

## State-space form

Both the structural and the aerodynamic solvers already advance the system across one time step of length $h$.
Linearising that update about the reference gives a discrete-time state-space system

$$
\mathbf{s}_{n+1} = \mathbf{A}\, \mathbf{s}_n + \mathbf{B}\, \mathbf{u}_n, \quad \mathbf{y}_n = \mathbf{C}\, \mathbf{s}_n + \mathbf{D}\, \mathbf{u}_n
$$

where every quantity is a perturbation from its reference value. The state vector collects the aerodynamic and
structural degrees of freedom

$$
\mathbf{s} = \begin{Bmatrix} \pmb{\Gamma}_b & \pmb{\Gamma}_w & \pmb{\Gamma}_{b, n-1} & \pmb{\zeta}_w & \mathbf{q} & \dot{\mathbf{q}} \end{Bmatrix}
$$

with bound and wake circulations $\pmb{\Gamma}_b, \pmb{\Gamma}_w$, wake geometry $\pmb{\zeta}_w$, and structural
displacement and velocity $\mathbf{q}, \dot{\mathbf{q}}$. Two of these blocks are conditional: $\pmb{\Gamma}_{b, n-1}$
is only carried when the unsteady force term is active, since the apparent-mass contribution needs the previous
circulation to form $\dot{\pmb{\Gamma}}_b$, and $\pmb{\zeta}_w$ is only a state when the wake is free to move (see
below). The inputs $\mathbf{u}$ are the gust upwash sampled at the bound and wake grids, $\pmb{\nu}_b$ and
$\pmb{\nu}_w$, together with an external nodal forcing $\mathbf{f}_{\text{ext}}$; the outputs $\mathbf{y}$ are
$\mathbf{q}$ and $\dot{\mathbf{q}}$.

## Obtaining the Jacobians

The four system matrices are not derived by hand. `LinearCoupled.step` is written as an ordinary function mapping
states and inputs at step $n$ to states and outputs at step $n+1$, evaluated with the reference values substituted for
anything not being perturbed, and the blocks of $\mathbf{A}$, $\mathbf{B}$ and $\mathbf{C}$ are then taken as
Jacobians of that function with respect to each named state and input block in turn. This is the same strategy used
throughout the codebase: write the physics once as a forward evaluation, and let automatic differentiation produce
the tangent operators, so that the linear model cannot drift out of step with the nonlinear one.

Materialising these Jacobians is the expensive part of a linearisation, since it requires one AD pass per column.
The `batch_size` argument to `linearise()` bounds how many of those passes are vectorised at once, trading memory
against speed.

## Wake treatment

The `wake_type` argument selects how much freedom the wake is given in the linear model:

| `wake_type`    | Wake geometry                                                                   |
|----------------|---------------------------------------------------------------------------------|
| `"frozen"`     | Held fixed at the reference; $\pmb{\zeta}_w$ is not a state.                    |
| `"prescribed"` | Convected by the background flow; $\pmb{\zeta}_w$ becomes a state.              |
| `"free"`       | As prescribed, but also convected by the induced velocity of the vortex system. |

A frozen wake is the usual choice for flutter, where the wake geometry perturbation has little influence on the
eigenvalues but adds a large number of states. The `bound_upwash` and `wake_upwash` flags separately control whether
gust velocities at each grid enter the system as inputs, which is needed for a gust response but not for a stability
analysis.

## Modal truncation

The aerodynamic states usually outnumber the structural ones by a wide margin, but the structural block can still be
reduced by setting `n_struct_modes`. This projects the structural degrees of freedom onto the first $n$ modes of the
deformed structure. This can considerably reduce computation cost.

## Stability and flutter

`LinearCoupled.modal()` takes the eigendecomposition of $\mathbf{A}$ and converts the discrete eigenvalues to
continuous time

$$
\lambda_c = \frac{\ln \lambda_d}{h},
$$

from which the natural frequency and damping of each aeroelastic mode follow in the usual way. A mode is unstable when
$\mathrm{Re} (\lambda_c) > 0$, and the flutter onset speed is found by sweeping the freestream velocity, re-solving
the static equilibrium and re-linearising at each point, and locating the speed at which the real part of some mode
first crosses zero.

That sweep can be expensive, since every point pays for a nonlinear solve and a new set of Jacobians.
`modal_rescaled()` is a cheaper alternative: it takes one linearisation and rescales it analytically to a new
freestream velocity, density and reference chord before taking the eigendecomposition. This, however, omits the effect
of a change in equilibrium deformation.

A linearised UVLM produces a large number of eigenvalues that are not aeroelastic modes at all, principally the
heavily-damped wake convection modes, so `ModalFilter` is used to select the ones of interest. As well as keeping the
first `n_modes` sorted by frequency or damping, it can restrict the frequency and damping ranges, drop one of each
complex-conjugate pair, and require a minimum fraction of each eigenvector's energy to live in the
structural $(\mathbf{q}, \dot{\mathbf{q}})$ states via `min_struct_content`, which removes the purely aerodynamic
modes.

## Gust frequency response

For a gust input and noting $z = e^{i \omega h}$, the transfer function can be given as

$$
\mathbf{H} (\omega) = z \, \mathbf{C} \left (z \pmb{\mathcal{I}} - \mathbf{A}\right)^{-1} \mathbf{B}_g (\omega).
$$

The input matrix $\mathbf{B}_g$ is itself frequency-dependent, due to the spatial lags when a gust passes over the wing.
A harmonic gust convecting with the freestream reaches a grid vertex at streamwise station $x$ with a phase
delay, so the upwash input direction is

$$
\mathbf{g} (\omega) = e^{-i \omega x / U_{\infty}}
$$

applied to the vertical component at each vertex, and $\mathbf{B}_g$ is obtained by pushing this complex direction
through the linearised step. This gust penetration effect matters whenever the gust length is comparable to the
streamwise extent of the aircraft.

`frf()` returns $\mathbf{H}$ sampled at the requested frequencies. Passing a `FrequencyFlowField`, a Von Kármán or
Dryden turbulence spectrum, or a continuous cosine gust, weights each row by $\sqrt{S (\omega)}$, so that the
squared magnitude of the result is the response power spectral density of the output. Integrating that over frequency
gives
the RMS response to continuous turbulence, which is the usual quantity of interest for a gust load calculation.
Passing `None` instead returns the raw transfer function.
