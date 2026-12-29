# Tutorials

The below tutorials showcase the capabilities of the framework, whilst giving clean working examples on how to use the
package. Each tutorial is a Jupyter notebook, and can be run interactively in a local environment. Some examples will
write ``.vtu`` and ``.pvd`` files to disk, which can be visualised in ParaView.

- Structure
    - [Geradin beam static deformation](geradin_beam_static.ipynb) - Clamped cantilever beam subject to a tip load,
      causing large deflections. The tutorial demonstrates how to set up a simple structural problem, and use the beam
      ``static_solve()`` routine to solve for the deformation when subject to follower and dead external forces.
    - [Geradin beam adjoint gradients](geradin_beam_adjoint.ipynb) - Follow-on to the static deformation tutorial that
      uses the beam ``static_adjoint()`` routine to compute the gradient of the tip vertical displacement with respect
      to the tip load and the beam bending stiffness, then verifies each against finite differences.
    - [Flying spaghetti free dynamics](flying_spaghetti.ipynb) - Free-flying beam subject to time-dependent external
      forces, making use of the beam ``dynamic_solve()`` routine to find the time-domain response.
    - [Flying spaghetti mass optimisation](flying_spaghetti_optimise.ipynb) - Follow-on to the free dynamics tutorial
      that uses the beam ``dynamic_adjoint()`` routine to drive an SLSQP outer loop, redistributing per-element mass to
      minimise the final-time strain energy of the beam subject to a total-mass constraint.
    - [Flexible double pendulum](double_pendulum.ipynb) - Two very flexible beam segments connected by a hinge joint,
      with the root mounted to a hinge. Demonstrates multibody dynamics with ``GroundedHinge`` and ``MultibodyHinge``
      constraints using the ``dynamic_solve()`` routine.
- Aeroelastic
    - [Simple HALE single-case gust response](simple_hale_single_gust.ipynb) - Free-flying high aspect ratio aircraft
      configuration subject to a one-minus-cosine gust. This first uses the aeroelastic ``trim()``
      routine to find the thrust and elevator deflection that satisfy trim conditions, before using the aeroelastic
      ``dynamic_solve()`` routine to find the time-domain response of the aircraft.
    - [Simple HALE gust response](simple_hale_gust.ipynb) - This tutorial demonstrates the same analysis as the single
      gust response,
      but utilises batching to efficiently parallelise for multiple gust cases at once.
    - [Simple HALE gust load sensitivity](simple_hale_gust_sensitivity.ipynb) - Trims the aircraft, flies it through
      a gust, and uses `dynamic_adjoint` to propagate back through both the gust response and the trim, giving the
      sensitivity of the peak wing-root bending moment to the structural design variables (stiffness, mass, payload).
    - [Simple HALE hinged wingtip gust response](simple_hale_hinged_gust.ipynb) - Variant of the above with
      free-hinging wingtips, using ``MultibodyHinge`` constraints. Demonstrates trimming a multibody aircraft, where
      the trim solver also finds the equilibrium hinge angles, before flying it through the gust as a free-flying
      body.
    - [Simple HALE bend/twist coupling optimisation](simple_hale_bend_twist_optimisation.ipynb) - Aeroelastic
      tailoring of the same aircraft. Minimises the mass that bend/twist coupling costs, subject to a cap on the peak
      wing-root bending moment in five gusts and on the trimmed angle of attack, with one coupling ratio per wing
      element. Constraint gradients come from `trim_sensitivity` and `dynamic_adjoint`,
      driving an SLSQP solve.
    - [Simple HALE vortex energy harvesting](simple_hale_vortex_energy_harvesting.ipynb) - Flies the aircraft
      through a vortex pair, and optimises the aileron, elevator and rudder time histories
      to leave with as much energy as possible. Gradients come from `dynamic_adjoint`, driving an SLSQP solve with
      control deflection, control rate and airspeed limits.
    - [Cantilever wing adjoint](cantilever_wing_adjoint.ipynb) — Cantilever wing subject to a one-minus-cosine
      gust, using the coupled ``dynamic_adjoint()`` routine to compute the gradient of
      the peak wing root bending moment with respect to structural and aerodynamic design variables.
    - [Cantilever wing polar corrections](cantilever_wing_polar_correction.ipynb) — Rectangular cantilever wing with
      tabulated airfoil polars correcting the UVLM sectional forcing, comparing a coupled static angle-of-attack
      sweep with and without the correction.
    - [X-HALE free-flying gust response](xhale_gust.ipynb) — Half-model of the X-HALE aircraft, trimmed
      with the aeroelastic ``trim()`` routine, then released as a free-flying body through a one-minus-cosine
      gust using the ``dynamic_solve()`` routine.
    - [Goland wing flutter validation](goland_wing_flutter.ipynb) — Classical bending–torsion flutter
      benchmark. Checks the clamped natural frequencies, and then sweeps the coupled ``linearise()`` eigenvalues to
      find the flutter onset speed and compares it against the published results.
    - [Patil wing verification](patil_wing_verification.ipynb) — Very flexible high-aspect-ratio wing
      benchmark. Checks the clamped natural frequencies, the geometrically nonlinear tip deflection and spanwise
      shortening under dead and follower tip loads, and the flutter onset speed, against the published results.
    - [Patil wing open-loop control](patil_wing_control.ipynb) — Open-loop control of ailerons for the
      full-span Patil wing, mounted on a central hinge and performing a roll manoeuvre. Makes use of the
      aeroelastic ``trim()`` and ``dynamic_solve()`` routines to find the time-domain response.
    - [Patil wing optimal roll manoeuvre](patil_wing_optimal_roll.ipynb) — Follow-on to the open-loop control
      tutorial that instead optimises the control-surface velocity profiles with an SLSQP outer loop, using
      gradients of a target roll angle objective from the coupled dynamic adjoint.
    - Pazy wing (both straight and swept configurations)
        - Static
          deflection [straight](straight_pazy_static_deflection.ipynb), [swept](swept_pazy_static_deflection.ipynb) —
          Grid of cases with varying root angles of attack and velocity, running the ``static_solve()`` routine
          in
          parallel. Evolution of the tip deflection is plotted.
        - Deformed mode
          frequencies [straight](straight_pazy_deformed_modes.ipynb), [swept](swept_pazy_deformed_modes.ipynb) —
          Evolution of the first five natural frequencies with tip displacement, controlled via freestream
          velocity
          and
          making use of the ``static_solve()``
          and structural ``modal()`` routines.
        - Flutter analysis [straight](straight_pazy_flutter.ipynb), [swept](swept_pazy_flutter.ipynb) — Compute
          the
          stability of the wing across a grid of angles of attack and freestream velocities using the coupled
          ``linearise()`` routine.
        - Time-domain LCO [straight](straight_pazy_lco.ipynb), [swept](swept_pazy_lco.ipynb) — Time-domain
          limit-cycle
          oscillation computation for the wing, plotting the deflection of the beam tip over time, obtained
          using
          the
          ``static_solve()`` and ``dynamic_solve()`` routines.
        - Continuous cosine gust FRF [straight](straight_pazy_gust_frf.ipynb) — Frequency sweep of the
          wingtip response to a continuous cosine gust using the ``ContinuousCosineFlowField``, obtained
          from the coupled ``linearise()`` routine's ``frf()`` method.
        - Flutter sensitivity to structural uncertainty
          [swept](swept_pazy_flutter_uncertainty.ipynb) — Uses the linear system adjoint to compute the
          sensitivity of the flutter onset velocity to the mass and stiffness parameters.
        - Continuous turbulence load uncertainty
          [swept](swept_pazy_frf_uncertainty.ipynb) — Propagates the same structural mass and stiffness
          uncertainty through to the RMS wing-root bending moment under continuous turbulence, using the
          FRF sensitivity from the coupled ``linearise()`` routine.
        - Sweep angle comparison (20°)
          [static deflection](swept_pazy_20deg_static_deflection.ipynb),
          [deformed modes](swept_pazy_20deg_deformed_modes.ipynb),
          [flutter](swept_pazy_20deg_flutter.ipynb) — Repeats the static deflection, deformed-mode-frequency,
          and flutter studies above for a 20° swept variant, comparing the swept structural model against a
          straight Pazy wing rotated kinematically by the same angle.
