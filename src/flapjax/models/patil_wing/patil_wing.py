from jax import Array
from jax import numpy as jnp

from flapjax.aero.data_structures import GridDiscretisation
from flapjax.aero.flowfields import ConstantFlowField, FlowField
from flapjax.aero.utils import add_control_surface, make_rectangular_grid
from flapjax.aero.uvlm import UVLM
from flapjax.algebra.array_utils import ArrayList
from flapjax.coupled import CoupledAeroelastic
from flapjax.structure import BeamStructure

SEMI_SPAN = 16.0
CHORD = 1.0
EA = 0.5  # elastic axis normalised chordwise position
CG = 0.5  # centre of mass normalised chordwise position
MASS = 0.75  # mass per unit length
I_THETA = 0.1  # torsional inertia
EI_FLAP = 2.0e4  # out-of-plane bending stiffness
EI_CHORD = 4.0e6  # in-plane bending stiffness
GJ = 1.0e4  # torsional stiffness

RHO = 0.0889  # 20 km altitude density
I_FLAP_FRACTION = 0.1  # out-of-plane inertia as a fraction of the other terms

K_RIGID = 1e9  # axial and shear stiffnesses

BODY_MASS = 75.0 - 2.0 * MASS * SEMI_SPAN  # centreline mass bringing the total to 75 kg


def generate_patil_wing(
        n_nodes: int = 17,
        m: int = 8,
        m_star: int = 80,
        flowfield: FlowField | None = None,
        aoa: float | Array = 0.0,
        gravity: bool | Array = False,
        mirror: bool = True,
        full_span: bool = False,
        body_mass: float | Array = BODY_MASS,
        ailerons: bool = False,
        sigma: float | Array = 1.0,
        variable_disc_wake: bool = False,
        custom_dt: float | None = None,
        eiz: float | Array = EI_FLAP,
        eiy: float | Array = EI_CHORD,
        gj: float | Array = GJ,
        mass: float | Array = MASS,
        i_theta: float | Array = I_THETA,
) -> CoupledAeroelastic:
    r"""
    Construct the high-altitude long-endurance wing, either as a half wing clamped at the root, which is the form
    the published frequencies, tip deflections and flutter speed are quoted for, or, with ``full_span``, as both
    wings carrying a body mass at the centreline, which is the form the rolling manoeuvres use.
    :param n_nodes: Number of structural nodes, spanning the half wing or, with ``full_span``, the whole wing. The
    aerodynamic grid uses ``n_nodes - 1`` spanwise panels.
    :param m: Number of chordwise panels.
    :param m_star: Number of wake-wise panels.
    :param flowfield: Flowfield object setting the freestream. If None, a ``ConstantFlowField`` at 32 m/s and the
    20 km altitude density is used.
    :param aoa: Root angle of attack in radians.
    :param gravity: Gravity vector, or True for standard gravity along ``-z``. Defaults to no gravity, as in the
    reference flutter analyses.
    :param mirror: If True, impose a reflection plane at the clamped root. Ignored when ``full_span`` is set.
    :param full_span: If True, model both wings with a body mass at the centreline instead of the clamped half wing.
    :param body_mass: Centreline body mass, used only when ``full_span`` is set.
    :param ailerons: If True, add ``left_aileron`` and ``right_aileron`` control surfaces over the aft quarter chord
    of the outboard quarter of each wing. Requires ``full_span``.
    :param sigma: Stiffness multiplier on the torsional and out-of-plane bending stiffnesses, leaving the much
    stiffer in-plane bending untouched.
    :param variable_disc_wake: If True, stretch the wake panels downstream to extend the wake without increasing the
    panel count.
    :param custom_dt: Time step length. If None, the step enforcing CFL=1 on the chordwise panels is used.
    :param eiz: Out-of-plane bending stiffness.
    :param eiy: In-plane bending stiffness.
    :param gj: Torsional stiffness.
    :param mass: Mass per unit length.
    :param i_theta: Sectional mass moment of inertia per unit length about the elastic axis.
    :return: CoupledAeroelastic Patil wing model.
    """
    if ailerons and not full_span:
        raise ValueError("ailerons requires full_span, as one sits on each wing")

    if flowfield is None:
        flowfield = ConstantFlowField(
            u_inf=jnp.array((32.0, 0.0, 0.0)), rho=RHO, relative_motion=True
        )

    n_elem = n_nodes - 1

    # element frame: x is spanwise, y is upstream, and z is vertical
    y_vector = jnp.array((-1.0, 0.0, 0.0))

    k_cs = jnp.diag(
        jnp.array((K_RIGID, K_RIGID, K_RIGID, sigma * gj, sigma * eiz, eiy))
    )

    # the elastic axis and the centre of gravity coincide, so the mass matrix stays block diagonal
    j_axis = jnp.diag(
        i_theta * jnp.array((1.0, I_FLAP_FRACTION, 1.0 - I_FLAP_FRACTION))
    )
    m_cs = jnp.zeros((6, 6))
    m_cs = m_cs.at[:3, :3].set(mass * jnp.eye(3))
    m_cs = m_cs.at[3:, 3:].set(j_axis)

    if isinstance(gravity, Array):
        gravity_ = gravity
    elif gravity:
        gravity_ = jnp.array((0.0, 0.0, -9.81))
    else:
        gravity_ = None

    if full_span:
        m_lumped = jnp.zeros((6, 6)).at[:3, :3].set(body_mass * jnp.eye(3))[None, ...]
        m_lumped_index = jnp.array(n_elem // 2, dtype=int)
        span = jnp.linspace(-SEMI_SPAN, SEMI_SPAN, n_nodes)
    else:
        m_lumped, m_lumped_index = None, None
        span = jnp.linspace(0.0, SEMI_SPAN, n_nodes)

    conn = jnp.stack([jnp.arange(n_elem), jnp.arange(1, n_nodes)], axis=1)
    structure = BeamStructure(
        num_nodes=n_nodes,
        connectivity=conn,
        y_vector=y_vector,
        gravity=gravity_,
        m_lumped_index=m_lumped_index,
    )

    def aero_grid_func(
            x0: ArrayList, *, left_aileron: Array, right_aileron: Array
    ) -> ArrayList:
        # positive is surface up for both ailerons, so a roll needs opposite deflections
        grid = add_control_surface(
            grid=x0[0],
            angle=left_aileron,
            m_slice=slice(int(0.75 * m), None),
            n_slice=slice(0, n_elem // 4 + 1),
        )
        grid = add_control_surface(
            grid=grid,
            angle=right_aileron,
            m_slice=slice(int(0.75 * m), None),
            n_slice=slice(-n_elem // 4 - 1, None),
        )
        return ArrayList([grid])

    reflect = mirror and not full_span
    aero = UVLM(
        grid_shapes=(GridDiscretisation(m=m, n=n_elem, m_star=m_star),),
        dof_mapping=jnp.arange(n_nodes),
        mirror_point=jnp.zeros(3) if reflect else None,
        mirror_normal=jnp.array((0.0, 1.0, 0.0)) if reflect else None,
        grid_func=aero_grid_func if ailerons else None,  # type: ignore[arg-type]
    )

    coords = jnp.zeros((n_nodes, 3)).at[:, 1].set(span)
    zeta_b0 = make_rectangular_grid(m=m, n=n_elem, chord=CHORD, ea=EA)
    dt = CHORD / (flowfield.u_inf_mag * m) if custom_dt is None else custom_dt

    if variable_disc_wake:
        m_base = 3 * m
        wake_delta = (
            jnp.ones(m_star).at[m_base:].set(jnp.logspace(0.0, 1.3, m_star - m_base))
        )
        delta_w = wake_delta * dt * flowfield.u_inf_mag
    else:
        delta_w = None

    return CoupledAeroelastic(
        structure=structure,
        aero=aero,
        coords=coords,
        k_cs=k_cs,
        m_cs=m_cs,
        m_lumped=m_lumped,
        dt=dt,
        flowfield=flowfield,
        zeta_b0=zeta_b0,
        delta_w=delta_w,
        cs_angles_reference={
            "left_aileron": jnp.zeros(()),
            "right_aileron": jnp.zeros(()),
        }
        if ailerons
        else None,
        orientation_euler=jnp.array((0.0, aoa, 0.0)),
    )
