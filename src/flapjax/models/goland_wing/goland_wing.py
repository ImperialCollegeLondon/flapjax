from jax import Array
from jax import numpy as jnp

from flapjax.aero.data_structures import GridDiscretisation
from flapjax.aero.flowfields import ConstantFlowField, FlowField
from flapjax.aero.utils import make_rectangular_grid
from flapjax.aero.uvlm import UVLM
from flapjax.algebra.so3 import vec_to_skew
from flapjax.coupled import CoupledAeroelastic
from flapjax.structure import BeamStructure

SEMI_SPAN = 6.096
CHORD = 1.8288
EA = 0.33  # elastic axis normalised chordwise position
CG = 0.43  # centre of mass normalised chordwise postion
MASS = 35.71  # mass per unit length
I_THETA = 8.64  # torsional inertia
EI_FLAP = 9.77e6  # out-of-plane bending stiffness
EI_CHORD = 1.0e7  # in-plane bending stiffness
GJ = 0.99e6  # torsional stiffness

RHO = 1.225  # Goland's flutter speed is a sea-level result
I_FLAP_FRACTION = 0.1  # flap-wise inertia as a fraction of the other terms

K_RIGID = 1e9  # axial and shear stiffnesses


def generate_goland_wing(
        n_nodes: int = 17,
        m: int = 8,
        m_star: int = 80,
        flowfield: FlowField | None = None,
        aoa: float | Array = 0.0,
        gravity: bool | Array = False,
        mirror: bool = True,
        variable_disc_wake: bool = False,
        custom_dt: float | None = None,
        eiz: float | Array = EI_FLAP,
        eiy: float | Array = EI_CHORD,
        gj: float | Array = GJ,
        mass: float | Array = MASS,
        i_theta: float | Array = I_THETA,
) -> CoupledAeroelastic:
    r"""
    Construct the Goland wing.
    :param n_nodes: Number of structural nodes. The aerodynamic grid uses ``n_nodes - 1`` spanwise panels.
    :param m: Number of chordwise panels.
    :param m_star: Number of wake-wise panels.
    :param flowfield: Flowfield object setting the freestream. If None, a ``ConstantFlowField`` at 170 m/s
    and sea-level density is used.
    :param aoa: Root angle of attack in radians.
    :param gravity: Gravity vector, or True for standard gravity along ``-z``. Defaults to no gravity, as
    in the reference flutter analyses.
    :param mirror: If True, impose a reflection plane at the clamped root.
    :param variable_disc_wake: If True, stretch the wake panels downstream to extend the wake without
    increasing the panel count.
    :param custom_dt: Time step length. If None, the step enforcing CFL=1 on the chordwise panels is used.
    :param eiz: Out-of-plane bending stiffness.
    :param eiy: In-plane bending stiffness.
    :param gj: Torsional stiffness
    :param mass: Mass per unit length.
    :param i_theta: Sectional mass moment of inertia per unit length about the elastic axis.
    :return: CoupledAeroelastic Goland wing model.
    """
    if flowfield is None:
        flowfield = ConstantFlowField(
            u_inf=jnp.array((170.0, 0.0, 0.0)), rho=RHO, relative_motion=True
        )

    n_elem = n_nodes - 1

    # element frame: x is spanwise, y is upstream, and z is vertial
    y_vector = jnp.array((-1.0, 0.0, 0.0))

    k_cs = jnp.diag(jnp.array((K_RIGID, K_RIGID, K_RIGID, gj, eiz, eiy)))

    # centre of gravity aft of the elastic axis, expressed in the element frame
    cg = jnp.array((0.0, -(CG - EA) * CHORD, 0.0))
    skew_cg = vec_to_skew(cg)
    j_axis = jnp.diag(
        i_theta * jnp.array((1.0, I_FLAP_FRACTION, 1.0 - I_FLAP_FRACTION))
    )

    m_cs = jnp.zeros((6, 6))
    m_cs = m_cs.at[:3, :3].set(mass * jnp.eye(3))
    m_cs = m_cs.at[:3, 3:].set(-mass * skew_cg)
    m_cs = m_cs.at[3:, :3].set(mass * skew_cg)
    m_cs = m_cs.at[3:, 3:].set(j_axis)

    if isinstance(gravity, Array):
        gravity_ = gravity
    elif gravity:
        gravity_ = jnp.array((0.0, 0.0, -9.81))
    else:
        gravity_ = None

    conn = jnp.stack([jnp.arange(n_elem), jnp.arange(1, n_nodes)], axis=1)
    structure = BeamStructure(
        num_nodes=n_nodes,
        connectivity=conn,
        y_vector=y_vector,
        gravity=gravity_,
    )

    aero = UVLM(
        grid_shapes=(GridDiscretisation(m=m, n=n_elem, m_star=m_star),),
        dof_mapping=jnp.arange(n_nodes),
        mirror_point=jnp.zeros(3) if mirror else None,
        mirror_normal=jnp.array((0.0, 1.0, 0.0)) if mirror else None,
    )

    coords = jnp.zeros((n_nodes, 3)).at[:, 1].set(jnp.linspace(0.0, SEMI_SPAN, n_nodes))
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
        m_lumped=None,
        dt=dt,
        flowfield=flowfield,
        zeta_b0=zeta_b0,
        delta_w=delta_w,
        orientation_euler=jnp.array((0.0, aoa, 0.0)),
    )
