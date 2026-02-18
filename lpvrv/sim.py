from enum import Enum

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from .abs_eom import twobp
from .lqr import get_hcw_lqr_controller
from .orbits import (
    cartesian_to_lvlh,
    keplerian_to_cartesian,
    lvlh_frame,
    lvlh_to_cartesian,
    true_anomaly_from_time,
)
from .rel_eom import hcw_lti, th_lpv

MU_EARTH = 3.986e14


class FormationDynamics(Enum):
    FULL = 0
    HCW_LTI = 1
    TH_LPV = 2


def get_dyn_hcw(target_kep0, chaser_y0, **kwargs):
    """
    Chaser state is stored as LVLH state.
    """
    A, B = hcw_lti(np.sqrt(target_kep0[0]))
    Q = kwargs.get("Q", np.eye(6))
    R = kwargs.get("R", np.eye(3))
    y_target = kwargs["y_target"]

    controller = get_hcw_lqr_controller(target_kep0, y_target, Q, R)

    def dyn_hcw(t: float, y: np.ndarray) -> np.ndarray:
        u = controller(y)

        return A @ y + B @ u

    return dyn_hcw


def get_dyn_th(target_kep0, chaser_y0, **kwargs):
    """
    Chaser state is stored as LVLH state.
    """
    Q = kwargs.get("Q", np.eye(6))
    R = kwargs.get("R", np.eye(3))
    y_target = kwargs["y_target"]
    h = np.sqrt(target_kep0[0])
    e = target_kep0[1]

    controller = get_hcw_lqr_controller(target_kep0, y_target, Q, R)

    def dyn_th(t: float, y: np.ndarray) -> np.ndarray:
        theta = true_anomaly_from_time(t, target_kep0[0], target_kep0[1])
        A, B = th_lpv(h, e, theta)
        u = controller(y)

        return A @ y + B @ u

    return dyn_th


def get_dyn_full(target_kep0, chaser_y0, **kwargs):
    """
    Chaser state is stored as cartesian state.
    """

    Q = kwargs.get("Q", np.eye(6))
    R = kwargs.get("R", np.eye(3))
    y_target = kwargs["y_target"]

    # get h of the target's orbit from its initial Keplerian elements (nondimensional)
    h = np.sqrt(target_kep0[0])
    A, B = hcw_lti(h)

    controller = get_hcw_lqr_controller(target_kep0, y_target, Q, R)

    @jax.jit
    def target_orbit_at_time(t):
        a, e = target_kep0[:2]
        theta = true_anomaly_from_time(t, a, e)
        kep_at_t = jnp.array([*target_kep0[:5], theta])
        return keplerian_to_cartesian(kep_at_t)

    @jax.jit
    def dyn_full(t: float, chaser_cart: np.ndarray) -> np.ndarray:
        # compute control in LVLH frame,
        # then do dynamics in Cartesian frame
        target_cart = target_orbit_at_time(t)
        chaser_lvlh = cartesian_to_lvlh(chaser_cart, target_cart)
        C_io = lvlh_frame(target_cart)

        u_lvlh = controller(chaser_lvlh)
        u_cart = C_io @ u_lvlh

        chaser_cart_dot = twobp(chaser_cart) + jnp.concatenate((np.zeros(3), u_cart))

        return chaser_cart_dot

    return dyn_full


def simulate(
    target_kep0: np.ndarray,
    chaser_y0: np.ndarray,
    t_eval: np.ndarray,
    dynamics: FormationDynamics,
):
    """
    Simulate formation flight using the specified dynamics.

    Parameters
    ----------
    target_kep0 : Array
        Initial Keplerian elements of the target [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].
    chaser_y0 : Array
        Initial relative state of the chaser in the LVLH frame [x, y, z, vx, vy, vz] (m and m/s).
    t_eval : Array
        Time points at which to evaluate the solution (s).
    dynamics : FormationDynamics
        The dynamics model to use for the simulation.

    """
    # nondimensionalize initial conditions based on target's initial conditions
    LU = np.linalg.norm(target_kep0[0])
    TU = np.sqrt(LU**3 / MU_EARTH)

    target_kep0 = target_kep0 / np.array([LU, 1, 1, 1, 1, 1])
    chaser_y0_nd = chaser_y0 / np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])
    t_eval = t_eval / TU

    def target_orbit_at_time(t):
        a, e = target_kep0[:2]
        theta = true_anomaly_from_time(t, a, e)
        kep_at_t = jnp.array([*target_kep0[:5], theta])
        return keplerian_to_cartesian(kep_at_t)

    target_states: jnp.ndarray = jax.vmap(target_orbit_at_time)(t_eval)

    if dynamics == FormationDynamics.HCW_LTI:
        ode = get_dyn_hcw(target_kep0, chaser_y0_nd, y_target=jnp.zeros(6))
        y0 = chaser_y0_nd
    elif dynamics == FormationDynamics.TH_LPV:
        ode = get_dyn_th(target_kep0, chaser_y0_nd, y_target=jnp.zeros(6))
        y0 = chaser_y0_nd
    elif dynamics == FormationDynamics.FULL:
        ode = get_dyn_full(target_kep0, chaser_y0_nd, y_target=jnp.zeros(6))
        y0 = lvlh_to_cartesian(chaser_y0_nd, target_states[0])

    sol = solve_ivp(
        ode, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval, rtol=1e-9, atol=1e-9
    )

    chaser_states = sol.y.T

    if dynamics == FormationDynamics.FULL:
        # convert Cartesian state to LVLH relative state
        def get_chaser_lvlh_at_time(t, chaser_cart):
            target_cart = target_orbit_at_time(t)
            return cartesian_to_lvlh(chaser_cart, target_cart)

        chaser_states = jax.vmap(get_chaser_lvlh_at_time)(t_eval, chaser_states)

    target_states = target_states.at[:, :3].multiply(LU).at[:, 3:].multiply(LU / TU)
    chaser_states = chaser_states * np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

    return target_states, chaser_states
