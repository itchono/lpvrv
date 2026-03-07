from enum import Enum

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from lpvrv.constants import MU_EARTH

from .abs_eom import j2_perturbation, twobp
from .orbits import (
    cartesian_to_keplerian,
    cartesian_to_lvlh,
    keplerian_to_cartesian,
    lvlh_frame,
    lvlh_to_cartesian,
    true_anomaly_from_time,
)
from .rel_eom import hcw_lti
from .robust_control import (
    get_hcw_hinf_controller,
    get_polytopic_gs_hinf_controller,
    get_polytopic_hinf_controller,
)
from .simple_control import get_hcw_lqr_controller, get_th_gs_lqr_controller


class ControllerType(Enum):
    HCW_LQR = "hcw_lqr"
    TH_GS_LQR = "th_gs_lqr"
    HCW_HINF = "hcw_hinf"
    POLY_HINF = "poly_hinf"
    GS_HINF = "gs_hinf"
    NONE = "none"


def get_dyn(target_kep0: np.ndarray, LU: float, TU: float, **kwargs):
    """
    Returns the ODE for the simulation,
    based on the specified controller and its parameters in kwargs.
    """
    # design controller
    Q = kwargs.get("Q", np.eye(6))
    R = kwargs.get("R", np.eye(3))
    ref_fcn = kwargs["reference"]
    use_j2 = kwargs.get("use_j2", False)

    # get initial angular momentum and eccentricity for computing the dynamics matrices
    a0 = target_kep0[0]
    e0 = target_kep0[1]
    h0 = np.sqrt(a0 * (1 - e0**2))

    match kwargs.get("controller", ControllerType.NONE):
        case ControllerType.HCW_LQR:
            print("Using HCW LQR controller.")
            controller = get_hcw_lqr_controller(h0, Q, R)
        case ControllerType.TH_GS_LQR:
            print("Using TH GSLQR controller.")
            n_grid = kwargs["n_grid"]
            controller = get_th_gs_lqr_controller(h0, e0, Q, R, n_grid)
        case ControllerType.HCW_HINF:
            print("Using HCW H-infinity controller.")
            eps = kwargs["eps"]
            controller = get_hcw_hinf_controller(h0, Q, R, eps)
        case ControllerType.POLY_HINF:
            print("Using polytopic H-infinity controller.")
            eps = kwargs["eps"]
            controller = get_polytopic_hinf_controller(h0, e0, Q, R, eps)
        case ControllerType.GS_HINF:
            print("Using gain-scheduled H-infinity controller.")
            eps = kwargs["eps"]
            controller = get_polytopic_gs_hinf_controller(h0, e0, Q, R, eps)
        case ControllerType.NONE:
            print("No control will be applied.")
            controller = lambda chaser, ref, theta: jnp.zeros(3)
        case _:
            raise ValueError(f"Unknown controller type: {kwargs.get('controller')}")

    @jax.jit
    def dyn_control(t: float, state: np.ndarray) -> np.ndarray:
        chaser_cart = state[0:6]
        target_cart = state[6:12]
        chaser_lvlh = cartesian_to_lvlh(chaser_cart, target_cart)
        theta = cartesian_to_keplerian(target_cart)[5] % (2 * np.pi)
        ref = ref_fcn(t * TU) / np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

        return controller(chaser_lvlh, ref, theta)

    @jax.jit
    def dyn(t: float, state: np.ndarray) -> np.ndarray:
        chaser_cart = state[:6]
        target_cart = state[6:]
        C_io = lvlh_frame(target_cart)
        u_cart = C_io @ dyn_control(t, state)

        chaser_cart_dot = twobp(chaser_cart) + jnp.concatenate((np.zeros(3), u_cart))
        target_cart_dot = twobp(target_cart)

        if use_j2:
            chaser_cart_dot = chaser_cart_dot + jnp.concatenate(
                (np.zeros(3), j2_perturbation(chaser_cart, LU))
            )
            target_cart_dot = target_cart_dot + jnp.concatenate(
                (np.zeros(3), j2_perturbation(target_cart, LU))
            )

        return jnp.concatenate((chaser_cart_dot, target_cart_dot))

    return dyn, dyn_control


def postprocess_sim(
    t: np.ndarray, states: np.ndarray, LU: float, TU: float, control_fcn
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # recover control history
    control = jax.vmap(control_fcn)(t, states)
    control = control * LU / TU**2

    target_states = states[:, 6:12]
    chaser_states = states[:, 0:6]

    # convert Cartesian state to LVLH relative state
    chaser_lvlh = jax.vmap(cartesian_to_lvlh, in_axes=(0, 0))(
        chaser_states, target_states
    )

    scale_array = np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

    target_states = target_states * scale_array
    chaser_lvlh = chaser_lvlh * scale_array

    return target_states, chaser_lvlh, control


def simulate(
    target_kep0: np.ndarray,
    chaser_y0: np.ndarray,
    t_eval: np.ndarray,
    **control_kwargs,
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

    """
    # nondimensionalize initial conditions based on target's initial conditions
    LU = 6378e3
    TU = np.sqrt(LU**3 / MU_EARTH)

    target_kep0 = target_kep0 / np.array([LU, 1, 1, 1, 1, 1])
    t_eval = t_eval / TU

    target_cart0 = keplerian_to_cartesian(target_kep0)

    ode, control_fcn = get_dyn(target_kep0, LU, TU, **control_kwargs)

    chaser_y0_nd = chaser_y0 / np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])
    chaser_cart0 = lvlh_to_cartesian(chaser_y0_nd, target_cart0)

    sol = solve_ivp(
        ode,
        (t_eval[0], t_eval[-1]),
        np.concatenate((chaser_cart0, target_cart0)),
        t_eval=t_eval,
        rtol=1e-9,
        atol=1e-9,
        method="LSODA",
    )
    print(f"Solve completed in {sol.nfev} fevs.")

    return postprocess_sim(sol.t, sol.y.T, LU, TU, control_fcn)


def simulate_hcw(
    target_kep0: np.ndarray,
    chaser_y0: np.ndarray,
    t_eval: np.ndarray,
    **control_kwargs,
):
    """
    Simulate formation flight using the HCW relative equations of motion.

    Parameters
    ----------
    target_kep0 : Array
        Initial Keplerian elements of the target [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].
    chaser_y0 : Array
        Initial relative state of the chaser in the LVLH frame [x, y, z, vx, vy, vz] (m and m/s).
    t_eval : Array
        Time points at which to evaluate the solution (s).

    """
    # nondimensionalize initial conditions based on target's initial conditions
    LU = target_kep0[0]
    TU = np.sqrt(LU**3 / MU_EARTH)

    target_kep0_nd = target_kep0 / np.array([LU, 1, 1, 1, 1, 1])
    t_eval_nd = t_eval / TU
    chaser_y0_nd = chaser_y0 / np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

    # design controller
    Q = control_kwargs.get("Q", np.eye(6))
    R = control_kwargs.get("R", np.eye(3))
    ref_fcn = control_kwargs["reference"]

    controller = (
        get_hcw_lqr_controller(target_kep0_nd, Q, R)
        if control_kwargs.get("controller", "hcw_lqr") == "hcw_lqr"
        else lambda chaser, ref, theta: jnp.zeros(3)
    )

    # get HCW dynamics
    a_nd, e_nd = target_kep0_nd[:2]
    h_nd = np.sqrt(a_nd * (1 - e_nd**2))
    A, B = hcw_lti(h_nd)

    def ode(t: float, y: np.ndarray) -> np.ndarray:
        ref = ref_fcn(t * TU) / np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])
        theta = true_anomaly_from_time(t, a_nd, e_nd)
        u = controller(y, ref, theta)
        return A @ y + B @ u

    sol = solve_ivp(
        ode,
        (t_eval_nd[0], t_eval_nd[-1]),
        chaser_y0_nd,
        t_eval=t_eval_nd,
        rtol=1e-9,
        atol=1e-9,
    )
    print(f"Solve completed in {sol.nfev} fevs.")

    # Post-process
    chaser_lvlh = sol.y.T * np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

    # Compute target states
    thetas = jax.vmap(true_anomaly_from_time, in_axes=(0, None, None))(
        t_eval_nd, a_nd, e_nd
    )
    target_kep_t = np.tile(target_kep0_nd, (len(t_eval), 1))
    target_kep_t[:, 5] = thetas
    target_states_nd = jax.vmap(keplerian_to_cartesian)(target_kep_t)
    target_states = target_states_nd * np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

    # Compute control history
    refs = jax.vmap(ref_fcn)(t_eval) / np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])
    control = jax.vmap(controller)(sol.y.T, refs, thetas)
    control = control * LU / TU**2

    return target_states, chaser_lvlh, control
