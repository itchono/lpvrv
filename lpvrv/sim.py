import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from lpvrv.constants import MU_EARTH

from .abs_eom import j2_perturbation, twobp
from .control import get_hcw_lqr_controller, get_th_gs_lqr_controller
from .orbits import (
    cartesian_to_keplerian,
    cartesian_to_lvlh,
    keplerian_to_cartesian,
    lvlh_frame,
    lvlh_to_cartesian,
)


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

    match kwargs.get("controller", "hcw_lqr"):
        case "hcw_lqr":
            print("Using HCW LQR controller.")
            controller = get_hcw_lqr_controller(target_kep0, Q, R)
        case "th_gs_lqr":
            print("Using TH GSLQR controller.")
            n_grid = kwargs["n_grid"]
            controller = get_th_gs_lqr_controller(target_kep0, Q, R, n_grid)
        case "none":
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

    target_states[:, :3] *= LU
    target_states[:, 3:] *= LU / TU
    chaser_lvlh = chaser_lvlh * np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

    return target_states, chaser_lvlh, control


def simulate(
    target_kep0: np.ndarray,
    chaser_y0: np.ndarray,
    t_eval: np.ndarray,
    init_state: str = "lvlh",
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
    LU = target_kep0[0]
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
    )
    print(f"Solve completed in {sol.nfev} fevs.")

    return postprocess_sim(sol.t, sol.y.T, LU, TU, control_fcn)
