import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from lpvrv.constants import MU_EARTH

from .abs_eom import twobp
from .orbits import keplerian_to_cartesian


def get_elliptical_reference(
    target_kep0: np.ndarray,
    t_eval: np.ndarray,
    delta_r: float,
    alpha: float,
    beta: float,
    phi_v: float,
    delta_lambda: float,
):
    """
    Generates a periodic relative orbit reference trajectory based on the
    work of Biria and Russell.

    Parameters
    ----------
    target_kep0 : np.ndarray
        Initial Keplerian elements of the target [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].
    t_eval : np.ndarray
        Time points at which to evaluate the solution (s).

    Returns
    -------
    reference_fcn : callable
        A function that takes time as input and returns the interpolated 6D
        state of the chaser in the LVLH frame.
    """
    # Nondimensionalize initial conditions
    LU = target_kep0[0]
    TU = np.sqrt(LU**3 / MU_EARTH)
    target_kep0_nd = target_kep0 / np.array([LU, 1, 1, 1, 1, 1])
    t_eval_nd = t_eval / TU

    e = target_kep0[1]
    nu_0 = target_kep0[5]
    target_cart = keplerian_to_cartesian(target_kep0_nd)
    r_target = np.linalg.norm(target_cart[:3])

    R_Q_P = np.array(
        [
            [np.cos(nu_0), np.sin(nu_0), 0],
            [-np.sin(nu_0), np.cos(nu_0), 0],
            [0, 0, 1],
        ]
    )

    R_r_D = np.array(
        [
            r_target + delta_r * np.cos(alpha),
            delta_r * np.sin(alpha) * np.cos(beta),
            delta_r * np.sin(alpha) * np.sin(beta),
        ]
    )
    P_r_D = R_Q_P.T @ R_r_D
    P_r_C = np.array([r_target * np.cos(nu_0), r_target * np.sin(nu_0), 0])
    P_v_C = np.array([-np.sin(nu_0), e + np.cos(nu_0), 0]) * np.sqrt(
        1 / (target_kep0_nd[0] * (1 - e**2))
    )

    r_D = np.linalg.norm(P_r_D)
    a_D = target_kep0_nd[0]

    v_D = np.sqrt(2 / r_D - 1 / a_D)

    lambda_vc = np.arctan2(P_v_C[1], P_v_C[0])

    P_v_D = v_D * np.array(
        [
            np.cos(phi_v) * np.cos(delta_lambda + lambda_vc),
            np.cos(phi_v) * np.sin(delta_lambda + lambda_vc),
            np.sin(phi_v),
        ]
    )

    def ode(t, state):
        chaser_dot = twobp(state[:6])
        target_dot = twobp(state[6:])
        return jnp.concatenate([chaser_dot, target_dot])

    sol = solve_ivp(
        ode,
        (t_eval_nd[0], t_eval_nd[-1]),
        jnp.concatenate([P_r_D, P_v_D, P_r_C, P_v_C]),
        t_eval=t_eval_nd,
        rtol=1e-12,
        atol=1e-12,
    )

    P_r_D_hist = sol.y[:3].T
    P_v_D_hist = sol.y[3:6].T
    P_r_C_hist = sol.y[6:9].T
    P_v_C_hist = sol.y[9:12].T

    P_delta_r_hist = P_r_D_hist - P_r_C_hist
    P_delta_v_hist = P_v_D_hist - P_v_C_hist

    n = np.sqrt(1 / target_kep0_nd[0] ** 3)

    # compute nu of the target at each time step
    nu_hist = np.arctan2(P_r_C_hist[:, 1], P_r_C_hist[:, 0])

    def convert_hist_to_lvlh(P_delta_r, P_delta_v, nu):
        """
        Convert a single time step of the relative state from the inertial frame to the LVLH frame.
        """
        R_Q_P_i = jnp.array(
            [
                [jnp.cos(nu), jnp.sin(nu), 0],
                [-jnp.sin(nu), jnp.cos(nu), 0],
                [0, 0, 1],
            ]
        )
        omega_i = n * (1 + e * jnp.cos(nu)) ** 2 / (1 - e**2) ** (3 / 2)

        H_delta_r = R_Q_P_i @ P_delta_r
        H_delta_v = R_Q_P_i @ P_delta_v - omega_i * jnp.array(
            [-P_delta_r[1], P_delta_r[0], 0]
        )

        return jnp.concatenate([H_delta_r, H_delta_v])

    chaser_lvlh_hist = jax.vmap(convert_hist_to_lvlh)(
        P_delta_r_hist, P_delta_v_hist, nu_hist
    )
    breakpoint()

    # fix velocities using numerical diff
    chaser_lvlh_hist = chaser_lvlh_hist.at[1:, 3:].set(
        np.diff(chaser_lvlh_hist[:, :3], axis=0) / (t_eval_nd[1] - t_eval_nd[0])
    )
    period_nd = 2 * np.pi / n

    def reference_fcn(t: float) -> jnp.ndarray:
        # INTERP IS CAUSING ISSUES!
        t_nd = t / TU  # Convert to non-dimensional time
        return jnp.array(
            [
                jnp.interp(t_nd, t_eval_nd, chaser_lvlh_hist[:, 0], period=period_nd)
                * LU,
                jnp.interp(t_nd, t_eval_nd, chaser_lvlh_hist[:, 1], period=period_nd)
                * LU,
                jnp.interp(t_nd, t_eval_nd, chaser_lvlh_hist[:, 2], period=period_nd)
                * LU,
                jnp.interp(t_nd, t_eval_nd, chaser_lvlh_hist[:, 3], period=period_nd),
                jnp.interp(t_nd, t_eval_nd, chaser_lvlh_hist[:, 4], period=period_nd),
                jnp.interp(t_nd, t_eval_nd, chaser_lvlh_hist[:, 5], period=period_nd),
            ]
        )

    return reference_fcn


def get_circular_reference(
    target_kep0: np.ndarray,
    t_eval: np.ndarray,
    R_circ: float,
    phi_0: float,
) -> callable:
    """
    Generates a circular relative orbit reference trajectory in the LVLH frame.

    Parameters
    ----------
    target_kep0 : np.ndarray
        Initial Keplerian elements of the target [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].
    t_eval : np.ndarray
        Time points at which to evaluate the solution (s).
    R_circ : float
        Radius of the circular relative orbit (m).
    phi_0 : float
        Initial phase of the circular relative orbit (rad).

    Returns
    -------
    reference_fcn : callable
        A function that takes time as input and returns the interpolated 6D
        state of the chaser in the LVLH frame.
    """
    period = 2 * np.pi * np.sqrt(target_kep0[0] ** 3 / MU_EARTH)

    def reference_fcn(t: float) -> jnp.ndarray:
        phi = t / period * 2 * np.pi + phi_0

        return R_circ * jnp.array(
            [
                1 / 2 * jnp.cos(phi),
                -jnp.sin(phi),
                jnp.cos(phi),
                -1 / 2 * 2 * np.pi / period * jnp.sin(phi),
                -2 * np.pi / period * jnp.cos(phi),
                -2 * np.pi / period * jnp.sin(phi),
            ]
        )

    return reference_fcn
