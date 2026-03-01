import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from lpvrv.constants import MU_EARTH

from .abs_eom import twobp
from .orbits import (
    cartesian_to_lvlh,
    keplerian_to_cartesian,
    perifocal_to_cartesian,
)


def get_elliptical_reference(
    target_kep0: np.ndarray,
    delta_r: float,
    alpha: float,
    beta: float,
    phi_v: float,
    delta_lambda: float,
    n_interp: int = 1000,
):
    """
    Generates a periodic relative orbit reference trajectory based on the
    work of Biria and Russell.

    The relative orbit is parameterized by the
    parameters delta_r, alpha, beta, phi_v, and delta_lambda which
    define a 5-degree of freedom family subject to the constraint
    that the absolute orbit of the chaser has the same period of
    the target by having the same semi-major axis.

    The relative orbit parameterization makes use of the
    following coordinate systems:
    - The R frame: centered on the Earth, rotated same as LVLH frame;
    - The H frame: LVLH frame (centered on target);
    - The P frame: centered on the Earth, perifocal frame of the target.

    The parameterization takes place as follows:
    - The relative position is parameterized in the R frame as a function of delta_r, alpha, and beta;
    - The relative velocity is parameterized in the P frame as a function of phi_v and delta_lambda;
    - The initial conditions are transformed to the inertial frame and propagated using the two body problem dynamics.

    The initial conditions in the perifocal frame are rotated by the perifocal --> inertial
    rotation matrix to get the initial conditions in the inertial frame. The initial conditions are then propagated using the two
    body problem dynamics, and the resulting trajectory is transformed back to the LVLH frame.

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
    t_eval_nd = jnp.linspace(0, 2 * np.pi, n_interp)

    e = target_kep0[1]
    nu_0 = target_kep0[5]
    target_cart = keplerian_to_cartesian(target_kep0_nd)
    r_C = np.linalg.norm(target_cart[:3])
    a_C = target_kep0_nd[0]

    R_Q_P = np.array(
        [
            [np.cos(nu_0), np.sin(nu_0), 0],
            [-np.sin(nu_0), np.cos(nu_0), 0],
            [0, 0, 1],
        ]
    )

    R_r_D = np.array(
        [
            r_C + delta_r * np.cos(alpha),
            delta_r * np.sin(alpha) * np.cos(beta),
            delta_r * np.sin(alpha) * np.sin(beta),
        ]
    )
    P_r_D = R_Q_P.T @ R_r_D

    r_D = np.linalg.norm(R_r_D)
    a_D = a_C

    v_D = np.sqrt(2 / r_D - 1 / a_D)

    lambda_vc = np.arctan2(e + np.cos(nu_0), -np.sin(nu_0))

    P_v_D = v_D * np.array(
        [
            np.cos(phi_v) * np.cos(delta_lambda + lambda_vc),
            np.cos(phi_v) * np.sin(delta_lambda + lambda_vc),
            np.sin(phi_v),
        ]
    )

    # perifocal state --> keplerian chaser
    chaser_perifocal = np.concatenate([P_r_D, P_v_D])

    # keplerian chaser --> inertial chaser
    chaser_cart = perifocal_to_cartesian(chaser_perifocal, target_kep0_nd)

    def ode(t, state):
        chaser_dot = twobp(state[:6])
        target_dot = twobp(state[6:])
        return jnp.concatenate([chaser_dot, target_dot])

    sol = solve_ivp(
        ode,
        (t_eval_nd[0], t_eval_nd[-1]),
        jnp.concatenate([chaser_cart, target_cart]),
        t_eval=t_eval_nd,
        rtol=1e-12,
        atol=1e-12,
    )

    # Convert the solution back to LVLH frame
    chaser_cart_sol = sol.y[:6, :].T
    target_cart_sol = sol.y[6:, :].T
    chaser_lvlh_sol = jax.vmap(cartesian_to_lvlh, in_axes=(0, 0))(
        chaser_cart_sol, target_cart_sol
    )

    def reference_fcn(t: float) -> jnp.ndarray:
        t_nd = t / TU

        return jnp.array(
            [
                jnp.interp(t_nd, t_eval_nd, chaser_lvlh_sol[:, i], period=2 * np.pi)
                for i in range(6)
            ]
        ) * jnp.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])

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
