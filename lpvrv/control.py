import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_continuous_are

from .rel_eom import hcw_lti, th_lpv


def lqr_synthesis(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray
) -> np.ndarray:
    """
    Solves the continuous-time algebraic Riccati equation (CARE) for the
    given system matrices A, B and cost matrices Q, R to compute the optimal
    state feedback gain matrix K for the infinite-horizon LQR problem.

    Parameters
    ----------
    A : np.ndarray
        The state matrix of the system.
    B : np.ndarray
        The input matrix of the system.
    Q : np.ndarray
        The state cost matrix (positive semi-definite).
    R : np.ndarray
        The control cost matrix (positive definite).

    Returns
    -------
    K : np.ndarray
        The optimal state feedback gain matrix.
    """
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K


def get_hcw_lqr_controller(target_kep0, Q, R):
    h = np.sqrt(target_kep0[0])
    A, B = hcw_lti(h)
    K = lqr_synthesis(A, B, Q, R)

    def control_law(chaser_lvlh, target_lvlh, theta):
        return -K @ (chaser_lvlh - target_lvlh)

    return control_law


def get_th_gs_lqr_controller(target_kep0, Q, R, n_grid):
    h = np.sqrt(target_kep0[0])
    e = target_kep0[1]

    # synthesize LQR controller at a grid of different true anomalies
    theta_grid = np.linspace(0, 2 * np.pi, n_grid)
    K_grid = []
    for theta in theta_grid:
        A, B = th_lpv(h, e, theta)
        K = lqr_synthesis(A, B, Q, R)
        K_grid.append(K)

    K_grid = np.array(K_grid)

    # interpolate K based on the current true anomaly
    def control_law(chaser_lvlh, target_lvlh, theta):
        # interpolate K based on theta
        K_interp = jnp.zeros_like(K_grid[0])
        for i in range(K_interp.shape[0]):
            for j in range(K_interp.shape[1]):
                K_interp = K_interp.at[i, j].set(
                    jnp.interp(theta, theta_grid, K_grid[:, i, j])
                )

        return -K_interp @ (chaser_lvlh - target_lvlh)

    return control_law
