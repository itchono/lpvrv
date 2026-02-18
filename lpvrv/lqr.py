import numpy as np
from scipy.linalg import solve_continuous_are

from .rel_eom import hcw_lti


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


def get_hcw_lqr_controller(target_kep0, target_lvlh, Q, R):
    h = np.sqrt(target_kep0[0])
    A, B = hcw_lti(h)
    K = lqr_synthesis(A, B, Q, R)

    def control_law(chaser_lvlh):
        return -K @ (chaser_lvlh - target_lvlh)

    return control_law
