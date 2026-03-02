import cvxpy
import numpy as np
from scipy.linalg import sqrtm

from .rel_eom import hcw_lti


def hinf_synthesis(A, B, Q, R):
    """
    Solves the H-infinity state-feedback synthesis problem using LMIs.

    This function is based on Theorem 7.2 from the provided image, for the
    case where B_w = B_u = B.

    The objective is to find a controller K = Z * X^-1 with
    the minimum possible gamma.

    The LMI to be solved is:
    [ (AX + BZ)^T + (AX + BZ)   B^T         (CzX + DzuZ)^T ]
    [ B                         -gamma^2*I      Dzw^T          ] < 0
    [ CzX + DzuZ                Dzw         -I             ]

    with X > 0.

    Input/output considerations:
    - B_w = B_u = B
    - z = [sqrt(Q)x; sqrt(R)u], so Cz = [sqrt(Q); 0], Dzu = [0; sqrt(R)]
    - w is a disturbance, so Dzw = 0.

    Parameters
    ----------
    A : np.ndarray
        State matrix.
    B : np.ndarray
        Input matrix.
    Q : np.ndarray
        State cost matrix for the pseudo-LQR objective.
    R : np.ndarray
        Control cost matrix for the pseudo-LQR objective.
    Returns
    -------
    K : np.ndarray
        The state-feedback gain matrix.
    """
    n = A.shape[0]  # state dimension
    m = B.shape[1]  # input dimension

    # LMI variables
    X = cvxpy.Variable((n, n), symmetric=True)
    Z = cvxpy.Variable((m, n))
    gam_sq = cvxpy.Variable()  # gamma^2 for numerical stability

    # Decompose Q and R for the output equation z
    Q_half = sqrtm(Q)
    R_half = sqrtm(R)

    # From z = [sqrt(Q)x; sqrt(R)u], we have:
    # Cz = [sqrt(Q); 0] and Dzu = [0; sqrt(R)]
    Cz = np.vstack([Q_half, np.zeros((m, n))])
    Dzu = np.vstack([np.zeros((n, m)), R_half])

    # Disturbance w does not directly affect the output z, so Dzw = 0.
    # The size of Dzw is (n_z, n_w). n_z = n+m, n_w = m.
    Dzw = np.zeros((n + m, m))

    # LMI definition from Theorem 7.2
    LMI11 = A @ X + B @ Z + (A @ X + B @ Z).T
    LMI12 = B
    LMI13 = (Cz @ X + Dzu @ Z).T

    LMI21 = B.T
    LMI22 = -(gam_sq) * np.eye(m)
    LMI23 = Dzw.T

    LMI31 = Cz @ X + Dzu @ Z
    LMI32 = Dzw
    LMI33 = -np.eye(n + m)

    LMI = cvxpy.bmat(
        [
            [LMI11, LMI12, LMI13],
            [LMI21, LMI22, LMI23],
            [LMI31, LMI32, LMI33],
        ]
    )
    eps = 1e-3

    # Constraints
    constraints = [
        X >> eps * np.eye(n),
        LMI << -eps * np.eye(LMI.shape[0]),
    ]

    # Problem definition and solving
    # We just need a feasible solution, so the objective is constant.
    problem = cvxpy.Problem(cvxpy.Minimize(gam_sq), constraints)
    problem.solve()

    if problem.status not in ["infeasible", "unbounded"]:
        # Reconstruct controller gain
        print(f"Optimal gamma: {np.sqrt(gam_sq.value):.3f}")
        K = Z.value @ np.linalg.inv(X.value)
        return K
    else:
        raise ValueError("H-infinity synthesis LMI is infeasible.")


def get_hcw_hinf_controller(target_kep0, Q, R):
    """
    Get a H-infinity controller for the HCW dynamics.
    """
    h = np.sqrt(target_kep0[0])
    A, B = hcw_lti(h)
    K = hinf_synthesis(A, B, Q, R)

    def control_law(chaser_lvlh, target_lvlh, theta):
        return K @ (chaser_lvlh - target_lvlh)

    return control_law
