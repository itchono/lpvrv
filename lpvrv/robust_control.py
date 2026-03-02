from itertools import product

import cvxpy
import numpy as np
from scipy.linalg import sqrtm

from .rel_eom import hcw_lti, th_lpv_polytopic


def lmi_for_hinf(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    gam_sq: cvxpy.Variable,
    X: cvxpy.Variable,
    Z: cvxpy.Variable,
):
    """
    Constructs the LMI for the H-infinity
    state-feedback synthesis problem.
    """
    n = A.shape[0]  # state dimension
    m = B.shape[1]  # input dimension

    # Decompose Q and R for the output equation z
    Q_half = sqrtm(Q)
    R_half = sqrtm(R)

    # From z = [sqrt(Q)x; sqrt(R)u], we have:
    # Cz = [sqrt(Q); 0] and Dzu = [0; sqrt(R)]
    Cz = np.vstack([Q_half, np.zeros((m, n))])
    Dzu = np.vstack([np.zeros((n, m)), R_half])

    # Disturbance w does not directly affect the output z, so Dzw = 0.
    Dzw = np.zeros((n + m, m))

    # LMI definition from Theorem 7.2
    LMI11 = A @ X + B @ Z + (A @ X + B @ Z).T
    LMI12 = B
    LMI13 = (Cz @ X + Dzu @ Z).T

    LMI21 = B.T
    LMI22 = -gam_sq * np.eye(m)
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
    return LMI


def hinf_synthesis(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    eps: float = 1e-3,
):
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
    eps : float
        Small positive constant to ensure strict inequalities in the LMIs.
        Should not be too small to cause numerical issues.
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

    LMI = lmi_for_hinf(A, B, Q, R, gam_sq, X, Z)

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


def get_hcw_hinf_controller(h: float, Q: np.ndarray, R: np.ndarray):
    """
    Get a H-infinity controller for the HCW dynamics.
    """
    A, B = hcw_lti(h)
    K = hinf_synthesis(A, B, Q, R)

    def control_law(chaser_lvlh, target_lvlh, theta):
        return K @ (chaser_lvlh - target_lvlh)

    return control_law


def polytopic_hinf_synthesis(
    A_list: list[np.ndarray],
    B_list: list[np.ndarray],
    Q: np.ndarray,
    R: np.ndarray,
    eps: float = 1e-3,
):
    """
    Solves the H-infinity state-feedback synthesis problem for a polytopic system.

    The system is defined by a set of vertices (A_i, B_i) for i = 1,...,N.
    The controller K must stabilize all vertices and achieve the H-infinity performance.

    The LMI to be solved for each vertex is:
    [ (A_iX + B_iZ)^T + (A_iX + B_iZ)   B_i^T         (CzX + DzuZ)^T ]
    [ B_i                         -gamma^2*I      Dzw^T          ] < 0
    [ CzX + DzuZ                Dzw         -I             ]

    with X > 0.

    Parameters
    ----------
    A_list : list of np.ndarray
        List of state matrices for each vertex.
    B_list : list of np.ndarray
        List of input matrices for each vertex.
    Q : np.ndarray
        State cost matrix for the pseudo-LQR objective.
    R : np.ndarray
        Control cost matrix for the pseudo-LQR objective.
    Returns
    -------
    K : np.ndarray
        The state-feedback gain matrix that works for all vertices.
    """
    n = A_list[0].shape[0]  # state dimension
    m = B_list[0].shape[1]  # input dimension

    # LMI variables
    X = cvxpy.Variable((n, n), symmetric=True)
    Z = cvxpy.Variable((m, n))
    gam_sq = cvxpy.Variable()  # gamma^2 for numerical stability

    # assemble LMIs at all operating points
    LMIs = []
    for A_i, B_i in zip(A_list, B_list):
        LMIs.append(lmi_for_hinf(A_i, B_i, Q, R, gam_sq, X, Z))

    constraints = [X >> eps * np.eye(n)] + [
        LMI << -eps * np.eye(LMI.shape[0]) for LMI in LMIs
    ]
    problem = cvxpy.Problem(cvxpy.Minimize(gam_sq), constraints)
    problem.solve()
    if problem.status not in ["infeasible", "unbounded"]:
        print(f"Optimal gamma: {np.sqrt(gam_sq.value):.3f}")
        K = Z.value @ np.linalg.inv(X.value)
        return K
    else:
        raise ValueError("Polytopic H-infinity synthesis LMI is infeasible.")


def rho4_extrema(h, e):
    """
    Computes the extrema of the 4th scheduling parameter rho_4 = sin(theta)/r^3
    over one orbit, which is needed for the polytopic synthesis.

    This is equivalent to a rootfinding problem
    with the condition (1 + e cos(theta)) - 3 e sin(theta) tan(theta) = 0.

    if we call that f(theta), then
    f'(theta) = -e sin(theta) - 3 e cos(theta) tan(theta) - 3 e sin(theta) sec^2(theta)

    and we can rootfind using Newton's method from an initial guess of pi/2.
    """

    if e == 0:
        # extremal thetas are pi/2 and 3pi/2 for circular orbits
        r = h**2  # semilatus rectum at 90 degrees
        return [-1 / r**3, 1 / r**3]

    # use Newton's method to find roots of f'(theta)
    def f(theta):
        return (1 + e * np.cos(theta)) - 3 * e * np.sin(theta) * np.tan(theta)

    def fp(theta):
        return (
            -e * np.sin(theta)
            - 3 * e * np.cos(theta) * np.tan(theta)
            - 3 * e * np.sin(theta) / np.cos(theta) ** 2
        )

    theta_guess = np.pi / 2
    for _ in range(100):
        f_val = f(theta_guess)
        fp_val = fp(theta_guess)
        if abs(fp_val) < 1e-6:
            break  # avoid division by zero
        theta_guess -= f_val / fp_val

    theta_extrema = [theta_guess, 2 * np.pi - theta_guess]
    r_extrema = h**2 / (1 + e * np.cos(theta_extrema))
    rho_4_extrema = np.sin(theta_extrema) / r_extrema**3
    return rho_4_extrema.tolist()


def get_polytopic_hinf_controller(h, e, Q, R):
    # form vertices in "rho" space
    r_min = h**2 / (1 + e)
    r_max = h**2 / (1 - e)

    # rho1 = 1/r**3
    rho_1_range = [1 / r_max**3, 1 / r_min**3]

    # rho2 = h/r**2
    rho_2_range = [h / r_max**2, h / r_min**2]

    # rho3 = h**2/r**4
    rho_3_range = [h**2 / r_max**4, h**2 / r_min**4]

    # solve transcendental equation to get theta
    rho_4_range = rho4_extrema(h, e)

    rho_product = list(product(rho_1_range, rho_2_range, rho_3_range, rho_4_range))

    AB_list = [th_lpv_polytopic(h, e, rho) for rho in rho_product]
    A_list, B_list = zip(*AB_list)

    K = polytopic_hinf_synthesis(A_list, B_list, Q, R)

    def control_law(chaser_lvlh, target_lvlh, theta):
        return K @ (chaser_lvlh - target_lvlh)

    return control_law


def polytopic_gs_hinf_synthesis(A_list, B_list, Q, R):
    """
    Solves the H-infinity state-feedback synthesis problem for a polytopic system
    using gridding and vertex-separating synthesis.

    This is a more conservative approach than the full polytopic synthesis, but can be
    computationally more tractable for large systems.

    The controller K is composed of multiple gains K_i, each designed for a specific vertex (A_i, B_i). The control law
    is then a convex combination of the gains based on the current state or parameters, which is gain
    scheduled across the vertices.

    Parameters
    ----------
    A_list : list of np.ndarray
        List of state matrices for each vertex.
    B_list : list of np.ndarray
        List of input matrices for each vertex.
    Q : np.ndarray
        State cost matrix for the pseudo-LQR objective.
    R : np.ndarray
        Control cost matrix for the pseudo-LQR objective.
    Returns
    -------
    K_list : list of np.ndarray
        List of state-feedback gain matrices, one for each vertex.
    """
    n = A_list[0].shape[0]  # state dimension
    m = B_list[0].shape[1]  # input dimension

    X = cvxpy.Variable((n, n), symmetric=True)
    Z_list = [cvxpy.Variable((m, n)) for _ in A_list]
    gam_sq = cvxpy.Variable()  # gamma^2 for numerical stability

    # assemble LMIs at all operating points
    LMIs = []

    for A_i, B_i, Z_i in zip(A_list, B_list, Z_list):
        LMIs.append(lmi_for_hinf(A_i, B_i, Q, R, gam_sq, X, Z_i))
