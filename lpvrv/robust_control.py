from itertools import product

import cvxpy
import jax.numpy as jnp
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
    Constructs the LMI for H-infinity state-feedback synthesis.

    This function builds the LMI matrix based on Theorem 7.2, which is used
    to find a state-feedback controller `K = Z * X^-1` that minimizes the H-infinity
    norm of the closed-loop system.

    The LMI is of the form:
    [ (AX + BuZ)^T + (AX + BuZ) Bw^T        (CzX + DzuZ)^T ]
    [ Bw                        -gamma^2*I      Dzw^T          ] < 0
    [ CzX + DzuZ                Dzw         -I             ]

    where `X` and `Z` are matrix variables, and `gamma` is the performance level.

    Parameters
    ----------
    A : np.ndarray
        The state matrix of the linear system.
    B : np.ndarray
        The input matrix of the linear system.
        This is split into Bu for control and Bw for disturbance. We
        add a scaling factor to indicate that perturbations are smaller.
    Q : np.ndarray
        The state weighting matrix for the performance output `z`.
    R : np.ndarray
        The control weighting matrix for the performance output `z`.
    gam_sq : cvxpy.Variable
        A CVXPY variable representing the square of `gamma`.
    X : cvxpy.Variable
        A CVXPY variable for the matrix `X > 0`.
    Z : cvxpy.Variable
        A CVXPY variable for the matrix `Z`.

    Returns
    -------
    cvxpy.Expression
        The CVXPY expression for the LMI.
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

    DISTURBANCE_FAC = 1e-1
    Bw = (
        B * DISTURBANCE_FAC
    )  # assume disturbance enters through the same channels as control, scaled down

    # LMI definition from Theorem 7.2
    LMI11 = A @ X + B @ Z + (A @ X + B @ Z).T
    LMI12 = Bw
    LMI13 = (Cz @ X + Dzu @ Z).T

    LMI21 = Bw.T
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
    eps: float,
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

        print(f"Controller gain norm: {np.linalg.norm(K):.3f}")

        return K
    else:
        raise ValueError("H-infinity synthesis LMI is infeasible.")


def get_hcw_hinf_controller(h: float, Q: np.ndarray, R: np.ndarray, eps: float):
    """
    Computes an H-infinity controller for the HCW dynamics.

    This function synthesizes a state-feedback controller for the linearized
    Hill-Clohessy-Wiltshire (HCW) equations of relative motion. The controller
    is designed to be robust to disturbances and model uncertainties, as
    measured by the H-infinity norm.

    Parameters
    ----------
    h : float
        The specific angular momentum of the target orbit.
    Q : np.ndarray
        The state cost matrix for the pseudo-LQR objective. This matrix
        penalizes deviations in the relative state.
    R : np.ndarray
        The control cost matrix for the pseudo-LQR objective. This matrix
        penalizes the use of control effort.

    Returns
    -------
    function
        A control law function that takes the chaser state, target state,
        and true anomaly, and returns the control input.
    """
    A, B = hcw_lti(h)
    K = hinf_synthesis(A, B, Q, R, eps)

    def control_law(chaser_lvlh, target_lvlh, theta):
        return K @ (chaser_lvlh - target_lvlh)

    return control_law


def polytopic_hinf_synthesis(
    A_list: list[np.ndarray],
    B_list: list[np.ndarray],
    Q: np.ndarray,
    R: np.ndarray,
    eps: float,
):
    """
    Solves the H-infinity synthesis problem for a polytopic LPV system.

    This function finds a single state-feedback controller `K` that stabilizes
    an entire family of linear systems defined by the vertices of a polytope.
    The controller is robust in the sense that it guarantees H-infinity
    performance for any system within the convex hull of the given vertices.

    The synthesis is performed by solving a set of LMIs simultaneously for all
    vertices of the polytope, using a common Lyapunov matrix `X`.

    The LMI for each vertex `i` is:
    [ (A_iX + B_iZ)^T + (A_iX + B_iZ)   B_i^T         (CzX + DzuZ)^T ]
    [ B_i                         -gamma^2*I      Dzw^T          ] < 0
    [ CzX + DzuZ                Dzw         -I             ]

    with a common `X > 0`.

    Parameters
    ----------
    A_list : list of np.ndarray
        A list of state matrices, one for each vertex of the polytope.
    B_list : list of np.ndarray
        A list of input matrices, one for each vertex of the polytope.
    Q : np.ndarray
        The state cost matrix for the pseudo-LQR objective.
    R : np.ndarray
        The control cost matrix for the pseudo-LQR objective.
    eps : float
        A small positive constant to ensure strict inequality in the LMIs.

    Returns
    -------
    K : np.ndarray
        The robust state-feedback gain matrix.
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

        print(f"Controller gain norm: {np.linalg.norm(K):.3f}")

        return K
    else:
        raise ValueError("Polytopic H-infinity synthesis LMI is infeasible.")


def rho4_extrema(h, e):
    """
    Computes the extrema of the scheduling parameter rho_4 = sin(theta)/r^3.

    The fourth scheduling parameter, `rho_4`, is a function of the true
    anomaly `theta` and the orbital radius `r`. To define the vertices of the
    polytopic system for robust control design, we need to find the minimum
    and maximum values of `rho_4` over one full orbit.

    This is equivalent to finding the roots of the derivative of `rho_4` with
    respect to `theta`, which leads to the transcendental equation:
    `(1 + e*cos(theta)) - 3*e*sin(theta)*tan(theta) = 0`.

    This function solves this equation using Newton's method to find the
    true anomalies at which the extrema occur, and then evaluates `rho_4` at
    these points.

    Parameters
    ----------
    h : float
        The specific angular momentum of the target orbit.
    e : float
        The eccentricity of the target orbit.

    Returns
    -------
    list[float]
        A list containing the minimum and maximum values of `rho_4`.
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

    theta_guess = np.pi / 2 - 0.1
    f_val = f(theta_guess)

    for _ in range(100):
        fp_val = fp(theta_guess)
        if abs(fp_val) < 1e-6:
            break  # avoid division by zero
        theta_guess -= f_val / fp_val
        f_val = f(theta_guess)

        if abs(f_val) < 1e-6:
            break  # found a root

    theta_extrema = [theta_guess, 2 * np.pi - theta_guess]
    r_extrema = h**2 / (1 + e * np.cos(theta_extrema))
    rho_4_extrema = np.sin(theta_extrema) / r_extrema**3

    return sorted(rho_4_extrema)


def th_vertices(h, e) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Computes the vertices of the polytopic system for the TH dynamics.

    For the Tschauner-Hempel (TH) equations, the system matrices depend on
    scheduling parameters that are functions of the true anomaly `theta`. To
    design a robust controller using a polytopic approach, we need to evaluate
    the system matrices at the vertices defined by the extrema of these
    scheduling parameters.

    This function computes the vertices by evaluating the TH system matrices at
    the combinations of extrema of the scheduling parameters, which include
    `rho_1 = 1/r^3`, `rho_2 = h/r^2`, `rho_3 = h^2/r^4`, and `rho_4 = sin(theta)/r^3`.

    Parameters
    ----------
    h : float
        The specific angular momentum of the target orbit.
    e : float
        The eccentricity of the target orbit.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        A list of tuples, where each tuple contains the state matrix `A` and input matrix `B` for a vertex.
    """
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

    return list(A_list), list(B_list)


def equivalent_polytopic_gamma(h, e, Q, R, X, Z, eps) -> float:
    """
    For a fixed controller (X, Z), compute
    an equivalent gamma for the full elliptical relative dynamics
    using a polytopic formulation.
    """
    A_list, B_list = th_vertices(h, e)

    n = A_list[0].shape[0]  # state dimension
    m = B_list[0].shape[1]  # input dimension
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

        return np.sqrt(gam_sq.value)
    else:
        raise ValueError("Polytopic H-infinity synthesis LMI is infeasible.")


def get_polytopic_hinf_controller(h, e, Q, R, eps):
    """
    Computes a robust H-infinity controller for the TH dynamics.

    This function designs a state-feedback controller for the Tschauner-Hempel
    (TH) equations, which describe relative motion in an elliptic orbit. The
    controller is synthesized using a polytopic approach to ensure stability
    and performance over the entire orbit, accounting for the time-varying
    nature of the dynamics.

    The scheduling parameters `rho_1` to `rho_4` define a polytope, and the
    controller is designed to be robust for all dynamics within this polytope.

    Parameters
    ----------
    h : float
        The specific angular momentum of the target orbit.
    e : float
        The eccentricity of the target orbit.
    Q : np.ndarray
        The state cost matrix for the pseudo-LQR objective.
    R : np.ndarray
        The control cost matrix for the pseudo-LQR objective.

    Returns
    -------
    function
        A control law function that takes the chaser state, target state,
        and true anomaly, and returns the control input.
    """
    K = polytopic_hinf_synthesis(*th_vertices(h, e), Q, R, eps)

    def control_law(chaser_lvlh, target_lvlh, theta):
        return K @ (chaser_lvlh - target_lvlh)

    return control_law


def polytopic_gs_hinf_synthesis(A_list, B_list, Q, R, eps):
    """
    Solves the H-infinity synthesis problem for a polytopic system
    using a gain-scheduled approach.

    This method designs a set of controllers, one for each vertex of the
    polytope, and uses a common Lyapunov matrix `X` to ensure stability.
    The resulting controller gains `K_i = Z_i * X^-1` can be scheduled
    based on the system's position within the polytope.

    This approach is generally less conservative than finding a single robust
    controller, but requires online scheduling of the controller gains.

    Parameters
    ----------
    A_list : list of np.ndarray
        A list of state matrices, one for each vertex of the polytope.
    B_list : list of np.ndarray
        A list of input matrices, one for each vertex of the polytope.
    Q : np.ndarray
        The state cost matrix for the pseudo-LQR objective.
    R : np.ndarray
        The control cost matrix for the pseudo-LQR objective.
    eps : float
        A small positive constant to ensure strict inequality in the LMIs.

    Returns
    -------
    K_list : list of np.ndarray
        A list of state-feedback gain matrices, one for each vertex.
    """
    n = A_list[0].shape[0]  # state dimension
    m = B_list[0].shape[1]  # input dimension

    X = cvxpy.Variable((n, n), symmetric=True)
    Z_list = [cvxpy.Variable((m, n)) for _ in A_list]
    gam_sq_list = [cvxpy.Variable() for _ in A_list]  # make several gammas

    # assemble LMIs at all operating points
    LMIs = []

    for A_i, B_i, Z_i, gam_sq in zip(A_list, B_list, Z_list, gam_sq_list):
        LMIs.append(lmi_for_hinf(A_i, B_i, Q, R, gam_sq, X, Z_i))

    constraints = [X >> eps * np.eye(n)] + [
        LMI << -eps * np.eye(LMI.shape[0]) for LMI in LMIs
    ]
    problem = cvxpy.Problem(cvxpy.Minimize(sum(gam_sq_list)), constraints)
    problem.solve(solver="MOSEK")  # can use MOSEK or CVXOPT
    if problem.status not in ["infeasible", "unbounded"]:
        print("-----Controller  Info-----")
        print("--------------------------")
        print("Vertex | norm(K) |  gamma")
        print("--------------------------")
        K_list = [Z_i.value @ np.linalg.inv(X.value) for Z_i in Z_list]
        for i, (K, gam_sq) in enumerate(zip(K_list, gam_sq_list)):
            gamma = np.sqrt(gam_sq.value)
            k_norm = np.linalg.norm(K)
            print(f"{i:<6} | {k_norm:<7.3f} | {gamma:<7.3f}")
        print("--------------------------")

        return K_list
    else:
        raise ValueError(
            "Polytopic gain-scheduled H-infinity synthesis LMI is infeasible."
        )


def get_polytopic_gs_hinf_controller(h, e, Q, R, eps):
    """
    Computes gain-scheduled H-infinity controllers for the TH dynamics.

    This function designs a set of state-feedback controllers for the
    Tschauner-Hempel (TH) equations, one for each vertex of the polytope
    defined by the scheduling parameters. The controllers are designed to be
    robust for their respective vertices, and can be scheduled online based on
    the system's position within the polytope.

    Parameters
    ----------
    h : float
        The specific angular momentum of the target orbit.
    e : float
        The eccentricity of the target orbit.
    Q : np.ndarray
        The state cost matrix for the pseudo-LQR objective.
    R : np.ndarray
        The control cost matrix for the pseudo-LQR objective.

    Returns
    -------
    function
        A control law function that takes the chaser state, target state,
        true anomaly, and scheduling parameters, and returns the control input.
    """
    # form vertices in "rho" space
    r_min = h**2 / (1 + e)
    r_max = h**2 / (1 - e)

    rho_1_range = [1 / r_max**3, 1 / r_min**3]
    rho_2_range = [h / r_max**2, h / r_min**2]
    rho_3_range = [h**2 / r_max**4, h**2 / r_min**4]
    rho_4_range = rho4_extrema(h, e)

    rho_product = list(product(rho_1_range, rho_2_range, rho_3_range, rho_4_range))
    rho_range = np.array(rho_product)

    K_list = polytopic_gs_hinf_synthesis(*th_vertices(h, e), Q, R, eps)

    def control_law(chaser_lvlh, target_lvlh, theta):
        # compute scheduling parameters at current theta
        r_theta = h**2 / (1 + e * jnp.cos(theta))
        rho_1 = 1 / r_theta**3
        rho_2 = h / r_theta**2
        rho_3 = h**2 / r_theta**4
        rho_4 = jnp.sin(theta) / r_theta**3

        rho_vec = jnp.array([rho_1, rho_2, rho_3, rho_4])

        rho_normed = (rho_vec - rho_range.min(axis=0)) / (
            rho_range.max(axis=0) - rho_range.min(axis=0)
        )

        # interpolate controller gains based on current rho using multilinear interpolation
        vertex_map = list(product([0, 1], repeat=4))  # 16 vertices for 4 parameters
        K_interp = jnp.zeros_like(K_list[0])
        for i, vertex in enumerate(vertex_map):
            weight = jnp.prod(
                jnp.array(
                    [
                        rho_normed[j] if vertex[j] == 1 else (1 - rho_normed[j])
                        for j in range(4)
                    ]
                )
            )
            K_interp += weight * K_list[i]
        return K_interp @ (chaser_lvlh - target_lvlh)

    return control_law
