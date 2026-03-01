import numpy as np


def th_lpv(h: float, e: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Produces LPV system matrices A(theta), B(theta) for the
    Tschauner-Hempel relative motion model.

    Parameters
    ----------
    h : float
        Angular momentum in nondimensional units.
    e : float
        Eccentricity of the target's orbit.
    theta : float
        True anomaly of the target's orbit in radians.

    Returns
    -------
    A : np.ndarray
        The state matrix of the LPV system at the given theta.
    B : np.ndarray
        The input matrix of the LPV system at the given theta.
    """

    r = h**2 / (1 + e * np.cos(theta))

    a_xx = 2 / r**3 + h**2 / r**4
    a_xy = -2 * e * np.sin(theta) / r**3
    a_xyd = 2 * h / r**2
    a_yx = 2 * e * np.sin(theta) / r**3
    a_yy = h**2 / r**4 - 1 / r**3
    a_ydx = -2 * h / r**2
    a_zz = -1 / r**3

    A = np.array(
        [
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [a_xx, a_xy, 0, 0, a_xyd, 0],
            [a_yx, a_yy, 0, a_ydx, 0, 0],
            [0, 0, a_zz, 0, 0, 0],
        ]
    )
    B = np.block([[np.zeros((3, 3))], [np.eye(3)]])
    return A, B


def th_lpv_polytopic(
    h: float, e: float, rho: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Produces polytopic LPV system matrices A(rho), B(rho) for the
    Tschauner-Hempel relative motion model.

    Parameters
    ----------
    h : float
        Angular momentum in nondimensional units.
    e : float
        Eccentricity of the target's orbit.
    rho : np.ndarray
        Vector of scheduling parameters.
        rho[0] = 1/r**3
        rho[1] = h/r**2
        rho[2] = h**2/r**4
        rho[3] = sin(theta)/r**3

    Returns
    -------
    A : np.ndarray
        The state matrix of the LPV system at the given rho.
    B : np.ndarray
        The input matrix of the LPV system at the given rho.
    """
    rho0, rho1, rho2, rho3 = rho

    a_xx = 2 * rho0 + rho2
    a_xy = -2 * e * rho3
    a_xyd = 2 * rho1
    a_yx = 2 * e * rho3
    a_yy = rho2 - rho0
    a_ydx = -2 * rho1
    a_zz = -rho0

    A = np.array(
        [
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [a_xx, a_xy, 0, 0, a_xyd, 0],
            [a_yx, a_yy, 0, a_ydx, 0, 0],
            [0, 0, a_zz, 0, 0, 0],
        ]
    )
    B = np.block([[np.zeros((3, 3))], [np.eye(3)]])
    return A, B


def get_rho_from_theta(h: float, e: float, theta: float) -> np.ndarray:
    """
    Computes the vector of scheduling parameters rho from the target's
    orbital elements.

    Parameters
    ----------
    h : float
        Angular momentum in nondimensional units.
    e : float
        Eccentricity of the target's orbit.
    theta : float
        True anomaly of the target's orbit in radians.

    Returns
    -------
    rho : np.ndarray
        Vector of scheduling parameters.
    """
    r = h**2 / (1 + e * np.cos(theta))
    rho0 = 1 / r**3
    rho1 = h / r**2
    rho2 = h**2 / r**4
    rho3 = np.sin(theta) / r**3
    return np.array([rho0, rho1, rho2, rho3])


def hcw_lti(h: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Produces LTI system matrices A, B for the Hill-Clohessy-Wiltshire
    relative motion model.
    ddot x = 3 n^2 x + 2 n dot y
    ddot y = -2 n dot x
    ddot z = -n^2 z

    n = sqrt(mu / r^3) where r is the radius
    of the target's orbit, which is related to the angular momentum h.


    Parameters
    ----------
    h : float
        Angular momentum in nondimensional units.
    Returns
    -------
    A : np.ndarray
        The state matrix of the LTI system.
    B : np.ndarray
        The input matrix of the LTI system.
    """
    n = 1 / h**3

    A = np.array(
        [
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
            [3 * n**2, 0, 0, 0, 2 * n, 0],
            [0, 0, 0, -2 * n, 0, 0],
            [0, 0, -(n**2), 0, 0, 0],
        ]
    )
    B = np.block([[np.zeros((3, 3))], [np.eye(3)]])
    return A, B


if __name__ == "__main__":
    mu_earth = 3.986e5
    r0 = 7000
    v0 = np.sqrt(mu_earth / r0)
    h = r0 * v0
    e = 0.01

    LU = r0
    TU = np.sqrt(r0**3 / mu_earth)

    h = h / (LU**2 / TU)

    A_hcw, B_hcw = hcw_lti(h)
    A_th, B_th = th_lpv(h, e, 0)

    print("HCW A:\n", A_hcw)
    print("HCW B:\n", B_hcw)
    print("TH A:\n", A_th)
    print("TH B:\n", B_th)
