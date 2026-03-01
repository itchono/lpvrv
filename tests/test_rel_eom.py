import numpy as np
from lpvrv.constants import MU_EARTH
from lpvrv.rel_eom import (
    get_rho_from_theta,
    hcw_lti,
    th_lpv,
    th_lpv_polytopic,
)


def test_th_polytopic_vs_nonlinear():
    # molniya orbit from scripts/ref_orbit.py
    initial_target_kep = np.array(
        [26553.4e3, 0.740969, np.radians(63.4), 0, np.radians(270), 0]
    )  # a, e, i, Omega, omega, theta

    # Nondimensionalize
    LU = initial_target_kep[0]
    TU = np.sqrt(LU**3 / MU_EARTH)
    a_nd = initial_target_kep[0] / LU
    e = initial_target_kep[1]
    h_nd = np.sqrt(a_nd * (1 - e**2))

    for theta in np.linspace(0, 2 * np.pi, 100):
        A_th, B_th = th_lpv(h_nd, e, theta)
        rho = get_rho_from_theta(h_nd, e, theta)
        A_poly, B_poly = th_lpv_polytopic(h_nd, e, rho)

        assert np.allclose(A_th, A_poly)
        assert np.allclose(B_th, B_poly)


def test_th_vs_hcw_circular():
    # circular orbit
    initial_target_kep = np.array(
        [7000e3, 0.0, np.radians(0.0), 0, 0, 0]
    )  # a, e, i, Omega, omega, theta

    # Nondimensionalize
    LU = initial_target_kep[0]
    TU = np.sqrt(LU**3 / MU_EARTH)
    a_nd = initial_target_kep[0] / LU
    e = initial_target_kep[1]
    h_nd = np.sqrt(a_nd * (1 - e**2))

    # For a circular orbit, r is constant, so theta doesn't matter for dynamics
    theta = 0.0
    A_th, B_th = th_lpv(h_nd, e, theta)
    A_hcw, B_hcw = hcw_lti(h_nd)

    assert np.allclose(A_th, A_hcw)
    assert np.allclose(B_th, B_hcw)
