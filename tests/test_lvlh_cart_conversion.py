import numpy as np
from lpvrv.orbits import cartesian_to_lvlh, lvlh_to_cartesian
from pytest import approx


def test_cartesian_lvlh_conversion():
    target_cart = (
        np.array([1622.39, 5305.10, 3717.44, -7.29936, 0.492329, 2.48304]) * 1e3
    )
    chaser_cart = (
        np.array([1612.75, 5310.19, 3750.33, -7.35170, 0.463828, 2.46906]) * 1e3
    )

    LU = 8000e3
    TU = np.sqrt(LU**3 / 3.986e14)

    scaling_array = np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])
    target_cart_nd = target_cart / scaling_array
    chaser_cart_nd = chaser_cart / scaling_array

    chaser_lvlh = cartesian_to_lvlh(chaser_cart_nd, target_cart_nd)

    rel_pos = chaser_lvlh[:3]
    expected_rel_pos = np.array([20e3, 20e3, 20e3]) / LU

    rel_velocity = chaser_lvlh[3:]
    expected_rel_velocity = np.array([-20, 20, -5]) / (LU / TU)
    breakpoint()

    assert rel_pos == approx(expected_rel_pos, abs=1e-5)
    assert rel_velocity == approx(expected_rel_velocity, abs=1e-5)


def test_lvlh_cartesian_conversion():
    lvlh_state = np.array([20e3, 20e3, 20e3, -20, 20, -5])
    target_cart = (
        np.array([1622.39, 5305.10, 3717.44, -7.29936, 0.492329, 2.48304]) * 1e3
    )

    LU = 8000e3
    TU = np.sqrt(LU**3 / 3.986e14)

    scaling_array = np.array([LU, LU, LU, LU / TU, LU / TU, LU / TU])
    lvlh_nd = lvlh_state / scaling_array
    target_cart_nd = target_cart / scaling_array

    chaser_cart_nd = lvlh_to_cartesian(lvlh_nd, target_cart_nd)
    chaser_cart = chaser_cart_nd

    expected_chaser_cart = (
        np.array([1612.75, 5310.19, 3750.33, -7.35170, 0.463828, 2.46906]) * 1e3
    ) / scaling_array
    assert chaser_cart == approx(expected_chaser_cart, abs=1e-5)
