import numpy as np


def twobp(state: np.ndarray) -> np.ndarray:
    """
    Two-body problem equations of motion in Cartesian coordinates.

    Uses non-dimensionalized units where the gravitational parameter mu = 1.
    """
    pos = state[:3]
    vel = state[3:]

    r = np.linalg.norm(pos)
    acc = -pos / r**3  # Gravitational acceleration
    return np.concatenate((vel, acc))
