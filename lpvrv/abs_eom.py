import jax.numpy as jnp

EARTH_J2 = 1.08263e-3
EARTH_RADIUS = 6378e3


def twobp(state: jnp.ndarray) -> jnp.ndarray:
    """
    Two-body problem equations of motion in Cartesian coordinates.

    Uses non-dimensionalized units where the gravitational parameter mu = 1.
    """
    pos = state[:3]
    vel = state[3:]

    r = jnp.linalg.norm(pos)
    acc = -pos / r**3  # Gravitational acceleration
    return jnp.concatenate((vel, acc))


def j2_perturbation(state: jnp.ndarray, LU: float) -> jnp.ndarray:
    """
    J2 perturbation acceleration in Cartesian coordinates.

    Uses non-dimensionalized units where the gravitational parameter mu = 1,
    (but LU is not necessarily Earth's radius).
    """
    R_ND = EARTH_RADIUS / LU
    pos = state[:3]
    r = jnp.linalg.norm(pos)
    z2 = pos[2] ** 2
    r2 = r**2
    tx = pos[0] / r * (5 * z2 / r2 - 1)
    ty = pos[1] / r * (5 * z2 / r2 - 1)
    tz = pos[2] / r * (5 * z2 / r2 - 3)
    factor = 1.5 * EARTH_J2 * (R_ND**2) / r**4
    return factor * jnp.array([tx, ty, tz])
