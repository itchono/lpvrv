import jax.numpy as jnp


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
