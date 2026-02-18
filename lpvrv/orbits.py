import jax
import jax.numpy as jnp
from jax.numpy import cos, sin, sqrt, tan


def cartesian_to_lvlh(
    chaser_cart: jnp.ndarray, target_cart: jnp.ndarray
) -> jnp.ndarray:
    # fit keplerian orbit to target cartesian state to get the LVLH frame
    C_io = lvlh_frame(target_cart)
    target_kep = cartesian_to_keplerian(target_cart)

    h = sqrt(target_kep[0])  # angular momentum of the target's orbit
    r = jnp.linalg.norm(target_cart[:3])
    omega = h / r**2  # angular velocity of the LVLH frame

    lvlh_position = C_io.T @ (chaser_cart[:3] - target_cart[:3])
    inertial_velocity_diff = C_io.T @ (chaser_cart[3:] - target_cart[3:])

    lvlh_velocity = inertial_velocity_diff - jnp.cross(
        jnp.array([0, 0, omega]), lvlh_position
    )

    return jnp.concatenate([lvlh_position, lvlh_velocity])


def lvlh_to_cartesian(
    chaser_lvlh: jnp.ndarray, target_cart: jnp.ndarray
) -> jnp.ndarray:
    # fit keplerian orbit to target cartesian state to get the LVLH frame
    C_io = lvlh_frame(target_cart)
    target_kep = cartesian_to_keplerian(target_cart)

    h = sqrt(target_kep[0])  # angular momentum of the target's orbit
    r = jnp.linalg.norm(target_cart[:3])
    omega = h / r**2  # angular velocity of the LVLH frame

    inertial_position = C_io @ chaser_lvlh[:3] + target_cart[:3]
    inertial_velocity = (
        C_io @ chaser_lvlh[3:]
        + target_cart[3:]
        + jnp.cross(jnp.array([0, 0, omega]), C_io @ chaser_lvlh[:3])
    )

    return jnp.concatenate([inertial_position, inertial_velocity])


def lvlh_frame(cart: jnp.ndarray) -> jnp.ndarray:
    """
    Compute basis vectors of the LVLH frame given the Cartesian state of the target,
    yielding the rotation from the LVLH frame to the inertial frame.
    """
    pos = cart[0:3]
    vel = cart[3:6]
    rhat = pos / jnp.linalg.norm(pos, ord=2)
    hvec = jnp.cross(pos, vel)
    hhat = hvec / jnp.linalg.norm(hvec, ord=2)
    vhat = jnp.cross(hhat, rhat)
    return jnp.stack([rhat, vhat, hhat], axis=-1)


def mee_to_cartesian(mee: jnp.ndarray) -> jnp.ndarray:
    """
    Convert modified equinoctial elements to Cartesian elements.
    Assumes nondimensional units where mu = 1.

    Parameters
    ----------
    mee : Array
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].

    Returns
    -------
    cart : Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).

    Notes
    -----
    Formulation from
    https://spsweb.fltops.jpl.nasa.gov/portaldataops/mpg/MPG_Docs/Source%20Docs/EquinoctalElements-modified.pdf

    """
    # unpack state vector
    a, f, g, h, k, L = mee

    # convert SMA and ecc to p
    p = a * (1 - f**2 - g**2)

    # shorthand quantities defined in the document
    al_sq = h**2 - k**2
    s_sq = 1 + h**2 + k**2
    q = 1 + f * cos(L) + g * sin(L)
    r = p / q

    # states
    pos_x = cos(L) + al_sq * cos(L) + 2 * h * k * sin(L)
    pos_y = sin(L) - al_sq * sin(L) + 2 * h * k * cos(L)
    pos_z = 2 * (h * sin(L) - k * cos(L))
    pos = r / s_sq * jnp.array([pos_x, pos_y, pos_z])

    vel_x = -(
        sin(L) + al_sq * sin(L) - 2 * h * k * cos(L) + g - 2 * f * h * k + al_sq * g
    )
    vel_y = -(
        -cos(L) + al_sq * cos(L) + 2 * h * k * sin(L) - f + 2 * g * h * k + al_sq * f
    )
    vel_z = 2 * (h * cos(L) + k * sin(L) + f * h + g * k)
    vel = sqrt(1 / p) / s_sq * jnp.array([vel_x, vel_y, vel_z])

    return jnp.concatenate([pos, vel])


def keplerian_to_mee(kep: jnp.ndarray) -> jnp.ndarray:
    """
    Convert Keplerian elements to modified equinoctial elements.

    Parameters
    ----------
    kep : Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].

    Returns
    -------
    mee : Array
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].

    """
    a, e, i, raan, aop, theta = kep

    # compute the equinoctial elements
    f = e * cos(aop + raan)
    g = e * sin(aop + raan)
    h = tan(i / 2) * cos(raan)
    k = tan(i / 2) * sin(raan)
    truelong = aop + theta + raan

    return jnp.array([a, f, g, h, k, truelong])


def mee_to_keplerian(mee: jnp.ndarray) -> jnp.ndarray:
    """
    Convert modified equinoctial elements to Keplerian elements.

    Parameters
    ----------
    mee : jnp.ndarray
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].

    Returns
    -------
    kep : Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].

    """
    a, f, g, h, k, truelong = mee

    # compute the Keplerian elements
    e = jnp.sqrt(f**2 + g**2)
    i = 2 * jnp.arctan(jnp.sqrt(h**2 + k**2))
    raan = jnp.arctan2(k, h)
    aop = jnp.arctan2(g * h - f * k, f * h + g * k)
    theta = truelong - aop - raan

    return jnp.array([a, e, i, raan, aop, theta])


def cartesian_to_mee(cart: jnp.ndarray) -> jnp.ndarray:
    """
    Convert Cartesian elements to modified equinoctial elements.

    Parameters
    ----------
    cart : jnp.ndarray
        Cartesian elements [x, y, z, vx, vy, vz] nondimensional

    Returns
    -------
    mee : Array
        Modified equinoctial elements [a(m), f, g, h, k, L(rad)].

    Notes
    -----
    Transcribed from Fortran Astrodynamics Toolkit by jacobwilliams

    """
    pos = cart[0:3]
    vel = cart[3:6]
    rdv = pos @ vel
    rhat = pos / jnp.linalg.norm(pos, ord=2)
    rmag = jnp.linalg.norm(pos, ord=2)
    hvec = jnp.cross(pos, vel)
    hmag = jnp.linalg.norm(hvec, ord=2)
    hhat = hvec / hmag
    vhat = (rmag * vel - rdv * rhat) / hmag
    p = hmag**2
    k = hhat[0] / (1 + hhat[2])
    h = -hhat[1] / (1 + hhat[2])
    kk = k**2
    hh = h**2
    s2 = 1 + hh + kk
    tkh = 2 * k * h
    ecc = jnp.cross(vel, hvec) - rhat
    fhat = jnp.array([1 - kk + hh, tkh, -2 * k])
    ghat = jnp.array([tkh, 1 + kk - hh, 2 * h])
    fhat = fhat / s2
    ghat = ghat / s2
    f = ecc @ fhat
    g = ecc @ ghat
    truelong = jnp.atan2(rhat[1] - vhat[0], rhat[0] + vhat[1])

    # convert a to p
    a = p / (1 - f**2 - g**2)

    return jnp.array([a, f, g, h, k, truelong])


@jax.jit
def keplerian_to_cartesian(kep: jnp.ndarray) -> jnp.ndarray:
    """
    Convert Keplerian elements to Cartesian elements.
    Assumes nondimensional units where mu = 1.

    Parameters
    ----------
    kep : Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].

    Returns
    -------
    cart : Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).

    """
    mee = keplerian_to_mee(kep)
    return mee_to_cartesian(mee)


@jax.jit
def cartesian_to_keplerian(cart: jnp.ndarray) -> jnp.ndarray:
    """
    Convert Cartesian elements to Keplerian elements.

    Parameters
    ----------
    cart : Array
        Cartesian elements [x, y, z, vx, vy, vz] (m and m/s).

    Returns
    -------
    kep : Array
        Keplerian elements [a(m), e, i(rad), Omega(rad), omega(rad), theta(rad)].

    """
    mee = cartesian_to_mee(cart)
    return mee_to_keplerian(mee)


@jax.jit(static_argnames=("tol",))
def kepler_solver(M: float, e: float, tol: float = 1e-9) -> float:
    def fn_while_body(E):
        f = E - e * sin(E) - M
        f_prime = 1 - e * cos(E)
        E_next = E - f / f_prime
        return E_next

    def fn_while_cond(E):
        f = E - e * sin(E) - M
        return abs(f) > tol

    # initial guess using
    E0 = jax.lax.cond(e < 0.8, lambda: M, lambda: jnp.pi)

    return jax.lax.while_loop(fn_while_cond, fn_while_body, E0)


@jax.jit
def true_anomaly_from_time(t: float, a: float, e: float) -> float:
    """
    Compute the true anomaly at time t given the orbital elements.

    Parameters
    ----------
    t : float
        Time since periapsis passage (s).
    a : float
        Semi-major axis (nondimensional).
    e : float
        Eccentricity.

    Returns
    -------
    theta : float
        True anomaly (rad).

    """
    n = sqrt(1 / a**3)  # mean motion (rad/s)
    M = n * t  # mean anomaly (rad)
    E = kepler_solver(M, e)  # eccentric anomaly (rad)

    # compute true anomaly from eccentric anomaly
    theta = 2 * jnp.arctan2(sqrt(1 + e) * sin(E / 2), sqrt(1 - e) * cos(E / 2))
    return theta
