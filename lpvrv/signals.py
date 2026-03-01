import numpy as np


def l2_norm(t: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """
    Compute the L2 norm of a signal over time.

    Equal to the square root of the integral of the squared signal over time.

    Uses trapezoidal integration for numerical approximation.
    """
    # Compute the squared signal
    signal_squared = signal**2

    # Integrate the squared signal over time using the trapezoidal rule
    integral = np.trapezoid(signal_squared, t)

    # Return the square root of the integral
    return np.sqrt(integral)
