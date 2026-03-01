"""
This script demonstrates how to generate and plot a periodic relative orbit
using the get_biria_butcher_reference function from elliptical_rel.py.
"""

import numpy as np
from lpvrv.rel_motion import get_elliptical_reference
from matplotlib import pyplot as plt

# Define initial conditions for the target spacecraft (Molniya orbit)
initial_target_kep = np.array(
    [26553.4e3, 0.740969, np.radians(63.4), 0, np.radians(270), 0]
)  # a, e, i, Omega, omega, M

# Time array for one orbit period
orbit_period = 2 * np.pi * np.sqrt(initial_target_kep[0] ** 3 / 3.986e14)
t_eval = np.linspace(0, orbit_period, 500)

# Get the reference trajectory function
reference_fcn = get_elliptical_reference(initial_target_kep, 1.5e-6, 0, 0, -5.5e-3, 0)

# Evaluate the trajectory at the given time points
chaser_lvlh_trajectory = np.array([reference_fcn(t) for t in t_eval])

# Plot the orbit in the LVLH frame
plt.figure(figsize=(8, 8))
plt.subplot(1, 1, 1, projection="3d")
plt.plot(
    chaser_lvlh_trajectory[:, 0],
    chaser_lvlh_trajectory[:, 1],
    chaser_lvlh_trajectory[:, 2],
)
plt.title("Planar Periodic Relative Orbit in LVLH Frame")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.grid(True)
plt.show()
