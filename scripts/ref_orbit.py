import numpy as np
from lpvrv.rel_motion import get_circular_reference, get_elliptical_reference
from lpvrv.sim import simulate
from matplotlib import pyplot as plt

initial_target_kep = np.array([8000e3, 0.2, 0, 0, 0, 0])  # a, e, i, Omega, omega, M


orbit_period = 2 * np.pi * np.sqrt(initial_target_kep[0] ** 3 / 3.986e14)

t_eval = np.linspace(0, 2 * orbit_period, 200)

Q = np.block(
    [
        [np.eye(3) * 10, np.zeros((3, 3))],
        [np.zeros((3, 3)), np.eye(3) * 1],
    ]
)
R = np.eye(3) * 0.01


reference = get_circular_reference(initial_target_kep, t_eval, 500, 0)

initial_chaser_lvlh = reference(0)

target_states, chaser_lvlh, control = simulate(
    initial_target_kep,
    initial_chaser_lvlh,
    t_eval,
    Q=Q,
    R=R,
    reference=reference,
    controller="th_gs_lqr",
    n_grid=100,
)


control_error = chaser_lvlh - reference(t_eval).T
tot_dv = np.trapezoid(np.linalg.norm(control, axis=1), t_eval)
print(f"Total delta-v: {tot_dv:.2f} m/s")

l2_err = np.trapezoid(np.linalg.norm(control_error[:, :3], axis=1), t_eval)
print(f"L2 position error: {l2_err:.2f} m")


plt.figure(layout="constrained", figsize=(12, 6))
plt.subplot(1, 2, 1, projection="3d")
plt.plot(target_states[:, 0], target_states[:, 1], target_states[:, 2])
plt.gca().scatter3D([0], [0], [0], color="orange", label="Earth", s=500)
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Target Orbit in Inertial Frame")
plt.axis("equal")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(chaser_lvlh[:, 0], chaser_lvlh[:, 1])
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Chaser Trajectory in LVLH Frame")
plt.axis("equal")
plt.grid()

plt.figure(layout="constrained")
plt.subplot(3, 1, 1)
plt.plot(t_eval, np.linalg.norm(control_error[:, :3], axis=1))
plt.xlabel("Time (s)")
plt.ylabel("Position Error (m)")
plt.title("Position Error Over Time")
plt.grid()
plt.subplot(3, 1, 2)
plt.plot(t_eval, np.linalg.norm(control_error[:, 3:], axis=1))

plt.xlabel("Time (s)")
plt.ylabel("Velocity Error (m/s)")
plt.title("Velocity Error Over Time")
plt.grid()
plt.subplot(3, 1, 3)
plt.plot(
    t_eval,
    np.linalg.norm(control, axis=1),
)

plt.xlabel("Time (s)")
plt.ylabel("Control Magnitude (m/s^2)")
plt.title("Control Effort Over Time")
plt.grid()
plt.show()
