import numpy as np
from lpvrv.sim import simulate
from matplotlib import pyplot as plt

initial_target_kep = np.array(
    [26553.4e3, 0.740969, np.radians(63.4), 0, np.degrees(270), 0]
)  # a, e, i, Omega, omega, M
initial_chaser_lvlh = np.array([1000, 1000, 0, 0, 0, 0])  # x, y, z, vx, vy, vz

orbit_period = 2 * np.pi * np.sqrt(initial_target_kep[0] ** 3 / 3.986e14)

t_eval = np.linspace(0, 1.25 * orbit_period, 200)

Q = np.block(
    [
        [np.eye(3) * 10, np.zeros((3, 3))],
        [np.zeros((3, 3)), np.eye(3) * 1],
    ]
)
R = np.eye(3) * 0.1


def reference(t: float) -> np.ndarray:
    # simple circular reference trajectory in LVLH frame
    return np.array([0, 200, 0, 0, 0, 0])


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

_, chaser_coarsegrid, control_coarsegrid = simulate(
    initial_target_kep,
    initial_chaser_lvlh,
    t_eval,
    Q=Q,
    R=R,
    reference=reference,
    controller="th_gs_lqr",
    n_grid=7,
)


_, chaser_lvlh_hcw, control_hcw = simulate(
    initial_target_kep,
    initial_chaser_lvlh,
    t_eval,
    Q=Q,
    R=R,
    reference=reference,
    controller="hcw_lqr",
)


control_error = chaser_lvlh - reference(t_eval).T
control_error_hcw = chaser_lvlh_hcw - reference(t_eval).T
control_error_coarsegrid = chaser_coarsegrid - reference(t_eval).T
tot_dv = np.trapezoid(np.linalg.norm(control, axis=1), t_eval)
tot_dv_hcw = np.trapezoid(np.linalg.norm(control_hcw, axis=1), t_eval)
tot_dv_coarsegrid = np.trapezoid(np.linalg.norm(control_coarsegrid, axis=1), t_eval)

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
plt.plot(chaser_lvlh_hcw[:, 0], chaser_lvlh_hcw[:, 1], linestyle="--")
plt.plot(chaser_coarsegrid[:, 0], chaser_coarsegrid[:, 1], linestyle=":")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Chaser Trajectory in LVLH Frame")
plt.legend(["LPV LQR", "LTI LQR", "LPV LQR (Coarse Grid)"])
plt.axis("equal")
plt.grid()

plt.figure(layout="constrained")
plt.subplot(3, 1, 1)
plt.plot(t_eval, np.linalg.norm(control_error[:, :3], axis=1), label="LPV LQR")
plt.plot(t_eval, np.linalg.norm(control_error_hcw[:, :3], axis=1), label="LTI LQR")
plt.plot(
    t_eval,
    np.linalg.norm(control_error_coarsegrid[:, :3], axis=1),
    label="LPV LQR (Coarse Grid)",
)
plt.xlabel("Time (s)")
plt.ylabel("Position Error (m)")
plt.title("Position Error Over Time")
plt.grid()
plt.legend()
plt.subplot(3, 1, 2)
plt.plot(t_eval, np.linalg.norm(control_error[:, 3:], axis=1), label="LPV LQR")
plt.plot(t_eval, np.linalg.norm(control_error_hcw[:, 3:], axis=1), label="LTI LQR")
plt.plot(
    t_eval,
    np.linalg.norm(control_error_coarsegrid[:, 3:], axis=1),
    label="LPV LQR (Coarse Grid)",
)
plt.legend()
plt.xlabel("Time (s)")
plt.ylabel("Velocity Error (m/s)")
plt.title("Velocity Error Over Time")
plt.grid()
plt.subplot(3, 1, 3)
plt.plot(
    t_eval,
    np.linalg.norm(control, axis=1),
    label=f"LPV LQR ({tot_dv:.2f} m/s dv)",
)
plt.plot(
    t_eval,
    np.linalg.norm(control_hcw, axis=1),
    label=f"LTI LQR ({tot_dv_hcw:.2f} m/s dv)",
)
plt.plot(
    t_eval,
    np.linalg.norm(control_coarsegrid, axis=1),
    label=f"LPV LQR (Coarse Grid) ({tot_dv_coarsegrid:.2f} m/s dv)",
)
plt.legend()
plt.xlabel("Time (s)")
plt.ylabel("Control Magnitude (m/s^2)")
plt.title("Control Effort Over Time")
plt.grid()
plt.show()
