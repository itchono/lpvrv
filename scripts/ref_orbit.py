import numpy as np
from lpvrv.constants import MU_EARTH
from lpvrv.rel_motion import get_elliptical_reference
from lpvrv.signals import l2_norm
from lpvrv.sim import ControllerType, simulate
from matplotlib import pyplot as plt

# molniya orbit
initial_target_kep = np.array(
    [26553.4e3, 0.740969, np.radians(63.4), 0, np.radians(270), 0]
)  # a, e, i, Omega, omega, theta


orbit_period = 2 * np.pi * np.sqrt(initial_target_kep[0] ** 3 / 3.986e14)

t_eval = np.linspace(0, 4 * orbit_period, 1000)

Q = np.block(
    [
        [np.eye(3) * 100, np.zeros((3, 3))],
        [np.zeros((3, 3)), np.eye(3) * 10],
    ]
)
R = np.eye(3) * 0.1


reference = get_elliptical_reference(
    initial_target_kep, 100 / initial_target_kep[0], np.pi / 6, np.pi / 6, 0, 0, 5000
)
print("Finished getting reference")

initial_chaser_lvlh = reference(0)

target_states, chaser_lvlh, control = simulate(
    initial_target_kep,
    initial_chaser_lvlh,
    t_eval,
    Q=Q,
    R=R,
    reference=reference,
    controller=ControllerType.POLY_HINF,
    n_grid=5,
    use_j2=True,
)

LU = initial_target_kep[0]
TU = np.sqrt(LU**3 / MU_EARTH)
ref_traj = np.array([reference(t) for t in t_eval])


control_error = chaser_lvlh - ref_traj

tot_dv = np.trapezoid(np.linalg.norm(control, axis=1), t_eval)
print(f"Total delta-v: {tot_dv:.3e} m/s")

l2_tracking_err = l2_norm(t_eval, np.linalg.norm(control_error[:, :3], axis=1))
l2_control_effort = l2_norm(t_eval, np.linalg.norm(control, axis=1))
print(f"L2 tracking error: {l2_tracking_err:.3e} m * s")
print(f"L2 control effort: {l2_control_effort:.3e} m/s")


plt.figure(layout="constrained", figsize=(12, 6))
plt.subplot(1, 2, 1, projection="3d")
plt.plot(target_states[:, 0], target_states[:, 1], target_states[:, 2])
plt.gca().scatter3D([0], [0], [0], color="orange", label="Earth", s=500)
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Target Orbit in Inertial Frame")
plt.axis("equal")
plt.grid()

plt.subplot(1, 2, 2, projection="3d")
plt.plot(chaser_lvlh[:, 0], chaser_lvlh[:, 1], chaser_lvlh[:, 2])
plt.plot(ref_traj[:, 0], ref_traj[:, 1], ref_traj[:, 2], linestyle=":")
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

plt.figure()
plt.subplot(3, 1, 1)
plt.plot(t_eval, ref_traj[:, 0])
plt.plot(t_eval, chaser_lvlh[:, 0], linestyle=":")

plt.subplot(3, 1, 2)
plt.plot(t_eval, ref_traj[:, 1])
plt.plot(t_eval, chaser_lvlh[:, 1], linestyle=":")

plt.subplot(3, 1, 3)
plt.plot(t_eval, ref_traj[:, 2])
plt.plot(t_eval, chaser_lvlh[:, 2], linestyle=":")

plt.figure()
plt.subplot(3, 1, 1)
plt.plot(t_eval, ref_traj[:, 3])
plt.plot(t_eval, chaser_lvlh[:, 3], linestyle=":")

plt.subplot(3, 1, 2)
plt.plot(t_eval, ref_traj[:, 4])
plt.plot(t_eval, chaser_lvlh[:, 4], linestyle=":")

plt.subplot(3, 1, 3)
plt.plot(t_eval, ref_traj[:, 5])
plt.plot(t_eval, chaser_lvlh[:, 5], linestyle=":")

plt.show()
