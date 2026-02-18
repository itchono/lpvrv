import numpy as np
from lpvrv.sim import FormationDynamics, simulate
from matplotlib import pyplot as plt

initial_target_kep = np.array([7000e3, 0.1, 0, 0, 0, 0])  # a, e, i, Omega, omega, M
initial_chaser_lvlh = np.array([10000, 0, 0, 0, 0, 0])  # x, y, z, vx, vy, vz

t_eval = np.linspace(0, 5000)

target_states, chaser_states_full = simulate(
    initial_target_kep, initial_chaser_lvlh, t_eval, FormationDynamics.FULL
)
_, chaser_states_hcw = simulate(
    initial_target_kep, initial_chaser_lvlh, t_eval, FormationDynamics.HCW_LTI
)
_, chaser_states_th = simulate(
    initial_target_kep, initial_chaser_lvlh, t_eval, FormationDynamics.TH_LPV
)

plt.plot(target_states[:, 0], target_states[:, 1])
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Target Orbit in Inertial Frame")
plt.axis("equal")
plt.grid()

plt.figure()
plt.plot(chaser_states_full[:, 0], chaser_states_full[:, 1])
plt.plot(chaser_states_hcw[:, 0], chaser_states_hcw[:, 1], linestyle="dashed")
plt.plot(chaser_states_th[:, 0], chaser_states_th[:, 1], linestyle="dotted")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Chaser Trajectory in LVLH Frame")
plt.axis("equal")
plt.grid()
plt.show()
