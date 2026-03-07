import numpy as np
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
        [np.eye(3) * 1, np.zeros((3, 3))],
        [np.zeros((3, 3)), np.eye(3) * 10],
    ]
)
R = np.eye(3) * 100

reference = get_elliptical_reference(
    initial_target_kep, 100 / initial_target_kep[0], np.pi / 6, np.pi / 6, 0, 0, 5000
)

initial_chaser_lvlh = reference(0)


def benchmark_controller(**controller_kwargs) -> tuple[float, ...]:
    target_states, chaser_lvlh, control = simulate(
        initial_target_kep,
        initial_chaser_lvlh,
        t_eval,
        Q=Q,
        R=R,
        reference=reference,
        use_j2=True,
        **controller_kwargs,
    )
    ref_traj = np.array([reference(t) for t in t_eval])

    control_error = chaser_lvlh - ref_traj

    tot_dv = np.trapezoid(np.linalg.norm(control, axis=1), t_eval)
    l2_tracking_err = l2_norm(t_eval, np.linalg.norm(control_error[:, :3], axis=1))
    l2_control_effort = l2_norm(t_eval, np.linalg.norm(control, axis=1))

    return tot_dv, l2_tracking_err, l2_control_effort


"""
Benchmark cases:
- HCW LQR
- HCW H-infinity
- Polytopic H-infinity
- GS H-infinity
- TH GSLQR with n_grid = 2, 5, 11, 21, 51, 101
"""

kwarg_groups = [
    {"controller": ControllerType.HCW_LQR},
    {"controller": ControllerType.HCW_HINF, "eps": 1e-4},
    {"controller": ControllerType.POLY_HINF, "eps": 1e-4},
    {"controller": ControllerType.GS_HINF, "eps": 1e-4},
    *[
        {"controller": ControllerType.TH_GS_LQR, "n_grid": n_grid}
        for n_grid in [3, 5, 7, 9, 11, 15, 21, 25, 31, 41, 51]
    ],
]


if __name__ == "__main__":
    # store and plot
    results = []

    for kwargs in kwarg_groups:
        print(f"Running benchmark with kwargs: {kwargs}")
        results.append((kwargs, benchmark_controller(**kwargs)))

    plt.style.use("lpvrv.clean_plot")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    # plot LQR and H infinity as baselines, then plot variation
    # against n_grid for TH_GS_LQR in terms of tracking error and control effort
    for kwargs, (tot_dv, l2_tracking_err, l2_control_effort) in results:
        if kwargs["controller"] == ControllerType.HCW_LQR:
            ax[0].axhline(l2_tracking_err, color="blue", label="LTI LQR")
            ax[1].axhline(tot_dv, color="blue", label="LTI LQR")
        elif kwargs["controller"] == ControllerType.HCW_HINF:
            ax[0].axhline(
                l2_tracking_err, color="red", label=r"LTI $\mathcal{H}_\infty$"
            )
            ax[1].axhline(tot_dv, color="red", label=r"LTI $\mathcal{H}_\infty$")
        elif kwargs["controller"] == ControllerType.POLY_HINF:
            ax[0].axhline(
                l2_tracking_err,
                color="purple",
                label=r"Polytopic $\mathcal{H}_\infty$",
            )
            ax[1].axhline(
                tot_dv, color="purple", label=r"Polytopic $\mathcal{H}_\infty$"
            )
        elif kwargs["controller"] == ControllerType.GS_HINF:
            ax[0].axhline(
                l2_tracking_err,
                color="orange",
                label=r"Gain Scheduled $\mathcal{H}_\infty$",
            )
            ax[1].axhline(
                tot_dv, color="orange", label=r"Gain Scheduled $\mathcal{H}_\infty$"
            )
        elif kwargs["controller"] == ControllerType.TH_GS_LQR:
            n_grid = kwargs["n_grid"]
            ax[0].scatter(
                n_grid,
                l2_tracking_err,
                color="green",
                label="LPV GS-LQR" if n_grid == 3 else "_",
            )
            ax[1].scatter(
                n_grid,
                tot_dv,
                color="green",
                label="LPV GS-LQR" if n_grid == 3 else "_",
            )

    ax[0].set_xlabel("Gain Scheduled LQR: # grid points")
    ax[0].set_ylabel(r"$L^2$ Tracking Error (m * s)")
    ax[0].set_title("Tracking Performance, 4 Orbits")
    ax[0].legend()
    ax[0].grid()

    ax[1].set_xlabel("Gain Scheduled LQR: # grid points")
    ax[1].set_ylabel(r"$\Delta v$ Consumed (m/s)")
    ax[1].set_title("Fuel Cost, 4 Orbits")
    ax[1].legend()
    ax[1].grid()
    plt.savefig("controller_sweep.pdf", bbox_inches="tight")
    plt.show()
