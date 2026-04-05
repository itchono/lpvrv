# Robust Spacecraft Formation Flying in Elliptical Orbits using LPV H-infinity Control

This repository contains the source code for the project "Robust Spacecraft Formation Flying in Elliptical Orbits using LPV H-infinity Control".

## Installation

The dependencies for this project are listed in `code/pyproject.toml`. You can install them using a Python package manager that supports `pyproject.toml`, such as `pip` or `uv`.

```bash
pip install -e code/
```

This project uses `cvxpy` with the MOSEK solver for solving the Linear Matrix Inequalities (LMIs). MOSEK is a commercial solver that requires a license. You can obtain a free academic license from the MOSEK website.

If you do not have a MOSEK license, you can use a different solver by modifying the `problem.solve()` call in `code/lpvrv/robust_control.py`. For example, to use the open-source solver CVXOPT, you can change the solver as follows:

```python
# in code/lpvrv/robust_control.py
# ...
    problem.solve(solver="CVXOPT")
# ...
```

## Running Simulations

The main script for running the simulations is `code/scripts/ref_orbit.py`. You can run the different case studies from the manuscript by modifying the `controller` parameter in the call to the `simulate` function.

The available controller types are defined in the `ControllerType` enum in `code/lpvrv/sim.py`:

```python
class ControllerType(Enum):
    HCW_LQR = "hcw_lqr"
    TH_GS_LQR = "th_gs_lqr"
    HCW_HINF = "hcw_hinf"
    POLY_HINF = "poly_hinf"
    GS_HINF = "gs_hinf"
    NONE = "none"
```

To run a simulation with a specific controller, modify the following line in `code/scripts/ref_orbit.py`:

```python
# in code/scripts/ref_orbit.py
# ...
target_states, chaser_lvlh, control = simulate(
    initial_target_kep,
    initial_chaser_lvlh,
    t_eval,
    Q=Q,
    R=R,
    reference=reference,
    controller=ControllerType.GS_HINF, # Change this value
    eps=1e-5,
    use_j2=True,
)
# ...
```

For example, to run the simulation with the HCW LQR controller, you would change the `controller` parameter to `ControllerType.HCW_LQR`.
