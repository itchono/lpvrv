from pathlib import Path

import numpy as np
from lpvrv.constants import MU_EARTH
from lpvrv.rel_motion import get_elliptical_reference
from vedo import Line, Plotter, Point

ANIM_OUT_DIR = Path(__file__).parent / "ref_anim_2_frames"
ANIM_OUT_DIR.mkdir(exist_ok=True)

# molniya orbit
# molniya orbit
initial_target_kep = np.array(
    [26553.4e3, 0.740969, np.radians(63.4), 0, np.radians(270), 0]
)  # a, e, i, Omega, omega, theta


orbit_period = 2 * np.pi * np.sqrt(initial_target_kep[0] ** 3 / MU_EARTH)
t_eval = np.linspace(0, orbit_period, 1000)


reference = get_elliptical_reference(
    initial_target_kep, 100 / initial_target_kep[0], np.pi / 6, np.pi / 6, 0, 0, 5000
)

# Evaluate the trajectory at the given time points
cart_points = np.array([reference(t) for t in t_eval])
# produce animation


traj = Line(cart_points[:, :3], c="green", lw=2)
sc_dot = Point((0, 0, 0), c="red", r=10)
ch_dot = Point(cart_points[0, :3], c="blue", r=10)


vp = Plotter(size=(400, 400), interactive=False)
vp += traj
vp += sc_dot
vp += ch_dot

vp.camera.SetViewUp(0, 0, 1)
vp.camera.Elevation(45)
vp.show()

N_FRAMES = 50

for i in range(N_FRAMES):
    ch_dot.pos(cart_points[i * len(cart_points) // N_FRAMES, :3])

    outpath = str((ANIM_OUT_DIR / f"frame_{i}.jpg"))
    print(outpath)
    vp.render()
    vp.screenshot(outpath)
