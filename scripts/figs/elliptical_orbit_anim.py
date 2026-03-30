from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import vedo.vtkclasses as vtki
from lpvrv.constants import MU_EARTH, R_EARTH
from lpvrv.orbits import keplerian_to_cartesian, lvlh_frame, true_anomaly_from_time
from vedo import Line, Mesh, Plotter, Point

EARTH_TEXTURE = Path(__file__).parent / "earth_texture.jpg"
ANIM_OUT_DIR = Path(__file__).parent / "orbit_anim_frames"
ANIM_OUT_DIR.mkdir(exist_ok=True)


class CustomEarth(Mesh):
    """A version of vedo.Earth with a custom texture."""

    def __init__(self, r: float = 1.0) -> None:
        """Initialize the Earth with a given radius."""
        tss = vtki.new("TexturedSphereSource")
        tss.SetRadius(r)
        tss.SetThetaResolution(144)
        tss.SetPhiResolution(72)
        tss.Update()
        super().__init__(tss.GetOutput(), c="w")
        atext = vtki.vtkTexture()
        pnm_reader = vtki.new("JPEGReader")
        pnm_reader.SetFileName(str(EARTH_TEXTURE.resolve()))
        atext.SetInputConnection(pnm_reader.GetOutputPort())
        atext.InterpolateOn()
        self.texture(atext)
        self.name = "Earth"


def orient_camera_to_orbit(
    vplt: Plotter,
    state: np.ndarray,
    tightness: float | None = 0.1,
) -> None:
    """
    Orient the camera to view the plane of an orbit face-on.

    Ensure that you call vplt.show with resetcam=False afterwards.
    """
    C = lvlh_frame(state)
    h = C[:, 2]
    z = np.array([0, 0, 1])
    # we want the camera to look at the trajectory "side-on"
    t = np.cross(h, z)
    cam_vec = -np.cross(t, z)

    # adjust magnitude of camera offset
    if tightness is not None:
        vplt.reset_camera(tight=tightness)
    dist = vplt.camera.GetDistance()

    cam_vec /= np.linalg.norm(cam_vec) / dist
    vplt.camera.SetPosition(cam_vec)
    vplt.camera.SetFocalPoint([0, 0, 0])
    vplt.camera.SetViewUp([0, 0, 1])


# molniya orbit
kep_dim = np.array(
    [26553.4e3, 0.740969, np.radians(63.4), 0, np.radians(270), 0]
)  # a, e, i, Omega, omega, theta
kep_nd = np.array([1.0, *kep_dim[1:]])

LU = kep_dim[0]
TU = np.sqrt(LU**3 / MU_EARTH)

time_nd = np.linspace(0, 4 * np.pi, 400)

true_anomalies = jax.vmap(true_anomaly_from_time, in_axes=(0, None, None))(
    time_nd, 1.0, kep_dim[1]
)
cart_for_true_anom = lambda ta: keplerian_to_cartesian(jnp.array([*kep_nd[:5], ta]))

cart_points = jax.vmap(cart_for_true_anom)(true_anomalies) * np.array(
    [LU, LU, LU, LU / TU, LU / TU, LU / TU]
)

# produce animation

earth = CustomEarth(R_EARTH)

traj = Line(cart_points[:, :3], c="green", lw=2)
sc_dot = Point(cart_points[0, :3], c="red", r=10)


vp = Plotter(size=(400, 600), interactive=False)
vp += earth
vp += traj
vp += sc_dot
orient_camera_to_orbit(vp, cart_points[0], tightness=0.1)

# then, rotate by az another 45 degrees to get a better view of the orbit's shape
vp.camera.Azimuth(45)
vp.reset_camera()
vp.zoom(1.5)

vp.show(resetcam=False)

# produce animation frames
# - advance spacecraft N steps in time
# - rotate earth proportionally to simulate Earth rotation
N_step = 4
for i in range(0, len(time_nd), N_step):
    sc_dot.pos(cart_points[i, :3])
    earth.rotate_z(
        360 / len(time_nd) * N_step
    )  # earth makes ROUGHLY 1 full rotation in 4 pi true anomaly, so this is OK enough

    outpath = str((ANIM_OUT_DIR / f"frame_{i // N_step}.jpg"))
    print(outpath)
    vp.render()
    vp.screenshot(outpath)
