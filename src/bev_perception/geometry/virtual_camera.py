"""Virtual pinhole cameras resampled from real fisheye cameras.

The detector was trained on nuScenes' six level pinhole cameras. Our vehicle has fisheye
cameras pitched down. A virtual camera keeps a real camera's CENTRE and chooses its own
rotation and pinhole intrinsics, so every virtual pixel is one ray from that centre: its colour
is read from the real image where the same ray lands. A pure rotation needs no depth, so the
resampling is exact for objects at any distance and is one fixed lookup grid per camera.

Conventions: camera frame OpenCV (x right, y down, z forward); ego frame x forward, y left,
z up; metres; pixel (u, v) = column, row, with pixel centres at integers.

Kannala-Brandt (OpenCV fisheye) model, for a point at angle theta off the optical axis:
  theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)
  (u, v)  = (fx theta_d x / r + cx, fy theta_d y / r + cy), r = sqrt(x^2 + y^2)
"""

from dataclasses import dataclass

import numpy as np

# T_ego<-cam rotation of a level camera looking along ego +x: its z (forward) is ego x,
# its x (right) is ego -y, its y (down) is ego -z
LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def _resized_k(k: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """K of an image resized by (sx, sy). Scaling maps pixel centres, u' = s (u + 0.5) - 0.5,
    so f' = s f and c' = s (c + 0.5) - 0.5."""
    k = k.copy()
    k[0, 1] *= sx  # skew, fx alpha: scales with u
    for axis, scale in ((0, sx), (1, sy)):
        k[axis, axis] *= scale
        k[axis, 2] = scale * (k[axis, 2] + 0.5) - 0.5
    return k


@dataclass(frozen=True)
class FisheyeCamera:
    """A real camera with the OpenCV fisheye (Kannala-Brandt) model."""

    name: str
    k: np.ndarray  # (3, 3) px
    d: np.ndarray  # (4,) k1..k4
    width: int  # px
    height: int
    camera_to_ego: np.ndarray  # (4, 4) T_ego<-cam, m

    def resized(self, width: int, height: int) -> "FisheyeCamera":
        """Goal: the same camera for its image resized to (width, height), e.g. to shrink a 4K
        image before resampling so the lookup does not alias. The distortion coefficients act
        on angles and do not change."""
        k = _resized_k(self.k, width / self.width, height / self.height)
        return FisheyeCamera(self.name, k, self.d, width, height, self.camera_to_ego)

    def project(self, points: np.ndarray) -> tuple:
        """(..., 3) camera-frame points -> (..., 2) px and (...,) angle off the axis, rad."""
        return kannala_brandt(points, self.k, self.d)


@dataclass(frozen=True)
class PinholeCamera:
    """A real camera without distortion (nuScenes' cameras), as a source for virtual cameras."""

    name: str
    k: np.ndarray  # (3, 3) px
    width: int  # px
    height: int
    camera_to_ego: np.ndarray  # (4, 4) T_ego<-cam, m

    def resized(self, width: int, height: int) -> "PinholeCamera":
        k = _resized_k(self.k, width / self.width, height / self.height)
        return PinholeCamera(self.name, k, width, height, self.camera_to_ego)

    def project(self, points: np.ndarray) -> tuple:
        """(..., 3) camera-frame points -> (..., 2) px and (...,) angle off the axis, rad.
        Points at or behind the image plane (angle >= 90 deg) get meaningless pixels: the
        caller rejects them with max_theta_deg < 90."""
        z = np.maximum(points[..., 2:3], 1e-9)
        pixels = (points / z) @ self.k.T
        return pixels[..., :2], np.arctan2(np.hypot(points[..., 0], points[..., 1]), points[..., 2])


SourceCamera = FisheyeCamera | PinholeCamera


@dataclass(frozen=True)
class VirtualCamera:
    """A pinhole camera that exists only as a resampling of one real camera: same centre,
    its own rotation and intrinsics. The detector is given k and camera_to_ego."""

    name: str
    k: np.ndarray  # (3, 3) px, of the virtual image
    width: int  # px
    height: int
    camera_to_ego: np.ndarray  # (4, 4) T_ego<-cam, m; translation = the source's centre
    source: str  # name of the FisheyeCamera it is sampled from


def camera_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Goal: (3, 3) rotation T_ego<-cam of a camera given by three angles, degrees.

    yaw: optical axis turned left (counter-clockwise from above) from ego +x; pitch: axis
    tilted up; roll: image turned about the axis (camera x toward camera y). All zero = LEVEL.
    R = Rz(yaw) Ry(-pitch) LEVEL Rz(roll)."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    rz_yaw = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1.0]])
    ry_pitch = np.array([[np.cos(p), 0, -np.sin(p)], [0, 1.0, 0], [np.sin(p), 0, np.cos(p)]])
    rz_roll = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1.0]])
    return rz_yaw @ ry_pitch @ LEVEL @ rz_roll


def kannala_brandt(points: np.ndarray, k: np.ndarray, d: np.ndarray) -> tuple:
    """Goal: (..., 3) points in the camera frame -> (..., 2) pixels and (...,) angle off the
    optical axis, rad.

    Equals cv2.fisheye.projectPoints for points in front of the camera (z > 0), which uses
    theta = atan(r / z). Here theta = atan2(r, z): the same for z > 0, and still right for
    points 90 deg or more off the axis, which a lens wider than 180 deg sees. A point on the
    axis (r = 0) lands on the principal point."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    theta_d = theta * (1 + d[0] * t2 + d[1] * t2**2 + d[2] * t2**3 + d[3] * t2**4)
    scale = np.where(r > 1e-12, theta_d / np.maximum(r, 1e-12), 0.0)
    u = k[0, 0] * x * scale + k[0, 1] * y * scale + k[0, 2]
    v = k[1, 1] * y * scale + k[1, 2]
    return np.stack([u, v], axis=-1), theta


def virtual_camera(
    name: str, k: np.ndarray, width: int, height: int, rotation: np.ndarray, source: SourceCamera
) -> VirtualCamera:
    """Goal: a virtual camera with intrinsics k, image (width, height) and rotation T_ego<-cam
    (3, 3), placed at the source camera's centre."""
    camera_to_ego = np.eye(4)
    camera_to_ego[:3, :3] = rotation
    camera_to_ego[:3, 3] = source.camera_to_ego[:3, 3]
    return VirtualCamera(name, np.asarray(k, float), width, height, camera_to_ego, source.name)


def _source_pixels(virtual: VirtualCamera, source: SourceCamera) -> tuple:
    """(H, W, 2) source pixel and (H, W) off-axis angle of every virtual pixel centre."""
    u, v = np.meshgrid(np.arange(virtual.width, dtype=float), np.arange(virtual.height))
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1)
    rays = pixels @ np.linalg.inv(virtual.k).T  # virtual camera frame
    # into the source camera frame: R_src<-ego R_ego<-virtual; no translation (same centre)
    rotation = source.camera_to_ego[:3, :3].T @ virtual.camera_to_ego[:3, :3]
    return source.project(rays @ rotation.T)


def remap_grid(
    virtual: VirtualCamera, source: SourceCamera, max_theta_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Goal: the lookup that makes the virtual image from the source image.

    Inputs: virtual and source cameras, with the same centre (virtual_camera ensures it);
    max_theta_deg, the widest angle off the source's axis to trust (half its field of view).
    Outputs: grid (H, W, 2) float32, source position of each virtual pixel in the normalized
    coordinates of torch.nn.functional.grid_sample(align_corners=False): x = (2 u + 1) / W - 1,
    so -1 and 1 are the image's outer edges; valid (H, W) bool, the ray lands inside the source
    image and within max_theta_deg. Invalid entries are set to -2 (outside), so grid_sample
    with padding_mode="zeros" makes them black."""
    if not np.allclose(virtual.camera_to_ego[:3, 3], source.camera_to_ego[:3, 3]):
        raise ValueError(f"{virtual.name}: not at the centre of {source.name}")
    pixels, theta = _source_pixels(virtual, source)
    inside = (
        (pixels[..., 0] >= -0.5)
        & (pixels[..., 0] <= source.width - 0.5)
        & (pixels[..., 1] >= -0.5)
        & (pixels[..., 1] <= source.height - 0.5)
    )
    valid = inside & (theta <= np.radians(max_theta_deg))
    size = np.array([source.width, source.height], dtype=float)
    grid = (2 * pixels + 1) / size - 1
    grid[~valid] = -2.0
    return grid.astype(np.float32), valid


def occluded_below(grid: np.ndarray, first_row: np.ndarray, width: int, height: int) -> np.ndarray:
    """Goal: (H, W) bool, the virtual pixels that sample a source pixel at or below first_row of
    its column: a region of the source image the car itself covers (a dashboard).

    Inputs: grid (H, W, 2) from remap_grid (align_corners=False convention); first_row (width,)
    in source pixels, for a source image of width x height."""
    u = np.clip(np.round(((grid[..., 0] + 1) * width - 1) / 2), 0, width - 1).astype(int)
    v = ((grid[..., 1] + 1) * height - 1) / 2
    return v >= first_row[u] - 0.5  # -0.5: bilinear sampling half a pixel above still mixes it in


def sampling_ratio(virtual: VirtualCamera, source: SourceCamera) -> float:
    """Goal: median distance, in source pixels, between horizontally neighbouring virtual pixels.

    Below 1 the virtual image is upsampled (softer than the source); well above 1 the lookup
    skips source pixels and aliases unless the source is shrunk first (FisheyeCamera.resized)."""
    pixels, _ = _source_pixels(virtual, source)
    return float(np.median(np.linalg.norm(np.diff(pixels, axis=1), axis=-1)))
