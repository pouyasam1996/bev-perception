"""Virtual cameras: fisheye projection, rotations, and the resampling grid.

The cameras here are made up (vehicle calibration is held-out data and stays out of git).
"""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from bev_perception.base.config.loader import load_config
from bev_perception.geometry.virtual_camera import (
    LEVEL,
    FisheyeCamera,
    PinholeCamera,
    camera_rotation,
    kannala_brandt,
    occluded_below,
    remap_grid,
    sampling_ratio,
    virtual_camera,
)

K = np.array([[500.0, 0, 960.0], [0, 501.0, 768.0], [0, 0, 1]])
D = np.array([0.12, -0.04, 0.006, -0.0007])


def side_fisheye() -> FisheyeCamera:
    """A 196 deg fisheye on the left mirror: looking left (yaw 90), pitched 30 deg down."""
    pose = np.eye(4)
    pose[:3, :3] = camera_rotation(90, -30, 0)
    pose[:3, 3] = [0.7, 1.0, 1.1]
    return FisheyeCamera("LEFT", K, D, 1920, 1536, pose)


def nuscenes_like(name: str, yaw: float, source: FisheyeCamera, width=704, height=256):
    k = np.array([[554.0, 0, 361], [0, 554, 72], [0, 0, 1]])
    return virtual_camera(name, k, width, height, camera_rotation(yaw, 0, 0), source)


def test_kannala_brandt_matches_opencv():
    points = np.array(
        [[0.0, 0, 5], [1, 0.5, 4], [-3, 2, 2], [5, -4, 1], [10, 1, 0.2], [-0.4, -0.3, 8]]
    )
    # cv2.fisheye.projectPoints(points, rvec=0, tvec=0, K, D), OpenCV 5.1.0 (.venv-reference)
    opencv = np.array(
        [
            [960.0, 768.0],
            [1082.949291, 829.597595],
            [476.386816, 1091.053607],
            [1577.398342, 273.093489],
            [1822.095535, 854.381973],
            [935.020818, 749.228145],
        ]
    )
    pixels, _ = kannala_brandt(points, K, D)
    assert np.allclose(pixels, opencv, atol=1e-5)


def test_without_distortion_the_radius_is_f_times_the_angle():
    # equidistant model: 45 deg off the axis lands f pi/4 = 392.7 px from the centre; 90 deg
    # (z = 0) and 120 deg (behind the image plane, where atan(r / z) would fail) keep growing
    angles = np.radians([45.0, 90.0, 120.0])
    points = np.stack([np.sin(angles), np.zeros(3), np.cos(angles)], axis=1)
    pixels, theta = kannala_brandt(points, K, np.zeros(4))
    assert np.allclose(theta, angles)
    assert np.allclose(pixels[:, 0] - 960, 500 * angles)
    assert np.allclose(pixels[:, 1], 768)


def test_camera_rotation_axes():
    assert np.allclose(camera_rotation(0, 0, 0), LEVEL)
    for yaw, pitch, roll in [(90, 0, 0), (55.2, -30, 0), (-111.4, 10, 5), (180, 0, -3)]:
        r = camera_rotation(yaw, pitch, roll)
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1)
        y, p = np.radians([yaw, pitch])
        # optical axis (camera z) in the ego frame
        assert np.allclose(r[:, 2], [np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    # level camera: image right is horizontal, rolled by `roll` toward image down (ego -z)
    for yaw, roll in [(0, 0), (90, 0), (-111.4, 5), (180, -3)]:
        y, rr = np.radians([yaw, roll])
        right, down = np.array([np.sin(y), -np.cos(y), 0]), np.array([0, 0, -1.0])
        assert np.allclose(
            camera_rotation(yaw, 0, roll)[:, 0], np.cos(rr) * right + np.sin(rr) * down
        )
    # yaw 90: looking left, so image right is ego forward
    assert np.allclose(camera_rotation(90, 0, 0)[:, 0], [1, 0, 0])


def test_grid_matches_projecting_3d_points_at_any_depth():
    """The virtual and source cameras share a centre, so a point anywhere along a virtual
    pixel's ray lands where the grid says, whatever its depth."""
    source = side_fisheye()
    virtual = nuscenes_like("CAM_FRONT_LEFT", 55.2, source)
    grid, valid = remap_grid(virtual, source, max_theta_deg=98)
    assert valid.all()
    rng = np.random.default_rng(0)
    u = rng.integers(0, virtual.width, 50)
    v = rng.integers(0, virtual.height, 50)
    depth = rng.uniform(1, 60, 50)
    rays = np.stack([u, v, np.ones(50)], axis=1) @ np.linalg.inv(virtual.k).T
    in_virtual = rays * depth[:, None]
    in_ego = in_virtual @ virtual.camera_to_ego[:3, :3].T + virtual.camera_to_ego[:3, 3]
    source_from_ego = np.linalg.inv(source.camera_to_ego)
    in_source = in_ego @ source_from_ego[:3, :3].T + source_from_ego[:3, 3]
    expected, _ = kannala_brandt(in_source, source.k, source.d)
    from_grid = ((grid[v, u] + 1) * [source.width, source.height] - 1) / 2  # back to px
    assert np.abs(from_grid - expected).max() < 1e-3  # float32 grid


def test_grid_follows_grid_sample_convention():
    """grid_sample(align_corners=False) reads source pixel (u, v) at grid ((2u+1)/W-1, ...):
    on an image whose values are their own coordinates, the output is the source position."""
    source = side_fisheye()
    virtual = nuscenes_like("CAM_BACK_LEFT", 108.6, source)
    grid, valid = remap_grid(virtual, source, max_theta_deg=98)
    v, u = torch.meshgrid(
        torch.arange(source.height, dtype=torch.float64),
        torch.arange(source.width, dtype=torch.float64),
        indexing="ij",
    )
    image = torch.stack([u, v])[None]  # (1, 2, H, W)
    out = F.grid_sample(image, torch.from_numpy(grid).double()[None], align_corners=False)
    out = out[0].permute(1, 2, 0).numpy()
    expected = ((grid.astype(np.float64) + 1) * [source.width, source.height] - 1) / 2
    inner = (
        valid & (expected > 1).all(-1) & (expected < [source.width - 2, source.height - 2]).all(-1)
    )
    assert inner.mean() > 0.99
    assert np.abs(out[inner] - expected[inner]).max() < 1e-6  # bilinear is exact on a ramp


def test_view_outside_the_field_of_view_is_invalid_and_black():
    source = side_fisheye()  # looks left; a view to the right is behind it
    virtual = nuscenes_like("CAM_FRONT_RIGHT", -90, source)
    grid, valid = remap_grid(virtual, source, max_theta_deg=98)
    assert not valid.any() and (grid == -2).all()
    image = torch.full((1, 3, source.height, source.width), 255.0)
    out = F.grid_sample(image, torch.from_numpy(grid)[None], align_corners=False)
    assert (out == 0).all()


def test_virtual_camera_must_share_the_source_centre():
    source = side_fisheye()
    virtual = nuscenes_like("CAM_FRONT_LEFT", 55.2, source)
    moved = virtual.camera_to_ego.copy()
    moved[0, 3] += 0.1
    with pytest.raises(ValueError, match="centre"):
        remap_grid(
            type(virtual)(virtual.name, virtual.k, 704, 256, moved, virtual.source), source, 98
        )


def test_resized_camera_projects_to_the_scaled_pixel():
    source = side_fisheye()
    small = source.resized(480, 384)  # 1/4
    points = np.array([[1.0, 0.5, 4], [-3, 2, 2], [0.2, -0.1, 9]])
    big_px, _ = kannala_brandt(points, source.k, source.d)
    small_px, _ = kannala_brandt(points, small.k, small.d)
    assert np.allclose(small_px, 0.25 * (big_px + 0.5) - 0.5)


def test_sampling_ratio_follows_the_source_size():
    source = side_fisheye()
    virtual = nuscenes_like("CAM_FRONT_LEFT", 55.2, source)
    full = sampling_ratio(virtual, source)
    half = sampling_ratio(virtual, source.resized(960, 768))
    assert 0.5 < full < 1.5  # roughly 1:1, as on the vehicle's fisheyes
    assert np.isclose(half, full / 2, rtol=1e-6)


def test_configured_slots_cover_all_directions():
    """The six slots of yamls/detector.yaml, side by side, leave no gap around the car."""
    config = load_config()
    width = config.detector.image.width
    spans = []
    for slot in config.detector.virtual_cameras:
        left = np.degrees(np.arctan(slot.cx / slot.fx))  # image left edge, toward +yaw
        right = np.degrees(np.arctan((width - slot.cx) / slot.fx))
        spans.append((slot.yaw_deg - right, slot.yaw_deg + left))
    azimuth = np.arange(-180, 180, 0.05)
    covered = np.zeros_like(azimuth, dtype=bool)
    for low, high in spans:
        covered |= (azimuth - low) % 360 <= high - low  # inside [low, high], wrapping at 180
    assert covered.all()
    assert [s.name for s in config.detector.virtual_cameras] == [
        "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
    ]  # fmt: skip


def test_pinhole_source_with_the_same_camera_is_the_identity():
    """A virtual camera equal to a pinhole source reads every pixel from itself."""
    pose = np.eye(4)
    pose[:3, :3] = camera_rotation(30, 0, 0)
    k = np.array([[550.0, 0, 352], [0, 550, 128], [0, 0, 1]])
    source = PinholeCamera("CAM", k, 704, 256, pose)
    virtual = virtual_camera("CAM", k, 704, 256, pose[:3, :3], source)
    grid, valid = remap_grid(virtual, source, max_theta_deg=89)
    assert valid.all()
    u, v = np.meshgrid(np.arange(704.0), np.arange(256.0))
    px = ((grid.astype(np.float64) + 1) * [704, 256] - 1) / 2
    assert np.abs(px - np.stack([u, v], -1)).max() < 1e-3


def test_pinhole_source_rejects_points_behind_it():
    source = PinholeCamera("CAM", K, 1920, 1536, np.eye(4))
    _, theta = source.project(np.array([[0.0, 0, -1], [1.0, 0, 1]]))
    assert np.allclose(np.degrees(theta), [180, 45])


def test_occluded_below_marks_pixels_sampling_the_covered_rows():
    # an identity grid (virtual = source, 8 x 6): pixel (row, col) samples source (row, col)
    w, h = 8, 6
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    grid = np.stack([(2 * cols + 1) / w - 1, (2 * rows + 1) / h - 1], axis=-1)
    first_row = np.array([6, 6, 4, 4, 3, 3, 5, 6])  # 6 = nothing covered in that column
    mask = occluded_below(grid, first_row, w, h)
    np.testing.assert_array_equal(mask, rows >= first_row[cols])
