"""nuScenes pieces that need no data: rotations, the test-time resize rule, result format."""

import itertools

import numpy as np
import pytest

from bev_perception.app.eval.nuscenes_results import attribute, to_submission
from bev_perception.base.common.rotation import matrix_to_quaternion, quaternion_to_matrix
from bev_perception.base.config.loader import load_config
from bev_perception.detection.preprocess import streampetr_resize_crop

IMAGE = load_config().detector.image


def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.standard_normal(4)
        q = q / np.linalg.norm(q) * np.sign(q[0])
        r = quaternion_to_matrix(q)
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)
        assert np.allclose(matrix_to_quaternion(r), q)


def test_nuscenes_resize_crop_is_the_official_one():
    rule = streampetr_resize_crop(900, 1600, IMAGE)
    assert rule.scale == pytest.approx(0.44)
    assert rule.resized == (704, 396) and rule.crop == (0, 140, 704, 396)
    # a pixel at the top of the kept band maps to row 0 of the network input
    assert np.allclose(rule.image_matrix @ [1600, 140 / 0.44, 1], [704, 0, 1])


def test_attributes_follow_speed():
    assert attribute("car", 1.0) == "vehicle.moving" and attribute("car", 0.1) == "vehicle.parked"
    assert attribute("bicycle", 1.0) == "cycle.with_rider"
    assert attribute("pedestrian", 0.1) == "pedestrian.standing"
    assert attribute("bus", 0.0) == "vehicle.stopped"


def test_submission_moves_boxes_to_world_and_applies_range():
    reference_to_ego = np.eye(4)
    reference_to_ego[2, 3] = 1.8  # LiDAR 1.8 m above the ego origin
    ego_to_world = np.eye(4)
    ego_to_world[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # ego heading +90 deg
    ego_to_world[:3, 3] = [100.0, 200.0, 0.0]
    boxes = np.array(
        [
            [10.0, 0.0, -1.8, 4.0, 2.0, 1.5, 0.0, 5.0, 0.0],  # car 10 m ahead, moving forward
            [45.0, 0.0, -1.8, 0.6, 0.6, 1.7, 0.0, 0.0, 0.0],  # pedestrian at 45 m > 40 m range
        ]
    )
    records = to_submission(
        token="s",
        boxes=boxes,
        scores=np.array([0.9, 0.8]),
        labels=np.array([0, 8]),
        classes=load_config().detector.architecture.classes,
        reference_to_ego=reference_to_ego,
        ego_to_world=ego_to_world,
    )
    assert len(records) == 1
    car = records[0]
    assert np.allclose(car["translation"], [100.0, 210.0, 0.75])  # centre = bottom + h / 2
    assert np.allclose(car["size"], [2.0, 4.0, 1.5])  # nuScenes (w, l, h)
    assert np.allclose(car["velocity"], [0.0, 5.0])
    assert car["attribute_name"] == "vehicle.moving"


NUSCENES = (
    __import__("bev_perception.base.common.env", fromlist=["data_root"]).data_root() / "nuscenes"
)


@pytest.mark.skipif(not (NUSCENES / "v1.0-mini").exists(), reason="no nuScenes mini")
def test_nuscenes_mini_val_frames():
    from bev_perception.app.datasets.nuscenes import load_frames

    frames = load_frames(NUSCENES, version="v1.0-mini", split="mini_val")
    assert len(frames) == 81 and [f.index for f in frames] == list(range(81))
    assert len({f.scene for f in frames}) == 2
    assert all(a.timestamp_s < b.timestamp_s for a, b in itertools.pairwise(frames))
    for frame in frames:
        # cameras fire within ~50 ms of the LiDAR sweep's timestamp
        assert np.abs(frame.camera_timestamps_s - frame.timestamp_s).max() < 0.1
        rotations = frame.camera_to_reference[:, :3, :3]
        assert np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-9)
