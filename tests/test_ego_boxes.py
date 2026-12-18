"""Model boxes (reference frame) -> ego-frame rows in the vehicle's three classes."""

import numpy as np

from bev_perception.app.eval.ego_boxes import to_ego_rows
from bev_perception.base.common.rotation import pose

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle",
           "bicycle", "pedestrian", "traffic_cone"]  # fmt: skip
# nuScenes-like reference: 1.84 m up, x to the car's right and y forward (yaw -90 deg)
REF_TO_EGO = pose([np.cos(-np.pi / 4), 0, 0, np.sin(-np.pi / 4)], [1.0, 0, 1.84])


def test_box_moves_turns_and_keeps_its_size():
    # 10 m ahead (reference +y), bottom on the ground (z = -1.84), heading forward (yaw +90 in
    # the reference), length 4.5 (dx), width 1.8 (dy), height 1.5; moving 5 m/s forward
    box = np.array([[0.0, 10, -1.84, 4.5, 1.8, 1.5, np.pi / 2, 0, 5]])
    (row,) = to_ego_rows(box, np.array([0.9]), np.array([0]), CLASSES, REF_TO_EGO, 0.1)
    assert row["category"] == "vehicle" and row["detection_name"] == "car"
    assert np.allclose([row["x"], row["y"], row["z"]], [11, 0, 0.75])  # z: centre = h / 2
    assert np.allclose([row["length"], row["width"], row["height"]], [4.5, 1.8, 1.5])
    assert np.isclose(row["yaw"], 0, atol=1e-9)
    assert np.allclose([row["vx"], row["vy"], row["speed"]], [5, 0, 5])


def test_classes_grouped_low_scores_and_cones_dropped_best_first():
    boxes = np.zeros((4, 9))
    boxes[:, 3:6] = 1
    labels = np.array([7, 8, 9, 3])  # bicycle, pedestrian, traffic_cone, bus
    rows = to_ego_rows(boxes, np.array([0.5, 0.05, 0.9, 0.7]), labels, CLASSES, REF_TO_EGO, 0.1)
    assert [(r["category"], r["detection_name"]) for r in rows] == [
        ("vehicle", "bus"),
        ("cyclist", "bicycle"),
    ]
