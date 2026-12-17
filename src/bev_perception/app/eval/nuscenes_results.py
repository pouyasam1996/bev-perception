"""Detections in nuScenes' submission format (world frame), as mmdet3d 1.0.0rc6 writes them
for StreamPETR (NuScenesDataset._format_bbox, output_to_nusc_box, lidar_nusc_box_to_global):

  1. box in the reference (LIDAR_TOP) frame: centre = bottom + dz / 2, size (w, l, h) =
     (dy, dx, dz), orientation = yaw about z, velocity (vx, vy, 0);
  2. into the ego frame; boxes farther than the class's range (detection_cvpr_2019:
     50 m vehicles, 40 m pedestrians and cycles, 30 m cones and barriers) in x-y are dropped;
  3. into the world frame;
  4. attribute from the speed: > 0.2 m/s moving (vehicles) / with_rider (cycles), else
     parked / standing / stopped, as mmdet3d's table.
"""

import numpy as np

from bev_perception.base.common.rotation import matrix_to_quaternion

CLASS_RANGE_M = {
    "car": 50, "truck": 50, "bus": 50, "trailer": 50, "construction_vehicle": 50,
    "pedestrian": 40, "motorcycle": 40, "bicycle": 40, "traffic_cone": 30, "barrier": 30,
}  # fmt: skip
DEFAULT_ATTRIBUTE = {
    "car": "vehicle.parked", "pedestrian": "pedestrian.moving", "trailer": "vehicle.parked",
    "truck": "vehicle.parked", "bus": "vehicle.moving", "motorcycle": "cycle.without_rider",
    "construction_vehicle": "vehicle.parked", "bicycle": "cycle.without_rider",
    "barrier": "", "traffic_cone": "",
}  # fmt: skip
VEHICLES = ("car", "construction_vehicle", "bus", "truck", "trailer")


def attribute(name: str, speed: float) -> str:
    if speed > 0.2:
        if name in VEHICLES:
            return "vehicle.moving"
        if name in ("bicycle", "motorcycle"):
            return "cycle.with_rider"
        return DEFAULT_ATTRIBUTE[name]
    if name == "pedestrian":
        return "pedestrian.standing"
    if name == "bus":
        return "vehicle.stopped"
    return DEFAULT_ATTRIBUTE[name]


def to_submission(
    token: str,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    reference_to_ego: np.ndarray,
    ego_to_world: np.ndarray,
) -> list[dict]:
    """Goal: one frame's detections as nuScenes submission records.

    Inputs: token (sample token); boxes (K, 9) reference frame, x y z_bottom dx dy dz yaw vx
    vy; scores (K,); labels (K,); classes; the frame's reference->ego and ego->world (4, 4).
    Output: list of dicts (sample_token, translation, size, rotation (w x y z), velocity,
    detection_name, detection_score, attribute_name), in the input order."""
    out = []
    for box, score, label in zip(boxes.astype(np.float64), scores, labels, strict=True):
        name = classes[int(label)]
        center = np.array([box[0], box[1], box[2] + box[5] / 2])
        yaw = box[6]
        rotation = np.array(
            [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]
        )
        velocity = np.array([box[7], box[8], 0.0])
        # reference -> ego, range filter in the ego frame, then ego -> world
        r, t = reference_to_ego[:3, :3], reference_to_ego[:3, 3]
        center, rotation, velocity = r @ center + t, r @ rotation, r @ velocity
        if np.linalg.norm(center[:2]) > CLASS_RANGE_M[name]:
            continue
        r, t = ego_to_world[:3, :3], ego_to_world[:3, 3]
        center, rotation, velocity = r @ center + t, r @ rotation, r @ velocity
        out.append(
            {
                "sample_token": token,
                "translation": center.tolist(),
                "size": [float(box[4]), float(box[3]), float(box[5])],
                "rotation": matrix_to_quaternion(rotation).tolist(),
                "velocity": velocity[:2].tolist(),
                "detection_name": name,
                "detection_score": float(score),
                "attribute_name": attribute(name, float(np.linalg.norm(velocity[:2]))),
            }
        )
    return out
