"""Detections in the vehicle's ego frame and its three classes, as rows like its boxes.csv.

The model gives boxes in its reference frame (decode.py): x y z_bottom, dx dy dz (dx along
the heading = length, dy = width), yaw about the reference z, vx vy. Here: centre z,
T_ego<-reference applied to centre, heading and velocity, nuScenes classes grouped.
"""

import numpy as np

# nuScenes class -> the vehicle's class; barrier and traffic_cone have none and are dropped
GROUP = {
    "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "trailer": "vehicle",
    "construction_vehicle": "vehicle", "pedestrian": "pedestrian",
    "bicycle": "cyclist", "motorcycle": "cyclist",
}  # fmt: skip
COLUMNS = (
    "category", "detection_name", "score", "x", "y", "z", "length", "width", "height", "yaw",
    "vx", "vy", "speed",
)  # fmt: skip


def to_ego_rows(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    reference_to_ego: np.ndarray,
    min_score: float,
) -> list[dict]:
    """Goal: one frame's detections as dicts with COLUMNS, ego frame, best score first.

    Inputs: boxes (K, 9) reference frame (decode.Detections.boxes); scores (K,); labels (K,)
    into classes; reference_to_ego (4, 4); min_score, lower scores are dropped. Velocities are
    the model's (motion over the ground, nuScenes convention), rotated into the ego axes."""
    r, t = reference_to_ego[:3, :3], reference_to_ego[:3, 3]
    rows = []
    for box, score, label in zip(boxes.astype(np.float64), scores, labels, strict=True):
        name = classes[int(label)]
        if name not in GROUP or score < min_score:
            continue
        center = r @ [box[0], box[1], box[2] + box[5] / 2] + t
        heading = r @ [np.cos(box[6]), np.sin(box[6]), 0.0]
        velocity = r @ [box[7], box[8], 0.0]
        rows.append(
            {
                "category": GROUP[name],
                "detection_name": name,
                "score": float(score),
                "x": center[0],
                "y": center[1],
                "z": center[2],
                "length": box[3],
                "width": box[4],
                "height": box[5],
                "yaw": float(np.arctan2(heading[1], heading[0])),
                "vx": velocity[0],
                "vy": velocity[1],
                "speed": float(np.hypot(velocity[0], velocity[1])),
            }
        )
    return sorted(rows, key=lambda row: -row["score"])
