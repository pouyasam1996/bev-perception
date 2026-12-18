"""nuScenes (v1.0-mini / trainval): keyframes of a split as MultiCameraFrame records, read
from the dataset's JSON tables (no nuscenes-devkit needed).

Matches StreamPETR's info files (thirdparty/StreamPETR/tools/data_converter/
nuscenes_converter.py, obtain_sensor2top): the reference frame is LIDAR_TOP at the sample's
LiDAR time, and each camera is placed through ITS OWN ego pose at its capture time:
  T_lidar<-cam = T_lidar<-ego(t_lidar) T_ego(t_lidar)<-world T_world<-ego(t_cam) T_ego<-cam
Frames are ordered by time, as mmdet3d's NuScenesDataset sorts its infos.
"""

import json
from pathlib import Path

import numpy as np

from bev_perception.app.eval.nuscenes_results import CLASS_RANGE_M
from bev_perception.base.common.rotation import pose
from bev_perception.base.schema.multi_camera_frame import MultiCameraFrame

CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)  # StreamPETR's camera order
# nuscenes-devkit's splits (nuscenes/utils/splits.py) for the mini set
SPLITS = {
    "mini_val": ("scene-0103", "scene-0916"),
    "mini_train": (
        "scene-0061", "scene-0553", "scene-0655", "scene-0757",
        "scene-0796", "scene-1077", "scene-1094", "scene-1100",
    ),
}  # fmt: skip
# nuscenes-devkit's category_to_detection_name; other categories are not evaluated
DETECTION_NAME = {
    "movable_object.barrier": "barrier",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}


def _table(root: Path, version: str, name: str) -> dict[str, dict]:
    with open(root / version / f"{name}.json") as f:
        return {row["token"]: row for row in json.load(f)}


def load_frames(root: Path, version: str, split: str) -> list[MultiCameraFrame]:
    """Goal: every keyframe of the split's scenes, in time order.

    Inputs: root, the nuScenes folder (holds <version>/ and samples/); version, e.g.
    "v1.0-mini"; split, a key of SPLITS. Output: list of MultiCameraFrame."""
    scenes = {row["token"]: row["name"] for row in _table(root, version, "scene").values()}
    samples = _table(root, version, "sample")
    sample_data = _table(root, version, "sample_data")
    calibrated = _table(root, version, "calibrated_sensor")
    sensors = _table(root, version, "sensor")
    ego_poses = _table(root, version, "ego_pose")
    channel_of = {token: sensors[c["sensor_token"]]["channel"] for token, c in calibrated.items()}
    # keyframe sample_data of each sample, by channel
    keyframes: dict[str, dict[str, dict]] = {}
    for row in sample_data.values():
        if row["is_key_frame"]:
            keyframes.setdefault(row["sample_token"], {})[
                channel_of[row["calibrated_sensor_token"]]
            ] = row

    def sensor_to_ego(row):
        c = calibrated[row["calibrated_sensor_token"]]
        return pose(c["rotation"], c["translation"]), c

    def ego_to_world(row):
        p = ego_poses[row["ego_pose_token"]]
        return pose(p["rotation"], p["translation"])

    wanted = set(SPLITS[split])
    chosen = sorted(
        (s for s in samples.values() if scenes[s["scene_token"]] in wanted),
        key=lambda s: s["timestamp"],
    )
    frames = []
    for index, sample in enumerate(chosen):
        rows = keyframes[sample["token"]]
        lidar = rows["LIDAR_TOP"]
        lidar_to_ego, _ = sensor_to_ego(lidar)
        lidar_ego_to_world = ego_to_world(lidar)
        world_to_lidar = np.linalg.inv(lidar_ego_to_world @ lidar_to_ego)
        paths, stamps, intrinsics, cam_to_ref = [], [], [], []
        for camera in CAMERAS:
            row = rows[camera]
            cam_to_ego, record = sensor_to_ego(row)
            paths.append(str(root / row["filename"]))
            stamps.append(row["timestamp"] / 1e6)
            intrinsics.append(np.array(record["camera_intrinsic"], dtype=np.float64))
            cam_to_ref.append(world_to_lidar @ ego_to_world(row) @ cam_to_ego)
        frames.append(
            MultiCameraFrame(
                index=index,
                scene=scenes[sample["scene_token"]],
                token=sample["token"],
                timestamp_s=sample["timestamp"] / 1e6,
                image_paths=tuple(paths),
                camera_timestamps_s=np.array(stamps),
                intrinsics=np.stack(intrinsics),
                camera_to_reference=np.stack(cam_to_ref),
                reference_to_ego=lidar_to_ego,
                ego_to_world=lidar_ego_to_world,
            )
        )
    return frames


def load_ground_truth(
    root: Path, version: str, frames: list[MultiCameraFrame]
) -> dict[str, list[dict]]:
    """Goal: the labelled boxes the official evaluator counts, for each frame.

    Inputs: root and version as in load_frames; frames from load_frames. Output: frame token ->
    records with translation, size (w, l, h), rotation (w x y z) and detection_name, world
    frame, as in a results file. Kept, as in nuscenes-devkit's filter_eval_boxes: the 10
    detection classes, inside the class's range from the ego, with at least one LiDAR or radar
    point. Its last rule (no cycles inside a bicycle rack) is not applied."""
    categories = _table(root, version, "category")
    instances = _table(root, version, "instance")
    ego_xy = {f.token: f.ego_to_world[:2, 3] for f in frames}
    out: dict[str, list[dict]] = {f.token: [] for f in frames}
    for row in _table(root, version, "sample_annotation").values():
        token = row["sample_token"]
        category = categories[instances[row["instance_token"]]["category_token"]]["name"]
        name = DETECTION_NAME.get(category)
        if token not in out or name is None or row["num_lidar_pts"] + row["num_radar_pts"] == 0:
            continue
        if np.linalg.norm(np.array(row["translation"][:2]) - ego_xy[token]) >= CLASS_RANGE_M[name]:
            continue
        record = {key: row[key] for key in ("translation", "size", "rotation")}
        out[token].append({**record, "detection_name": name})
    return out
