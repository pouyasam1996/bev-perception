"""One multi-camera frame: what a dataset reader hands to the detector."""

from dataclasses import dataclass

import numpy as np

from bev_perception.base.schema.readonly import freeze


@dataclass(frozen=True)
class MultiCameraFrame:
    """Frames are float64 numpy, metres. "reference" is the frame the detector works in
    (nuScenes: LIDAR_TOP at the frame time); "world" is the dataset's global frame."""

    index: int  # position in this run
    scene: str  # a new scene resets the detector's memory
    token: str  # dataset id of the frame (nuScenes sample token)
    timestamp_s: float  # frame time (nuScenes: LIDAR_TOP), s
    image_paths: tuple[str, ...]  # one per camera, in camera order
    camera_timestamps_s: np.ndarray  # (N,) capture time of each image, s
    intrinsics: np.ndarray  # (N, 3, 3) pinhole matrix of each original image, px
    camera_to_reference: np.ndarray  # (N, 4, 4) T_ref(t_frame)<-cam(t_cam): each camera's
    # ego pose at its own capture time, so the cameras' time offsets are compensated
    reference_to_ego: np.ndarray  # (4, 4) T_ego<-ref at the frame time
    ego_to_world: np.ndarray  # (4, 4) T_world<-ego at the frame time

    def __post_init__(self):
        freeze(self.camera_timestamps_s, self.intrinsics, self.camera_to_reference)
        freeze(self.reference_to_ego, self.ego_to_world)

    @property
    def reference_to_world(self) -> np.ndarray:
        return self.ego_to_world @ self.reference_to_ego
