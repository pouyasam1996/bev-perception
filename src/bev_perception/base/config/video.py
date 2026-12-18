"""Result video settings: yamls/video.yaml -> cfg.video (app/viz/)."""

from dataclasses import dataclass


@dataclass
class VideoConfig:
    score_threshold: float  # detections below this score are not drawn
    ground_truth: bool  # also draw the labelled boxes
    fps: int  # video frames per second (nuScenes keyframes: 2 = real time)
    camera_width: int  # px, width of each camera view
    bev_range_m: float  # half the side of the top view

    def __post_init__(self):
        if not 0 <= self.score_threshold <= 1:
            raise ValueError("video.score_threshold must be between 0 and 1")
        if self.fps < 1 or self.camera_width < 64 or self.bev_range_m <= 0:
            raise ValueError("video: fps >= 1, camera_width >= 64 and bev_range_m > 0 are needed")
