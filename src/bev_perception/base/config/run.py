"""The settings of a whole run: one section per YAML file (loaded by base/config/loader.py).

yamls/main.yaml             data       DataConfig       (this file)
yamls/detector.yaml         detector   DetectorConfig   detector.py
yamls/video.yaml            video      VideoConfig      video.py
yamls/datasets/<name>.yaml  dataset    DatasetConfig    dataset.py (facts)
"""

from dataclasses import dataclass

from bev_perception.base.config.dataset import DatasetConfig
from bev_perception.base.config.detector import DetectorConfig
from bev_perception.base.config.video import VideoConfig


@dataclass
class DataConfig:
    dataset: str  # yamls/datasets/<dataset>.yaml


@dataclass
class RunConfig:
    data: DataConfig  # yamls/main.yaml
    detector: DetectorConfig  # yamls/detector.yaml
    video: VideoConfig  # yamls/video.yaml
    dataset: DatasetConfig  # yamls/datasets/<data.dataset>.yaml
