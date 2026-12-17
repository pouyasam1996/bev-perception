"""The settings of a whole run: one section per YAML file (loaded by base/config/loader.py).

yamls/main.yaml             data       DataConfig       (this file)
yamls/pipeline.yaml         pipeline   PipelineConfig   pipeline.py
yamls/detector.yaml         detector   DetectorConfig   detector.py
yamls/datasets/<name>.yaml  dataset    DatasetConfig    dataset.py (facts)
"""

from dataclasses import dataclass

from bev_perception.base.config.dataset import DatasetConfig
from bev_perception.base.config.detector import DetectorConfig
from bev_perception.base.config.pipeline import PipelineConfig


@dataclass
class DataConfig:
    dataset: str  # yamls/datasets/<dataset>.yaml


@dataclass
class RunConfig:
    data: DataConfig  # yamls/main.yaml
    pipeline: PipelineConfig  # yamls/pipeline.yaml
    detector: DetectorConfig  # yamls/detector.yaml
    dataset: DatasetConfig  # yamls/datasets/<data.dataset>.yaml
