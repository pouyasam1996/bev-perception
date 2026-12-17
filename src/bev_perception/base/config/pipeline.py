"""Thread settings: yamls/pipeline.yaml -> cfg.pipeline (app/pipeline/)."""

from dataclasses import dataclass


@dataclass
class PipelineConfig:
    stop_poll_s: float  # a thread waiting on a full or empty queue checks for a stop this often
    frame_queue_size: int  # decoded multi-camera frames (CPU) waiting for the GPU
    gpu_queue_size: int  # preprocessed frames (GPU tensors) waiting for the detector

    def __post_init__(self):
        if self.stop_poll_s <= 0:
            raise ValueError("pipeline.stop_poll_s must be positive")
        if self.frame_queue_size < 1 or self.gpu_queue_size < 1:
            raise ValueError("pipeline queue sizes must be >= 1")
