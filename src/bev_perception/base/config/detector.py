"""Detector settings: yamls/detector.yaml -> cfg.detector (detection/streampetr/).

`architecture` describes the published checkpoint: it must match it, and loading checks it
(every tensor's shape, and the stored ranges and depth bins). The other values may be changed.
"""

from dataclasses import dataclass


@dataclass
class ArchitectureConfig:
    embed_dims: int  # width of every token and query
    num_heads: int  # attention heads
    num_layers: int  # decoder layers
    ffn_dims: int  # hidden width of the decoder's feed-forward block
    num_query: int  # learned queries (300)
    num_propagated: int  # queries taken from memory each frame (128); total queries = sum
    memory_len: int  # memory entries kept between frames (512)
    topk_proposals: int  # best queries of a frame pushed into memory (128)
    stride: int  # image pixels per feature cell (16: 256x704 -> 16x44)
    depth_num: int  # depth samples along each pixel ray for the position embedding
    depth_start: float  # m, nearest depth sample
    lid: bool  # linear-increasing depth spacing (denser near the camera)
    position_range: list[float]  # m, [x0 y0 z0 x1 y1 z1]: ray points normalized to this box
    pc_range: list[float]  # m, [x0 y0 z0 x1 y1 z1]: box centres are predicted inside this box
    classes: list[str]  # output classes, in the checkpoint's order

    def __post_init__(self):
        if self.embed_dims % self.num_heads:
            raise ValueError("detector.architecture: embed_dims must divide by num_heads")
        if len(self.position_range) != 6 or len(self.pc_range) != 6:
            raise ValueError("detector.architecture: ranges are [x0, y0, z0, x1, y1, z1]")
        if self.topk_proposals < self.num_propagated:
            raise ValueError("detector.architecture: topk_proposals must be >= num_propagated")


@dataclass
class ImageConfig:
    height: int  # network input, px (after resize and crop)
    width: int
    mean: list[float]  # RGB, 0-255 scale, subtracted ...
    std: list[float]  # ... then divided by
    resize: str  # "gpu": antialiased bicubic on the GPU; "pil": PIL on the CPU, as the official

    def __post_init__(self):
        if self.resize not in ("gpu", "pil"):
            raise ValueError('detector.image.resize must be "gpu" or "pil"')


@dataclass
class DecodeConfig:
    max_boxes: int  # best (query, class) pairs kept per frame, before any score threshold
    post_center_range: list[float]  # m, boxes whose centre is outside are dropped


@dataclass
class VirtualCameraConfig:
    """One camera slot of the rig the checkpoint was trained on, in network-input pixels
    (image.width x image.height). Another vehicle's cameras are resampled into these views."""

    name: str  # nuScenes channel of the slot
    fx: float  # px
    fy: float
    cx: float
    cy: float
    yaw_deg: float  # optical axis turned left from ego +x
    pitch_deg: float  # optical axis tilted up
    roll_deg: float  # image turned about the axis (geometry/virtual_camera.py camera_rotation)


@dataclass
class ReferenceFrameConfig:
    """Where the network's reference frame sits on a vehicle: T_ego<-reference."""

    translation: list[float]  # m
    rotation_wxyz: list[float]  # unit quaternion


@dataclass
class DetectorConfig:
    checkpoint: str  # relative to BEV_DATA_ROOT
    architecture: ArchitectureConfig
    image: ImageConfig
    decode: DecodeConfig
    virtual_cameras: list[VirtualCameraConfig]  # in the checkpoint's camera order
    reference_to_ego: ReferenceFrameConfig
