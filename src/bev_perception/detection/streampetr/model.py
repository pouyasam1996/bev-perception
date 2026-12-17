"""The whole detector for one multi-camera frame: images -> features -> head -> boxes."""

import torch
from torch import nn

from bev_perception.base.config.detector import DetectorConfig
from bev_perception.detection.streampetr.backbone import ResNet50
from bev_perception.detection.streampetr.decode import Detections, decode
from bev_perception.detection.streampetr.head import HeadOutput, StreamPETRHead
from bev_perception.detection.streampetr.memory import StreamMemory, reset_memory
from bev_perception.detection.streampetr.neck import CPFPN


class StreamPETR(nn.Module):
    """Goal: 3D boxes of one multi-camera frame, using and updating the stream memory.

    The model holds no state between frames: the caller keeps the memory (StreamMemory) and
    moves it into each new frame with advance_memory, or starts one with initial_memory."""

    def __init__(self, config: DetectorConfig):
        super().__init__()
        self.config = config
        self.backbone = ResNet50()
        self.neck = CPFPN()
        self.head = StreamPETRHead(config.architecture)
        self.register_buffer(
            "center_range", torch.tensor(config.decode.post_center_range), persistent=False
        )

    def initial_memory(self, batch: int) -> StreamMemory:
        arch = self.config.architecture
        return reset_memory(
            batch=batch,
            length=arch.memory_len,
            embed_dims=arch.embed_dims,
            pseudo_points=self.head.pseudo_points(),
        )

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """Inputs: images (B, N, 3, H, W) normalized RGB. Output: (B, N, C, H/16, W/16)."""
        batch, cameras = images.shape[:2]
        feature = self.neck(*self.backbone(images.flatten(0, 1)))
        return feature.view(batch, cameras, *feature.shape[1:])

    def forward(
        self,
        images: torch.Tensor,
        image_from_ref_inv: torch.Tensor,
        focal_px: torch.Tensor,
        memory: StreamMemory,
    ) -> HeadOutput:
        """Inputs: images (B, N, 3, H, W) normalized RGB; image_from_ref_inv (B, N, 4, 4), the
        inverse of each camera's reference -> image matrix; focal_px (B, N, 2); memory carried
        into this frame. Output: HeadOutput (raw scores and boxes of every query, new memory)."""
        return self.head(self.features(images), image_from_ref_inv, focal_px, memory)

    def detections(self, output: HeadOutput) -> list[Detections]:
        """Boxes of each frame in the batch (decode.py)."""
        return [
            decode(
                cls_logits=output.cls_logits[b],
                boxes=output.boxes[b],
                max_boxes=self.config.decode.max_boxes,
                center_range=self.center_range,
            )
            for b in range(output.cls_logits.shape[0])
        ]
