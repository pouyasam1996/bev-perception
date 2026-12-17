"""Boxes from the head's outputs (official: NMSFreeCoder.decode_single + StreamPETRHead
.get_bboxes). No NMS: each query predicts one object; the best (query, class) pairs are kept."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Detections:
    """One frame's boxes in the model's reference frame, best score first."""

    boxes: torch.Tensor  # (K, 9) x y z_bottom (m), dx dy dz (m), yaw (rad), vx vy (m/s)
    scores: torch.Tensor  # (K,) class probability
    labels: torch.Tensor  # (K,) int64 index into architecture.classes


def decode(
    cls_logits: torch.Tensor, boxes: torch.Tensor, max_boxes: int, center_range: torch.Tensor
) -> Detections:
    """Goal: the max_boxes best (query, class) pairs of ONE frame, as boxes.

    Inputs: cls_logits (Q, classes); boxes (Q, 10) from the head; max_boxes; center_range
    (6,) m, [x0 y0 z0 x1 y1 z1], boxes whose centre is outside are dropped.
    Output: Detections. z is moved from the centre to the bottom face, as the official
    get_bboxes does (mmdet3d LiDAR boxes have their origin at the bottom centre)."""
    classes = cls_logits.shape[-1]
    scores, index = torch.sigmoid(cls_logits).flatten().topk(max_boxes)
    labels = index % classes
    picked = boxes[torch.div(index, classes, rounding_mode="floor")]
    size = picked[:, 3:6].exp()
    yaw = torch.atan2(picked[:, 6:7], picked[:, 7:8])
    bottom = picked[:, 2:3] - size[:, 2:3] * 0.5
    out = torch.cat([picked[:, 0:2], bottom, size, yaw, picked[:, 8:10]], dim=-1)
    center = picked[:, :3]
    keep = ((center >= center_range[:3]) & (center <= center_range[3:])).all(dim=1)
    return Detections(boxes=out[keep], scores=scores[keep], labels=labels[keep])
