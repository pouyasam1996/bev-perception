"""StreamPETR head, inference path (official: projects/mmdet3d_plugin/models/dense_heads/
streampetr_head.py, StreamPETRHead.forward with topk_indexes=None, no denoising queries).

  1. 3D position embedding of every image token: points along its pixel ray at 64 depths,
     taken into the reference frame by that camera's image->reference matrix (the only place
     the camera geometry enters), normalized to position_range, through an MLP.
  2. Image tokens: MLP, then scaled by a function of the ray ("cone": focal length and two
     ray points); the position embedding is gated by the image token.
  3. Queries: 300 learned reference points + the first 128 memory entries (num_propagated).
     Memory queries and keys carry their ego motion, velocity and age (MLN layers).
  4. Decoder (decoder.py): queries attend to themselves and the other 384 memory entries,
     then to the image tokens.
  5. Class logits and box values of each query; box centres = sigmoid(offset + reference).
  6. The 128 best queries go into the memory for the next frame (memory.push_memory).

Box values per query (10): x, y, z (m, centre, reference frame), log dx, log dy, log dz,
sin(yaw), cos(yaw), vx, vy (m/s). decode.py turns them into boxes.
"""

from dataclasses import dataclass

import torch
from torch import nn

from bev_perception.base.config.detector import ArchitectureConfig
from bev_perception.detection.streampetr.decoder import Decoder
from bev_perception.detection.streampetr.layers import (
    MLN,
    SEGate,
    feature_centers,
    inverse_sigmoid,
    nerf_encoding,
    pos2posemb1d,
    pos2posemb3d,
)
from bev_perception.detection.streampetr.memory import StreamMemory, push_memory

EGO_MOTION_DIMS = 180  # nerf_encoding of 15 values (2 velocity + 1 age + 12 pose) x 12


@dataclass(frozen=True)
class HeadOutput:
    cls_logits: torch.Tensor  # (B, Q, classes) last decoder layer, before sigmoid
    boxes: torch.Tensor  # (B, Q, 10) x y z (m) | log dx dy dz | sin cos yaw | vx vy
    memory: StreamMemory  # memory for the next frame (before advance_memory), length L + topk


def depth_samples(config: ArchitectureConfig) -> torch.Tensor:
    """Goal: the depths (m) sampled along each pixel ray (official coords_d).

    Output: (depth_num,) float32. LID (linear-increasing): d_i = start + step * i * (i + 1),
    with step so that i = depth_num would land on position_range's far x (61.2 m); the last
    sample is then 59.35 m. Otherwise evenly spaced."""
    index = torch.arange(config.depth_num, dtype=torch.float32)
    far = torch.tensor(config.position_range, dtype=torch.float32)[3]
    if config.lid:
        step = (far - config.depth_start) / (config.depth_num * (1 + config.depth_num))
        return config.depth_start + step * index * (index + 1)
    return config.depth_start + (far - config.depth_start) / config.depth_num * index


class StreamPETRHead(nn.Module):
    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        dims, classes = config.embed_dims, len(config.classes)
        self.register_buffer("depths", depth_samples(config), persistent=False)
        self.register_buffer(
            "position_range", torch.tensor(config.position_range), persistent=False
        )
        self.register_buffer("pc_range", torch.tensor(config.pc_range), persistent=False)

        self.position_encoder = nn.Sequential(
            nn.Linear(config.depth_num * 3, dims * 4), nn.ReLU(), nn.Linear(dims * 4, dims)
        )
        self.memory_embed = nn.Sequential(nn.Linear(dims, dims), nn.ReLU(), nn.Linear(dims, dims))
        self.featurized_pe = SEGate(dims)
        self.spatial_alignment = MLN(8, dims)
        self.reference_points = nn.Embedding(config.num_query, 3)
        self.pseudo_reference_points = nn.Embedding(config.num_propagated, 3)
        self.query_embedding = nn.Sequential(
            nn.Linear(dims * 3 // 2, dims), nn.ReLU(), nn.Linear(dims, dims)
        )
        self.time_embedding = nn.Sequential(nn.Linear(dims, dims), nn.LayerNorm(dims))
        self.ego_pose_pe = MLN(EGO_MOTION_DIMS, dims)
        self.ego_pose_memory = MLN(EGO_MOTION_DIMS, dims)
        self.decoder = Decoder(dims, config.num_heads, config.ffn_dims, config.num_layers)
        # the official head has 6 class and 6 box branches that are one shared module
        self.cls_branch = nn.Sequential(
            nn.Linear(dims, dims), nn.LayerNorm(dims), nn.ReLU(),
            nn.Linear(dims, dims), nn.LayerNorm(dims), nn.ReLU(),
            nn.Linear(dims, classes),
        )  # fmt: skip
        self.reg_branch = nn.Sequential(
            nn.Linear(dims, dims), nn.ReLU(), nn.Linear(dims, dims), nn.ReLU(), nn.Linear(dims, 10)
        )

    def pseudo_points(self) -> torch.Tensor:
        """(num_propagated, 3) m: learned starting points of an empty memory."""
        low, high = self.pc_range[:3], self.pc_range[3:]
        return self.pseudo_reference_points.weight * (high - low) + low

    def position_embedding(
        self, image_from_ref_inv: torch.Tensor, focal_px: torch.Tensor, height: int, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Goal: 3D position embedding and ray descriptor ("cone") of every image token.

        Inputs: image_from_ref_inv (B, N, 4, 4) float32, image pixel (u d, v d, d, 1) -> reference
        point, per camera; focal_px (B, N, 2) (fx, fy) px; feature map size.
        Outputs: (B, N*h*w, C) embedding and (B, N*h*w, 8) cone; tokens camera-major."""
        batch, cameras = focal_px.shape[:2]
        cells = height * width
        depth = self.depths.shape[0]
        centers = feature_centers(height, width, self.config.stride, focal_px.device).view(
            cells, 1, 2
        )
        d = self.depths.view(1, depth, 1)
        # pixel (u, v) at depth d, homogeneous: (u d, v d, d, 1); official clamps d >= 1e-5
        uvd = torch.cat(
            [centers.expand(cells, depth, 2) * d.clamp(min=1e-5), d.expand(cells, depth, 1)], dim=-1
        )
        points = torch.einsum("bnij,pdj->bnpdi", image_from_ref_inv[..., :3, :3], uvd)
        points = points + image_from_ref_inv[:, :, None, None, :3, 3]  # (B, N, cells, D, 3)
        low, high = self.position_range[:3], self.position_range[3:]
        points = ((points - low) / (high - low)).reshape(batch, cameras * cells, depth * 3)
        embedding = self.position_encoder(inverse_sigmoid(points))
        # Official detail kept: intrinsics are repeated with .repeat(1, h*w, 1), so token t gets
        # the focal length of camera t % N, not of its own camera (t // (h*w)). Harmless when all
        # cameras share a focal length (our virtual cameras do), but needed for equal numbers.
        focal = (focal_px.abs() / 1e3).repeat(1, cells, 1)
        far_point, mid_point = points[..., -3:], points[..., -90:-87]  # depth samples 63 and 34
        return embedding, torch.cat([focal, far_point, mid_point], dim=-1)

    def forward(
        self,
        features: torch.Tensor,
        image_from_ref_inv: torch.Tensor,
        focal_px: torch.Tensor,
        memory: StreamMemory,
    ) -> HeadOutput:
        """Goal: 3D detections of one frame, and the memory for the next.

        Inputs: features (B, N, C, h, w) neck output per camera; image_from_ref_inv (B, N, 4, 4)
        float32, (u d, v d, d, 1) -> reference frame (the inverse of the official lidar2img);
        focal_px (B, N, 2); memory already carried into this frame (advance_memory or
        reset_memory), length memory_len. Output: HeadOutput."""
        cfg = self.config
        batch, cameras, channels, height, width = features.shape
        tokens = features.permute(0, 1, 3, 4, 2).reshape(batch, cameras * height * width, channels)
        pos_embed, cone = self.position_embedding(image_from_ref_inv, focal_px, height, width)
        image = self.spatial_alignment(self.memory_embed(tokens), cone)
        image_pos = self.featurized_pe(pos_embed, image)

        # learned queries: fixed reference points, no motion, age 0
        reference = self.reference_points.weight.expand(batch, -1, -1)
        query_pos = self.query_embedding(pos2posemb3d(reference))
        eye = torch.eye(4, device=features.device)[:3].flatten()
        still = nerf_encoding(
            torch.cat([reference.new_zeros(3), eye]).expand(batch, cfg.num_query, 15)
        )
        query = self.ego_pose_memory(torch.zeros_like(query_pos), still)
        query_pos = self.ego_pose_pe(query_pos, still)
        query_pos = query_pos + self.time_embedding(
            pos2posemb1d(reference.new_zeros(batch, cfg.num_query, 1))
        )

        # memory entries: their own reference points, motion since stored, velocity, age
        low, high = self.pc_range[:3], self.pc_range[3:]
        memory_reference = (memory.reference_point - low) / (high - low)
        motion = torch.cat(
            [memory.velocity, memory.age_s, memory.egopose[..., :3, :].flatten(-2)], dim=-1
        )
        motion = nerf_encoding(motion)
        memory_pos = self.ego_pose_pe(self.query_embedding(pos2posemb3d(memory_reference)), motion)
        memory_pos = memory_pos + self.time_embedding(pos2posemb1d(memory.age_s))
        memory_embedding = self.ego_pose_memory(memory.embedding, motion)

        # the first num_propagated memory entries become queries; the rest are keys only
        p = cfg.num_propagated
        query = torch.cat([query, memory_embedding[:, :p]], dim=1)
        query_pos = torch.cat([query_pos, memory_pos[:, :p]], dim=1)
        reference = torch.cat([reference, memory_reference[:, :p]], dim=1)
        decoded = self.decoder(
            query, query_pos, image, image_pos, memory_embedding[:, p:], memory_pos[:, p:]
        )

        cls_logits = self.cls_branch(decoded)
        boxes = self.reg_branch(decoded)
        centers = torch.sigmoid(boxes[..., :3] + inverse_sigmoid(reference)) * (high - low) + low
        boxes = torch.cat([centers, boxes[..., 3:]], dim=-1)
        new_memory = push_memory(
            memory=memory,
            embedding=decoded,
            centers=centers,
            velocity=boxes[..., 8:10],
            scores=torch.sigmoid(cls_logits).amax(dim=-1),
            count=cfg.topk_proposals,
        )
        return HeadOutput(cls_logits=cls_logits, boxes=boxes, memory=new_memory)
