"""Load the official StreamPETR checkpoint into the port, checking every tensor.

Name changes (official -> here):
  img_backbone.*                                      backbone.*  (same layer names)
  img_neck.lateral_convs.{0,1}.conv.*                 neck.lateral{0,1}.*
  img_neck.fpn_convs.0.conv.*                         neck.output.*
  pts_bbox_head.cls_branches.{0..5}.*                 head.cls_branch.*  (6 equal copies)
  pts_bbox_head.reg_branches.{0..5}.*                 head.reg_branch.*  (6 equal copies)
  ...decoder.layers.{l}.attentions.0.attn.*           head.decoder.layers.{l}.self_attn.*
  ...decoder.layers.{l}.attentions.1.attn.*           head.decoder.layers.{l}.cross_attn.*
  ...decoder.layers.{l}.ffns.0.layers.0.0.*           head.decoder.layers.{l}.ffn.0.*
  ...decoder.layers.{l}.ffns.0.layers.1.*             head.decoder.layers.{l}.ffn.2.*
  ...decoder.layers.{l}.norms.{i}.*                   head.decoder.layers.{l}.norms.{i}.*
  pts_bbox_head.transformer.decoder.post_norm.*       head.decoder.post_norm.*
  pts_bbox_head.<other>                               head.<other>

Stored constants (pc_range, position_range, coords_d) are compared with the values the port
computes from yamls/detector.yaml. Training-only tensors (TRAINING_ONLY) are skipped by name;
anything else left over, or any parameter not filled, is an error.
"""

import re
from pathlib import Path

import torch

from bev_perception.detection.streampetr.model import StreamPETR

# 2D auxiliary head (training only: aux_2d_only) and loss weights
TRAINING_ONLY = ("img_roi_head.", "pts_bbox_head.code_weights", "pts_bbox_head.match_costs")
RENAMES = [
    (r"^img_backbone\.", "backbone."),
    (r"^img_neck\.lateral_convs\.(\d)\.conv\.", r"neck.lateral\1."),
    (r"^img_neck\.fpn_convs\.0\.conv\.", "neck.output."),
    (r"^pts_bbox_head\.cls_branches\.0\.", "head.cls_branch."),
    (r"^pts_bbox_head\.reg_branches\.0\.", "head.reg_branch."),
    (r"\.attentions\.0\.attn\.", ".self_attn."),
    (r"\.attentions\.1\.attn\.", ".cross_attn."),
    (r"\.ffns\.0\.layers\.0\.0\.", ".ffn.0."),
    (r"\.ffns\.0\.layers\.1\.", ".ffn.2."),
    (r"^pts_bbox_head\.transformer\.decoder\.", "head.decoder."),
    (r"^pts_bbox_head\.", "head."),
]


def official_to_port(official: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Goal: the official state dict under the port's names. Checks the shared branches and
    the stored constants are consumed by the caller (load_checkpoint)."""
    out = {}
    for name, tensor in official.items():
        if name.startswith(TRAINING_ONLY) or re.match(
            r"^pts_bbox_head\.(cls|reg)_branches\.[1-5]\.", name
        ):
            continue
        if name in (
            "pts_bbox_head.pc_range",
            "pts_bbox_head.position_range",
            "pts_bbox_head.coords_d",
        ):
            continue
        new = name
        for pattern, replacement in RENAMES:
            new = re.sub(pattern, replacement, new)
        out[new] = tensor
    return out


def load_checkpoint(model: StreamPETR, path: Path) -> None:
    """Goal: fill the model with the official weights, or fail loudly.

    Inputs: model (any device); path to the official .pth (a plain state dict, loaded with
    weights_only=True so no pickled code can run). Raises ValueError on any mismatch."""
    official = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    for branch in ("cls_branches", "reg_branches"):
        first = {k: v for k, v in official.items() if k.startswith(f"pts_bbox_head.{branch}.0.")}
        for i in range(1, 6):
            for k, v in first.items():
                if not torch.equal(v, official[k.replace(f"{branch}.0.", f"{branch}.{i}.")]):
                    raise ValueError(f"{branch}.{i} differs from {branch}.0: not one shared module")
    head = model.head
    for stored, computed in (
        ("pts_bbox_head.pc_range", head.pc_range),
        ("pts_bbox_head.position_range", head.position_range),
        ("pts_bbox_head.coords_d", head.depths),
    ):
        if not torch.allclose(official[stored], computed.cpu(), atol=1e-5):
            raise ValueError(f"{stored} in the checkpoint differs from yamls/detector.yaml")
    state = official_to_port(official)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    wrong = [k for k in set(state) & set(expected) if state[k].shape != expected[k].shape]
    if missing or unexpected or wrong:
        raise ValueError(
            f"checkpoint mismatch: missing {missing}, unexpected {unexpected}, shape {wrong}"
        )
    model.load_state_dict(state, strict=True)
