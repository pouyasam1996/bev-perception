"""Compare the port with the official StreamPETR, stage by stage, on the reference dump
(scripts/reference/dump_reference.py). Used by scripts/compare_reference.py and the tests.

The official memory lives in the world frame with absolute times; it is converted to the
port's convention (current frame, ages) before comparing (see memory.py):
  reference_point = T_frame<-world p,  age_s = official_timestamp + t_frame,
  egopose = T_frame<-world @ official_egopose.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bev_perception.detection.streampetr.memory import StreamMemory, advance_memory
from bev_perception.detection.streampetr.model import StreamPETR


@dataclass
class StageDiff:
    frame: int
    stage: str
    max_abs: float  # largest |port - official|
    max_ref: float  # largest |official|, for scale


def frame_inputs(ref: dict, k: int, device) -> dict:
    """The port's inputs for frame k: images, inverse camera matrices (float64 inverse,
    then float32), focal lengths."""
    lidar2img = ref["lidar2img"].astype(np.float64)
    intrinsics = ref["intrinsics"]
    return {
        "images": torch.from_numpy(ref[f"frame{k}/images"])[None].to(device),
        "image_from_ref_inv": torch.from_numpy(np.linalg.inv(lidar2img).astype(np.float32))[
            None
        ].to(device),
        "focal_px": torch.from_numpy(np.stack([intrinsics[:, 0, 0], intrinsics[:, 1, 1]], -1))[
            None
        ].to(device),
    }


def official_memory(ref: dict, k: int) -> dict[str, np.ndarray]:
    """Official memory after frame k, in the port's convention (current frame, ages)."""
    pose = ref[f"frame{k}/ego_pose"].astype(np.float64)
    world_to_frame = np.linalg.inv(pose)
    points = ref[f"frame{k}/memory_reference_point"][0].astype(np.float64)
    points = points @ world_to_frame[:3, :3].T + world_to_frame[:3, 3]
    return {
        "embedding": ref[f"frame{k}/memory_embedding"][0],
        "reference_point": points,
        "age_s": ref[f"frame{k}/memory_timestamp"][0] + float(ref[f"frame{k}/timestamp"]),
        "egopose": world_to_frame @ ref[f"frame{k}/memory_egopose"][0].astype(np.float64),
        "velocity": ref[f"frame{k}/memory_velo"][0],
    }


def match_boxes(det, ref: dict, k: int, score_tol: float = 1e-4) -> tuple[np.ndarray, int]:
    """Official boxes of frame k, put in the port's order.

    Two boxes whose scores differ by ~1e-7 can come out of top-k in either order, so boxes are
    compared as sets: each port box is paired with the official box of the same label, a score
    within score_tol, and the nearest values. Returns those boxes and how many pairs moved."""
    ours = det.boxes.cpu().numpy().astype(np.float64)
    labels, scores = det.labels.cpu().numpy(), det.scores.cpu().numpy()
    theirs = ref[f"frame{k}/boxes"].astype(np.float64)
    their_labels, their_scores = ref[f"frame{k}/labels"], ref[f"frame{k}/scores"]
    matched, swaps = np.empty_like(theirs), 0
    for i in range(len(ours)):
        same = (their_labels == labels[i]) & (np.abs(their_scores - scores[i]) < score_tol)
        candidates = np.flatnonzero(same)
        j = candidates[np.abs(theirs[candidates] - ours[i]).max(axis=1).argmin()]
        matched[i] = theirs[j]
        swaps += int(j != i)
    return matched, swaps


def compare(model: StreamPETR, reference_path: Path, device) -> list[StageDiff]:
    """Goal: run the port on every frame of the dump and measure each stage's difference.

    Inputs: model with the official weights, on `device`; the dump. Output: one StageDiff per
    (frame, stage). Memory is carried by the port itself from frame to frame, so errors that
    build up through the memory show in later frames."""
    ref = dict(np.load(reference_path))
    frames = sorted({int(k.split("/")[0][5:]) for k in ref if k.startswith("frame")})
    diffs: list[StageDiff] = []

    def add(k, stage, ours, theirs):
        ours = np.asarray(ours, dtype=np.float64)
        theirs = np.asarray(theirs, dtype=np.float64)
        if ours.shape != theirs.shape:
            raise ValueError(f"frame {k} {stage}: shape {ours.shape} vs {theirs.shape}")
        diffs.append(
            StageDiff(k, stage, float(np.abs(ours - theirs).max()), float(np.abs(theirs).max()))
        )

    memory: StreamMemory | None = None
    with torch.no_grad():
        for k in frames:
            inputs = frame_inputs(ref, k, device)
            if bool(ref[f"frame{k}/new_scene"]):
                memory = model.initial_memory(batch=1)
            else:
                previous = ref[f"frame{k - 1}/ego_pose"].astype(np.float64)
                current = ref[f"frame{k}/ego_pose"].astype(np.float64)
                motion = torch.from_numpy((np.linalg.inv(current) @ previous).astype(np.float32))
                elapsed = float(ref[f"frame{k}/timestamp"]) - float(ref[f"frame{k - 1}/timestamp"])
                memory = advance_memory(
                    memory=memory,
                    current_from_previous=motion[None].to(device),
                    elapsed_s=torch.tensor([elapsed], dtype=torch.float32, device=device),
                    length=model.config.architecture.memory_len,
                )
            features = model.features(inputs["images"])
            add(k, "neck features", features[0].cpu(), ref[f"frame{k}/neck0"])
            out = model.head(features, inputs["image_from_ref_inv"], inputs["focal_px"], memory)
            add(k, "class logits", out.cls_logits.cpu(), ref[f"frame{k}/cls_scores"])
            add(
                k, "box centres (m)", out.boxes[..., :3].cpu(), ref[f"frame{k}/bbox_preds"][..., :3]
            )
            add(
                k,
                "box other values",
                out.boxes[..., 3:].cpu(),
                ref[f"frame{k}/bbox_preds"][..., 3:],
            )
            det = model.detections(out)[0]
            add(k, "decoded scores", det.scores.cpu(), ref[f"frame{k}/scores"])
            add(k, "decoded labels", det.labels.cpu(), ref[f"frame{k}/labels"])
            matched, swaps = match_boxes(det, ref, k)
            add(k, "decoded boxes", det.boxes.cpu(), matched)
            diffs.append(StageDiff(k, "rank swaps (near-ties)", float(swaps), 0.0))
            theirs = official_memory(ref, k)
            for name in ("embedding", "reference_point", "age_s", "egopose", "velocity"):
                add(k, f"memory {name}", getattr(out.memory, name)[0].cpu(), theirs[name])
            memory = out.memory
    return diffs
