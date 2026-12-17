"""Run the OFFICIAL StreamPETR (thirdparty/StreamPETR) on a fixed input sequence and save its
inputs, intermediate tensors and outputs, for tests/test_streampetr_reference.py.

Runs in the reference environment (scripts/reference/setup_reference.sh), not the project's:

  .venv-reference/bin/python scripts/reference/dump_reference.py

Writes <BEV_DATA_ROOT or data>/reference/streampetr_reference.npz.

The input is synthetic but shaped like nuScenes after StreamPETR's test-time resize and crop:
six cameras around the car (nuScenes order and yaw), 704x256 images, intrinsics of a 1600x900
camera scaled by 0.44 and cropped 140 rows from the top. The images are smooth random fields
(fixed seed), not real scenes, so detections are not meaningful; the point is that both
implementations get identical numbers in and are compared number by number.

Frames: 0 starts a scene; 1-2 continue it while the car drives forward and turns (memory is
carried and moved with the ego motion); 3 starts a new scene (memory reset).

One change to the official code, at run time only: FlashAttention.forward asserts CUDA and
casts to fp16. It is replaced by the same attention in fp32 (scripts/reference/flash_attn),
so this reference is the official model in fp32. Python 3.8 syntax: this env is old.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STREAMPETR = ROOT / "thirdparty" / "StreamPETR"
CONFIG = (
    STREAMPETR / "projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_428q_nui_60e.py"
)
DATA_ROOT = Path(os.environ.get("BEV_DATA_ROOT", ROOT / "data"))
CHECKPOINT = DATA_ROOT / "checkpoints" / "stream_petr_r50_flash_704_bs2_seq_428q_nui_60e.pth"
OUTPUT = DATA_ROOT / "reference" / "streampetr_reference.npz"

# nuScenes camera order; yaw of each camera's optical axis, degrees, left of forward
CAMERA_YAW_DEG = [0.0, -55.0, 55.0, 180.0, 110.0, -110.0]
IMAGE_H, IMAGE_W = 256, 704
FOCAL_PX = 1266.4 * 0.44  # nuScenes front camera focal length x the test-time resize
CX, CY = 816.3 * 0.44, 491.5 * 0.44 - 140.0  # principal point after resize and crop
START_TIME_S = 1533151603.5  # absolute, like nuScenes timestamps (float64 in the pipeline)


def camera_matrices():
    """lidar2img, intrinsics, extrinsics (lidar2cam) for the six cameras, float32 (6, 4, 4).

    Reference frame: x forward, y left, z up. Camera: OpenCV (x right, y down, z forward),
    0.3 m below the reference origin, 1 m in front of the car's centre line rotated by yaw."""
    intrinsics, extrinsics = [], []
    for yaw_deg in CAMERA_YAW_DEG:
        yaw = math.radians(yaw_deg)
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        cam_to_ref = np.eye(4)
        cam_to_ref[:3, 0], cam_to_ref[:3, 1], cam_to_ref[:3, 2] = -left, -up, forward
        cam_to_ref[:3, 3] = forward * 1.0 + np.array([0.0, 0.0, -0.3])
        K = np.eye(4)
        K[0, 0], K[1, 1], K[0, 2], K[1, 2] = FOCAL_PX, FOCAL_PX, CX, CY
        intrinsics.append(K)
        extrinsics.append(np.linalg.inv(cam_to_ref))
    intrinsics = np.array(intrinsics, dtype=np.float32)
    extrinsics = np.array(extrinsics, dtype=np.float32)
    # as the official pipeline: lidar2img = intrinsics @ extrinsics, in float32
    return intrinsics @ extrinsics, intrinsics, extrinsics


def ego_pose(x, y, yaw):
    """reference -> world, float32 like the official dataset (convert_egopose_to_matrix_numpy)."""
    pose = np.eye(4, dtype=np.float32)
    pose[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    pose[:3, 3] = [x, y, 1.84]
    return pose


def invert_pose(pose):
    """As the official invert_matrix_egopose_numpy: R^T, -R^T t, float32."""
    inverse = np.zeros((4, 4), dtype=np.float32)
    inverse[:3, :3] = pose[:3, :3].T
    inverse[:3, 3] = -pose[:3, :3].T @ pose[:3, 3]
    inverse[3, 3] = 1.0
    return inverse


def smooth_images(rng):
    """(6, 3, 256, 704) float32: bilinear-upsampled noise, roughly in normalized-image range."""
    coarse = torch.from_numpy(rng.standard_normal((6, 3, 8, 22)).astype(np.float32))
    fine = torch.from_numpy(rng.standard_normal((6, 3, 64, 176)).astype(np.float32))
    up = torch.nn.functional.interpolate
    return (
        up(coarse, size=(IMAGE_H, IMAGE_W), mode="bilinear", align_corners=False)
        + 0.3 * up(fine, size=(IMAGE_H, IMAGE_W), mode="bilinear", align_corners=False)
    ).numpy()


def frames():
    """Four frames: (scene, time offset s, ego x, ego y, ego yaw)."""
    return [
        ("scene-a", 0.0, 410.0, 1180.0, 0.30),
        ("scene-a", 0.5, 413.8, 1181.2, 0.33),
        ("scene-a", 1.0, 417.5, 1182.6, 0.37),
        ("scene-b", 7.0, 1620.0, 905.0, -1.20),
    ]


def build_model():
    sys.path.insert(0, str(STREAMPETR))
    os.chdir(STREAMPETR)  # the config's _base_ paths are relative to the repository
    import importlib

    from flash_attn.flash_attn_interface import flash_attn_unpadded_kvpacked_func
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model as build

    importlib.import_module("projects.mmdet3d_plugin")
    from projects.mmdet3d_plugin.models.utils import attention

    def fp32_forward(self, q, kv, causal=False, key_padding_mask=None):
        assert key_padding_mask is None
        b, lq, h, d = q.shape
        lk = kv.shape[1]
        cu_q = torch.arange(0, (b + 1) * lq, lq, dtype=torch.int32)
        cu_k = torch.arange(0, (b + 1) * lk, lk, dtype=torch.int32)
        out = flash_attn_unpadded_kvpacked_func(
            q.reshape(b * lq, h, d),
            kv.reshape(b * lk, 2, h, d),
            cu_q,
            cu_k,
            lq,
            lk,
            0.0,
            softmax_scale=self.softmax_scale,
            causal=causal,
        )
        return out.reshape(b, lq, h, d), None

    attention.FlashAttention.forward = fp32_forward

    cfg = Config.fromfile(str(CONFIG))
    model = build(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, str(CHECKPOINT), map_location="cpu", strict=True)
    return model.eval()


def main():
    torch.set_grad_enabled(False)
    model = build_model()
    from mmdet3d.core.bbox import LiDARInstance3DBoxes

    head = model.pts_bbox_head
    captured = {}

    def keep(name):
        def hook(module, inputs, output):
            captured[name] = output

        return hook

    model.img_neck.register_forward_hook(keep("neck"))
    head.position_encoder.register_forward_hook(keep("position_encoder"))
    head.spatial_alignment.register_forward_hook(keep("spatial_alignment"))
    head.transformer.register_forward_hook(keep("transformer"))
    original_head_forward = head.forward

    def head_forward(*args, **kwargs):
        outs = original_head_forward(*args, **kwargs)
        captured["head"] = outs
        return outs

    head.forward = head_forward

    lidar2img, intrinsics, extrinsics = camera_matrices()
    rng = np.random.default_rng(20261217)
    out = {"lidar2img": lidar2img, "intrinsics": intrinsics, "extrinsics": extrinsics}
    for k, (scene, dt, x, y, yaw) in enumerate(frames()):
        images = smooth_images(rng)
        pose = ego_pose(x, y, yaw)
        timestamp = START_TIME_S + dt
        data = {
            "img": torch.from_numpy(images)[None],
            "lidar2img": torch.from_numpy(lidar2img)[None],
            "intrinsics": torch.from_numpy(intrinsics)[None],
            "extrinsics": torch.from_numpy(extrinsics)[None],
            "timestamp": torch.tensor([timestamp], dtype=torch.float64),
            "img_timestamp": torch.full((1, 6), timestamp, dtype=torch.float64),
            "ego_pose": torch.from_numpy(pose)[None],
            "ego_pose_inv": torch.from_numpy(invert_pose(pose))[None],
        }
        img_metas = [
            {
                "pad_shape": [(IMAGE_H, IMAGE_W, 3)] * 6,
                "scene_token": scene,
                "box_type_3d": LiDARInstance3DBoxes,
            }
        ]
        result = model.simple_test(img_metas, **data)[0]["pts_bbox"]

        p = f"frame{k}/"
        out[p + "images"] = images
        out[p + "timestamp"] = np.float64(timestamp)
        out[p + "ego_pose"] = pose
        out[p + "new_scene"] = np.bool_(k == 0 or frames()[k - 1][0] != scene)
        out[p + "neck0"] = captured["neck"][0].numpy()
        out[p + "position_encoder"] = captured["position_encoder"].numpy()
        out[p + "spatial_alignment"] = captured["spatial_alignment"].numpy()
        out[p + "outs_dec"] = captured["transformer"][0].numpy()
        out[p + "cls_scores"] = captured["head"]["all_cls_scores"][-1].numpy()
        out[p + "bbox_preds"] = captured["head"]["all_bbox_preds"][-1].numpy()
        out[p + "boxes"] = result["boxes_3d"].tensor.numpy()
        out[p + "scores"] = result["scores_3d"].numpy()
        out[p + "labels"] = result["labels_3d"].numpy()
        # memory after this frame, as the head keeps it (world frame, absolute times).
        # Copies: the next frame changes memory_timestamp in place (+=), which would also
        # change an array that shares its storage.
        out[p + "memory_embedding"] = head.memory_embedding.clone().numpy()
        out[p + "memory_reference_point"] = head.memory_reference_point.clone().numpy()
        out[p + "memory_timestamp"] = head.memory_timestamp.clone().numpy()
        out[p + "memory_egopose"] = head.memory_egopose.clone().numpy()
        out[p + "memory_velo"] = head.memory_velo.clone().numpy()
        print(
            "frame {} {}: {} boxes, top score {:.3f}".format(
                k, scene, len(result["scores_3d"]), float(result["scores_3d"].max())
            )
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **out)
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
