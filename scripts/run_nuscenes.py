"""Run the StreamPETR port on nuScenes v1.0-mini val and write nuScenes results, then compare
with the official run (scripts/reference/run_official_nuscenes.py) if it exists.

  uv run python scripts/run_nuscenes.py
  .venv-reference/bin/python scripts/reference/evaluate_nuscenes.py <run folder>/results_nusc.json

Run folder <BEV_OUTPUT_ROOT>/nuscenes_mini/<date-time>/: config.yaml, run.yaml,
results_nusc.json, input_check.yaml (camera matrices and images against the official ones).
Images are decoded on CPU threads ahead of the GPU; resize, crop, normalization and the
network run on the GPU.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import yaml
from torchvision.io import decode_jpeg, read_file

from bev_perception.app.datasets.nuscenes import load_frames
from bev_perception.app.eval.nuscenes_results import to_submission
from bev_perception.base.common.device import get_device
from bev_perception.base.common.env import data_root
from bev_perception.base.common.run import start_run
from bev_perception.base.config.loader import config_from_args
from bev_perception.detection.preprocess import (
    camera_inputs,
    pil_resize_crop,
    prepare_images,
    streampetr_resize_crop,
)
from bev_perception.detection.streampetr.checkpoint import load_checkpoint
from bev_perception.detection.streampetr.memory import advance_memory
from bev_perception.detection.streampetr.model import StreamPETR

config, overrides = config_from_args(__doc__)
run_folder = start_run(config, overrides)
device = get_device()
root = data_root() / config.dataset.path
frames = load_frames(root, version="v1.0-mini", split="mini_val")
model = StreamPETR(config.detector).eval()
load_checkpoint(model, data_root() / config.detector.checkpoint)
model.to(device)
classes = config.detector.architecture.classes
official_dir = data_root() / "reference" / "nuscenes_mini_official"
official = (
    dict(np.load(official_dir / "inputs.npz")) if (official_dir / "inputs.npz").exists() else None
)
print(f"{len(frames)} frames, device {device} -> {run_folder}")


IMAGE = config.detector.image


def decode(frame):
    """CPU worker: the six JPEGs as one (6, 3, H, W) uint8 RGB tensor, and the resize rule.
    With image.resize "pil" the images are also resized and cropped here, with PIL."""
    images = [decode_jpeg(read_file(path)) for path in frame.image_paths]
    rule = streampetr_resize_crop(images[0].shape[1], images[0].shape[2], IMAGE)
    if IMAGE.resize == "pil":
        images = [
            torch.from_numpy(pil_resize_crop(i.permute(1, 2, 0).numpy(), rule).copy()).permute(
                2, 0, 1
            )
            for i in images
        ]
    return torch.stack(images), rule


results: dict[str, list] = {}
checks: dict[str, list] = {"lidar2img_max_rel": [], "image_max_abs": [], "image_mean_abs": []}
timings = []
memory = None
with torch.no_grad(), ThreadPoolExecutor(4, thread_name_prefix="decode") as pool:
    pending = [pool.submit(decode, f) for f in frames[:4]]
    for k, frame in enumerate(frames):
        raw, rule = pending[k].result()
        if k + 4 < len(frames):
            pending.append(pool.submit(decode, frames[k + 4]))
        start = time.perf_counter()
        images = prepare_images(raw.to(device), rule, IMAGE, resized=IMAGE.resize == "pil")
        ref_to_image, image_to_ref, focal = camera_inputs(
            frame.intrinsics, frame.camera_to_reference, rule
        )
        if k == 0 or frame.scene != frames[k - 1].scene:
            memory = model.initial_memory(batch=1)
        else:
            previous = frames[k - 1]
            motion = np.linalg.inv(frame.reference_to_world) @ previous.reference_to_world
            memory = advance_memory(
                memory=memory,
                current_from_previous=torch.from_numpy(motion.astype(np.float32))[None].to(device),
                elapsed_s=torch.tensor([frame.timestamp_s - previous.timestamp_s], device=device),
                length=config.detector.architecture.memory_len,
            )
        out = model(
            images=images[None],
            image_from_ref_inv=torch.from_numpy(image_to_ref.astype(np.float32))[None].to(device),
            focal_px=torch.from_numpy(focal.astype(np.float32))[None].to(device),
            memory=memory,
        )
        memory = out.memory
        det = model.detections(out)[0]
        boxes, scores, labels = (
            det.boxes.cpu().numpy(),
            det.scores.cpu().numpy(),
            det.labels.cpu().numpy(),
        )
        timings.append(time.perf_counter() - start)
        results[frame.token] = to_submission(
            token=frame.token,
            boxes=boxes,
            scores=scores,
            labels=labels,
            classes=classes,
            reference_to_ego=frame.reference_to_ego,
            ego_to_world=frame.ego_to_world,
        )
        if official is not None:
            theirs = official["lidar2img"][k]
            checks["lidar2img_max_rel"].append(
                float(np.abs(ref_to_image - theirs).max() / np.abs(theirs).max())
            )
            if f"images{k}" in official:
                diff = (images.cpu().numpy() - official[f"images{k}"]) * np.array(
                    config.detector.image.std
                )[:, None, None]
                checks["image_max_abs"].append(float(np.abs(diff).max()))  # 0-255 units
                checks["image_mean_abs"].append(float(np.abs(diff).mean()))
        if k % 20 == 0:
            print(f"frame {k}: {len(results[frame.token])} boxes, {timings[-1] * 1000:.0f} ms")

submission = {
    "meta": {
        "use_camera": True,
        "use_lidar": False,
        "use_radar": False,
        "use_map": False,
        "use_external": True,
    },
    "results": results,
}
(run_folder / "results_nusc.json").write_text(json.dumps(submission))
summary = {
    "frames": len(frames),
    "device": str(device),
    "frame_ms_median": float(np.median(timings) * 1000),
    "input_check": {k: (max(v) if v else None) for k, v in checks.items()},
}
(run_folder / "input_check.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
print(yaml.safe_dump(summary, sort_keys=False))
print(f"results: {run_folder / 'results_nusc.json'}")
