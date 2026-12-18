"""Diagnostic: nuScenes mini val through the vehicle's virtual-camera path, scored on labels.

  uv run python scripts/run_nuscenes_virtual.py --slots exact
  uv run python scripts/run_nuscenes_virtual.py --slots config
  .venv-reference/bin/python scripts/reference/evaluate_nuscenes.py <run folder>/results_nusc.json

Each image is resized as StreamPETR does (scale 0.44, 1600x900 -> 704x396), then resampled
with remap_grid + grid_sample into a virtual camera at the same centre, and the network gets
the virtual cameras' matrices, exactly as scripts/run_snippet.py does for the vehicle.
  exact:  virtual camera = the real camera after StreamPETR's crop: the lookup is the
          identity, so the score must equal scripts/run_nuscenes.py's (tests the plumbing).
  config: the six nominal level slots of yamls/detector.yaml (what the vehicle gets): the
          score drop is the cost of the slots differing from each car's real cameras.
Writes <BEV_OUTPUT_ROOT>/nuscenes_mini/<date-time>/results_nusc.json.
"""

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.io import decode_jpeg, read_file

from bev_perception.app.datasets.nuscenes import CAMERAS, load_frames
from bev_perception.app.eval.nuscenes_results import to_submission
from bev_perception.base.common.device import get_device
from bev_perception.base.common.env import data_root
from bev_perception.base.common.run import start_run
from bev_perception.base.config.loader import load_config
from bev_perception.detection.preprocess import (
    ResizeCrop,
    camera_inputs,
    prepare_images,
    streampetr_resize_crop,
)
from bev_perception.detection.streampetr.checkpoint import load_checkpoint
from bev_perception.detection.streampetr.memory import advance_memory
from bev_perception.detection.streampetr.model import StreamPETR
from bev_perception.geometry.virtual_camera import (
    PinholeCamera,
    camera_rotation,
    remap_grid,
    virtual_camera,
)

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--slots", choices=["exact", "config"], required=True)
args = parser.parse_args()

config = load_config()
run_folder = start_run(config, [f"slots={args.slots}"])
device = get_device()
frames = load_frames(data_root() / config.dataset.path, "v1.0-mini", "mini_val")
model = StreamPETR(config.detector).eval()
load_checkpoint(model, data_root() / config.detector.checkpoint)
model.to(device)
image = config.detector.image
rule = streampetr_resize_crop(900, 1600, image)
identity = ResizeCrop(1.0, (image.width, image.height), (0, 0, image.width, image.height))
slots = {s.name: s for s in config.detector.virtual_cameras}
print(f"slots {args.slots}, device {device} -> {run_folder}")

results, memory, previous = {}, None, None
with torch.no_grad():
    for k, frame in enumerate(frames):
        # every camera in the ego frame at the frame time (each placed by its own ego pose)
        ks, poses, grids = [], [], []
        for i, name in enumerate(CAMERAS):
            camera_to_ego = frame.reference_to_ego @ frame.camera_to_reference[i]
            # the resized (not yet cropped) image, in StreamPETR's convention u' = s u
            resized_k = np.diag([rule.scale, rule.scale, 1.0]) @ frame.intrinsics[i]
            source = PinholeCamera(name, resized_k, *rule.resized, camera_to_ego)
            if args.slots == "exact":
                k_virtual = rule.image_matrix @ frame.intrinsics[i]
                rotation = camera_to_ego[:3, :3]
            else:
                s = slots[name]
                k_virtual = np.array([[s.fx, 0, s.cx], [0, s.fy, s.cy], [0, 0, 1.0]])
                rotation = camera_rotation(s.yaw_deg, s.pitch_deg, s.roll_deg)
            v = virtual_camera(name, k_virtual, image.width, image.height, rotation, source)
            grid, valid = remap_grid(v, source, max_theta_deg=89)
            ks.append(v.k)
            poses.append(np.linalg.inv(frame.reference_to_ego) @ v.camera_to_ego)
            grids.append(grid)
        raw = torch.stack([decode_jpeg(read_file(p)) for p in frame.image_paths]).to(device).float()
        resized = F.interpolate(
            raw, size=rule.resized[::-1], mode="bicubic", align_corners=False, antialias=True
        )
        resized = resized.round().clamp(0, 255)  # as run_nuscenes.py's GPU resize
        grid = torch.from_numpy(np.stack(grids)).to(device)
        views = F.grid_sample(resized, grid, mode="bilinear", align_corners=False)
        views = views.round().clamp(0, 255)
        images = prepare_images(views, identity, image, resized=True)
        _, image_to_ref, focal = camera_inputs(np.stack(ks), np.stack(poses), identity)

        if k == 0 or frame.scene != frames[k - 1].scene:
            memory = model.initial_memory(batch=1)
        else:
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
        memory, previous = out.memory, frame
        det = model.detections(out)[0]
        results[frame.token] = to_submission(
            token=frame.token,
            boxes=det.boxes.cpu().numpy(),
            scores=det.scores.cpu().numpy(),
            labels=det.labels.cpu().numpy(),
            classes=config.detector.architecture.classes,
            reference_to_ego=frame.reference_to_ego,
            ego_to_world=frame.ego_to_world,
        )
        if k % 20 == 0:
            print(f"frame {k}: invalid virtual pixels {1 - np.mean(valid):.3f}")

meta = {"use_camera": True, "use_lidar": False, "use_radar": False, "use_map": False}
submission = {"meta": {**meta, "use_external": True}, "results": results}
(run_folder / "results_nusc.json").write_text(json.dumps(submission))
print(f"results: {run_folder / 'results_nusc.json'}")
