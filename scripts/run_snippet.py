"""Run the StreamPETR port on the vehicle's snippets and write its detections in the ego frame.

  uv run python scripts/run_snippet.py                     # every snippet, every keyframe
  uv run python scripts/run_snippet.py --snippets snippet_03_20261030T190246Z --every 5
  uv run python scripts/run_snippet.py --snippets snippet_03_20261030T190246Z --keyframes 200:300

The four fisheyes are resampled into the six nuScenes-like virtual cameras of
yamls/detector.yaml (geometry/virtual_camera.py), on the GPU with one grid_sample. The
network's reference frame is placed on the vehicle by detector.reference_to_ego. Memory is
reset at each snippet and moved between keyframes with the RTK ego motion and real time.

Run folder <BEV_OUTPUT_ROOT>/birmingham/<date-time>/: config.yaml, run.yaml, and per snippet
<snippet>/detections.csv (keyframe, timestamp, then app/eval/ego_boxes.COLUMNS; scores
>= --min-score), plus summary.yaml (timings). Draw them: scripts/view_snippet.py --detections.
"""

import argparse
import csv
import time

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from bev_perception.app.datasets.birmingham import (
    VideoReader,
    load_cameras,
    load_keyframes,
    snippets,
)
from bev_perception.app.eval.ego_boxes import COLUMNS, to_ego_rows
from bev_perception.base.common.device import get_device
from bev_perception.base.common.env import data_root
from bev_perception.base.common.rotation import pose
from bev_perception.base.common.run import start_run
from bev_perception.base.config.loader import load_config
from bev_perception.detection.preprocess import ResizeCrop, camera_inputs, prepare_images
from bev_perception.detection.streampetr.checkpoint import load_checkpoint
from bev_perception.detection.streampetr.memory import advance_memory
from bev_perception.detection.streampetr.model import StreamPETR
from bev_perception.geometry.virtual_camera import camera_rotation, remap_grid, virtual_camera

# which real camera each virtual slot is sampled from: the one that sees it nearest its axis
SOURCE = {
    "CAM_FRONT": "CAM_FRONT_FISHEYE",
    "CAM_FRONT_RIGHT": "CAM_RIGHT_FISHEYE",
    "CAM_FRONT_LEFT": "CAM_LEFT_FISHEYE",
    "CAM_BACK": "CAM_REAR_FISHEYE",
    "CAM_BACK_LEFT": "CAM_LEFT_FISHEYE",
    "CAM_BACK_RIGHT": "CAM_RIGHT_FISHEYE",
}
FISHEYE_MAX_THETA_DEG = 98.0  # half of the 196 deg field of view

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--snippets", nargs="+", help="snippet folder names (default: all)")
parser.add_argument("--every", type=int, default=1, help="use every n-th keyframe (5: ~2 Hz)")
parser.add_argument(
    "--keyframes", default=":", help="START:STOP slice of each snippet, e.g. 200:300 (~10 s)"
)
parser.add_argument("--min-score", type=float, default=0.1, help="lower scores are not written")
parser.add_argument(
    "--no-memory", action="store_true", help="diagnostic: reset the memory at every keyframe"
)
parser.add_argument(
    "--streams",
    type=int,
    default=1,
    help="memories used in turn: keyframe n uses memory n %% streams, so each memory sees "
    "frames streams x ~0.1 s apart (5: ~0.5 s, the training rate) while every keyframe is run",
)
parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override settings")
args = parser.parse_args()

overrides = ["data.dataset=birmingham", *args.set]
config = load_config(overrides)
run_folder = start_run(config, overrides)
device = get_device()
root = data_root() / config.dataset.path
cameras = load_cameras(root)
image = config.detector.image
classes = config.detector.architecture.classes

# virtual cameras and their lookup grids, once
reference_to_ego = pose(
    config.detector.reference_to_ego.rotation_wxyz, config.detector.reference_to_ego.translation
)
sources = sorted(set(SOURCE.values()))
virtual, grids = [], []
for slot in config.detector.virtual_cameras:
    k = np.array([[slot.fx, 0, slot.cx], [0, slot.fy, slot.cy], [0, 0, 1.0]])
    rotation = camera_rotation(slot.yaw_deg, slot.pitch_deg, slot.roll_deg)
    v = virtual_camera(
        slot.name, k, image.width, image.height, rotation, cameras[SOURCE[slot.name]]
    )
    grid, valid = remap_grid(v, cameras[v.source], FISHEYE_MAX_THETA_DEG)
    if not valid.all():
        raise ValueError(f"{slot.name}: {1 - valid.mean():.1%} of the view is outside {v.source}")
    virtual.append(v)
    grids.append(grid)
grid = torch.from_numpy(np.stack(grids)).to(device)  # (6, H, W, 2)
source_index = torch.tensor([sources.index(v.source) for v in virtual], device=device)
identity = ResizeCrop(1.0, (image.width, image.height), (0, 0, image.width, image.height))
reference_from_ego = np.linalg.inv(reference_to_ego)
_, image_to_ref, focal = camera_inputs(
    np.stack([v.k for v in virtual]),
    np.stack([reference_from_ego @ v.camera_to_ego for v in virtual]),
    identity,
)
image_to_ref = torch.from_numpy(image_to_ref.astype(np.float32))[None].to(device)
focal = torch.from_numpy(focal.astype(np.float32))[None].to(device)

model = StreamPETR(config.detector).eval()
load_checkpoint(model, data_root() / config.detector.checkpoint)
model.to(device)
print(f"device {device} -> {run_folder}")

summary = {}
chosen = [root / s for s in args.snippets] if args.snippets else snippets(root)
with torch.no_grad():
    for snippet in chosen:
        start, stop = (int(x) if x else None for x in args.keyframes.split(":"))
        keyframes = load_keyframes(snippet)[start:stop][:: args.every]
        readers = {
            s: VideoReader(snippet / "video" / f"{s}.mkv", (cameras[s].width, cameras[s].height))
            for s in sources
        }
        out_dir = run_folder / snippet.name
        out_dir.mkdir()
        decode_s, network_s, written = [], [], []
        previous, memories = {}, {}  # per stream: (time, reference_to_world), memory
        for n, kf in enumerate(keyframes):
            start = time.perf_counter()
            frames = [torch.from_numpy(readers[s].array(kf.frame_index[s]).copy()) for s in sources]
            decode_s.append(time.perf_counter() - start)

            start = time.perf_counter()
            raw = torch.stack(frames).to(device).permute(0, 3, 1, 2).float()  # (4, 3, H, W)
            views = F.grid_sample(raw[source_index], grid, mode="bilinear", align_corners=False)
            views = views.round().clamp(0, 255)  # as uint8 images, like the nuScenes pipeline
            images = prepare_images(views, identity, image, resized=True)
            reference_to_world = kf.ego_to_world @ reference_to_ego
            stream = n % args.streams
            if stream not in previous or args.no_memory:
                memory = model.initial_memory(batch=1)
            else:
                last_time, last_pose = previous[stream]
                motion = np.linalg.inv(reference_to_world) @ last_pose
                memory = advance_memory(
                    memory=memories[stream],
                    current_from_previous=torch.from_numpy(motion.astype(np.float32))[None].to(
                        device
                    ),
                    elapsed_s=torch.tensor([kf.timestamp_s - last_time], device=device),
                    length=config.detector.architecture.memory_len,
                )
            output = model(images[None], image_to_ref, focal, memory)
            memories[stream] = output.memory
            det = model.detections(output)[0]
            boxes, scores, labels = (
                det.boxes.cpu().numpy(),
                det.scores.cpu().numpy(),
                det.labels.cpu().numpy(),
            )
            network_s.append(time.perf_counter() - start)
            previous[stream] = (kf.timestamp_s, reference_to_world)

            rows = to_ego_rows(boxes, scores, labels, classes, reference_to_ego, args.min_score)
            written += [{"keyframe": kf.index, "timestamp": kf.timestamp_s, **row} for row in rows]
            if n % 100 == 0:
                strong = sum(r["score"] >= 0.3 for r in rows)
                print(f"{snippet.name} keyframe {kf.index}: {strong} boxes with score >= 0.3, "
                      f"{network_s[-1] * 1000:.0f} ms")  # fmt: skip
        with open(out_dir / "detections.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["keyframe", "timestamp", *COLUMNS])
            writer.writeheader()
            writer.writerows(written)
        for r in readers.values():
            r.close()
        summary[snippet.name] = {
            "keyframes": len(keyframes),
            "decode_ms_median": float(np.median(decode_s) * 1000),
            "network_ms_median": float(np.median(network_s) * 1000),
            "network_ms_p95": float(np.percentile(network_s, 95) * 1000),
        }
        print(yaml.safe_dump({snippet.name: summary[snippet.name]}, sort_keys=False))

(run_folder / "summary.yaml").write_text(
    yaml.safe_dump({"device": str(device), **summary}, sort_keys=False)
)
print(f"detections: {run_folder}/<snippet>/detections.csv")
