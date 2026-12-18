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
    dashboard_rows,
    load_cameras,
    load_frame_poses,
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
from bev_perception.geometry.virtual_camera import (
    camera_rotation,
    occluded_below,
    remap_grid,
    virtual_camera,
)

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
WIDE = "CAM_FRONT_WIDE"
WIDE_SIZE = (1280, 720)  # decoded size: 1 source px per virtual px, so the lookup does not alias
WIDE_MAX_THETA_DEG = 85.0  # beyond its 120 deg image and calibrated range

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
parser.add_argument(
    "--front",
    choices=["fisheye", "wide"],
    default="fisheye",
    help="source of CAM_FRONT: the bumper fisheye (0.79 m high) or the windshield camera "
    "(1.38 m, nearer nuScenes' 1.5 m; ~30 ms off the fisheyes, compensated with its own pose)",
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
if args.front == "wide":
    SOURCE["CAM_FRONT"] = WIDE
    cameras[WIDE] = cameras[WIDE].resized(*WIDE_SIZE)
sources = sorted(set(SOURCE.values()))
virtual, grids = [], []
for slot in config.detector.virtual_cameras:
    k = np.array([[slot.fx, 0, slot.cx], [0, slot.fy, slot.cy], [0, 0, 1.0]])
    rotation = camera_rotation(slot.yaw_deg, slot.pitch_deg, slot.roll_deg)
    v = virtual_camera(
        slot.name, k, image.width, image.height, rotation, cameras[SOURCE[slot.name]]
    )
    max_theta = WIDE_MAX_THETA_DEG if v.source == WIDE else FISHEYE_MAX_THETA_DEG
    grid, valid = remap_grid(v, cameras[v.source], max_theta)
    if not valid.all():
        raise ValueError(f"{slot.name}: {1 - valid.mean():.1%} of the view is outside {v.source}")
    virtual.append(v)
    grids.append(grid)
grid = torch.from_numpy(np.stack(grids)).to(device)  # (6, H, W, 2)
identity = ResizeCrop(1.0, (image.width, image.height), (0, 0, image.width, image.height))
reference_from_ego = np.linalg.inv(reference_to_ego)


def network_cameras(ego_now_from_ego_at_capture: dict[str, np.ndarray]):
    """The head's camera inputs. A camera not captured at the keyframe time is placed by the
    ego motion between its capture and the keyframe (T_ego(t0)<-ego(t_capture)); the virtual
    camera moves with its source, so its lookup grid stays valid."""
    poses = [
        reference_from_ego @ ego_now_from_ego_at_capture.get(v.source, np.eye(4)) @ v.camera_to_ego
        for v in virtual
    ]
    _, image_to_ref, focal = camera_inputs(
        np.stack([v.k for v in virtual]), np.stack(poses), identity
    )
    return (
        torch.from_numpy(image_to_ref.astype(np.float32))[None].to(device),
        torch.from_numpy(focal.astype(np.float32))[None].to(device),
    )


image_to_ref, focal = network_cameras({})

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
            s: VideoReader(
                snippet / "video" / f"{s}.mkv",
                (cameras[s].width, cameras[s].height),
                scale=s == WIDE,
            )
            for s in sources
        }
        wide_poses = load_frame_poses(snippet, WIDE) if WIDE in sources else {}
        # The windshield camera sees the dashboard (~11% of CAM_FRONT); left in, the network
        # reads it as a bus ahead. Fill it with the normalization mean, which the network
        # receives as zeros: no signal. (Black, never seen in nuScenes views, still gave a
        # phantom bus at a crossing in snippet 01.)
        fill = torch.tensor(image.mean, device=device)[:, None]
        dashboard = {}
        if WIDE in sources:
            rows = dashboard_rows(snippet, WIDE, WIDE_SIZE)
            for i, v in enumerate(virtual):
                if v.source == WIDE:
                    mask = occluded_below(grids[i], rows, *WIDE_SIZE)
                    dashboard[i] = torch.from_numpy(mask).to(device)
                    print(f"{snippet.name}: dashboard covers {mask.mean():.1%} of {v.name}")
        out_dir = run_folder / snippet.name
        out_dir.mkdir()
        decode_s, network_s, written = [], [], []
        previous, memories = {}, {}  # per stream: (time, reference_to_world), memory
        for n, kf in enumerate(keyframes):
            start = time.perf_counter()
            frames = {
                s: torch.from_numpy(readers[s].array(kf.frame_index[s]).copy()) for s in sources
            }
            decode_s.append(time.perf_counter() - start)

            start = time.perf_counter()
            raw = {s: f.to(device).permute(2, 0, 1)[None].float() for s, f in frames.items()}
            views = torch.cat(
                [
                    F.grid_sample(
                        raw[v.source], grid[i : i + 1], mode="bilinear", align_corners=False
                    )
                    for i, v in enumerate(virtual)
                ]
            )
            for i, mask in dashboard.items():
                views[i][:, mask] = fill
            views = views.round().clamp(0, 255)  # as uint8 images, like the nuScenes pipeline
            images = prepare_images(views, identity, image, resized=True)
            if wide_poses:  # the windshield camera's own capture pose
                _, wide_ego_to_world = wide_poses[kf.frame_index[WIDE]]
                motion = np.linalg.inv(kf.ego_to_world) @ wide_ego_to_world
                image_to_ref, focal = network_cameras({WIDE: motion})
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
