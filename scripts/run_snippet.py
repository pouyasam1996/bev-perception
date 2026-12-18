"""Run the StreamPETR port on the vehicle's snippets, then compare its detections with the
vehicle's logged ones: the one command for inference and evaluation.

  uv run python scripts/run_snippet.py              # 3 snippets x ~600 keyframes, ~6 min (M3)
  uv run python scripts/run_snippet.py --snippets snippet_03_20261030T190246Z --keyframes 200:300

Adaptation to the vehicle (docs/findings.md):
- Views: the six camera slots the checkpoint was trained on (yamls/detector.yaml) are virtual
  pinhole cameras, each resampled on the GPU with one fixed grid_sample lookup from the real
  camera that sees it nearest its axis (geometry/virtual_camera.py). CAM_FRONT comes from the
  windshield camera (--front wide, 1.38 m high, near nuScenes' 1.5 m) or the bumper fisheye.
- Dashboard: the windshield camera sees the dashboard, which the network takes for a bus ahead.
  It is found as the still region at the bottom of moving frames and filled with the
  normalization mean (zeros after normalization: no signal).
- Frames: the network's reference frame sits where it sits on the nuScenes car
  (detector.reference_to_ego); boxes go back to the ego frame with the same transform.
- Time: the windshield camera is up to ~30 ms off the fisheyes; it is placed with the ego pose
  at its own capture time. The memory is moved between keyframes with the RTK ego motion and
  the real elapsed time (keyframes are 65-270 ms apart).
- Memory rate: keyframe n uses memory n % --streams, so each memory sees frames ~0.5 s apart
  (5 streams), the rate it was trained at, while every keyframe is still detected.

Run folder <BEV_OUTPUT_ROOT>/birmingham/<date-time>/: config.yaml, run.yaml, per snippet
<snippet>/detections.csv (keyframe, timestamp, then app/eval/ego_boxes.COLUMNS, scores >=
--min-score), summary.yaml (timings), agreement.yaml (app/eval/logged.py). Draw the boxes:
scripts/view_snippet.py --detections. Needs the ffmpeg program.
"""

import argparse
import csv
import time
from pathlib import Path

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
from bev_perception.app.eval.logged import compare_run, report
from bev_perception.base.common.device import get_device
from bev_perception.base.common.env import data_root
from bev_perception.base.common.rotation import pose
from bev_perception.base.common.run import start_run
from bev_perception.base.config.detector import DetectorConfig
from bev_perception.base.config.loader import load_config
from bev_perception.detection.preprocess import ResizeCrop, camera_inputs, prepare_images
from bev_perception.detection.streampetr.checkpoint import load_checkpoint
from bev_perception.detection.streampetr.model import StreamPETR
from bev_perception.detection.streampetr.stream import Stream
from bev_perception.geometry.virtual_camera import (
    FisheyeCamera,
    VirtualCamera,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--snippets", nargs="+", help="snippet folder names (default: all)")
    parser.add_argument("--keyframes", default=":", help="START:STOP slice of each snippet")
    parser.add_argument("--every", type=int, default=1, help="use every n-th keyframe")
    parser.add_argument("--front", choices=["wide", "fisheye"], default="wide",
                        help="source of CAM_FRONT: windshield camera or bumper fisheye")  # fmt: skip
    parser.add_argument("--streams", type=int, default=5,
                        help="memories used in turn (5: each sees frames ~0.5 s apart)")  # fmt: skip
    parser.add_argument("--min-score", type=float, default=0.1, help="lower scores not written")
    parser.add_argument("--score", type=float, default=0.4, help="evaluation: our score cut")
    parser.add_argument("--max-range", type=float, default=50.0, help="evaluation: range, m")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="settings")
    args = parser.parse_args()
    if args.streams < 1 or args.every < 1:
        parser.error("--streams and --every must be >= 1")
    return args


def build_views(
    detector: DetectorConfig, cameras: dict[str, FisheyeCamera], source: dict[str, str]
) -> tuple[list[VirtualCamera], list[np.ndarray]]:
    """Goal: the six virtual cameras, in the checkpoint's camera order, and their lookup grids
    ((H, W, 2) float32, remap_grid). Every virtual pixel must land inside its source."""
    image = detector.image
    views, grids = [], []
    for slot in detector.virtual_cameras:
        k = np.array([[slot.fx, 0, slot.cx], [0, slot.fy, slot.cy], [0, 0, 1.0]])
        rotation = camera_rotation(slot.yaw_deg, slot.pitch_deg, slot.roll_deg)
        real = cameras[source[slot.name]]
        view = virtual_camera(slot.name, k, image.width, image.height, rotation, real)
        max_theta = WIDE_MAX_THETA_DEG if real.name == WIDE else FISHEYE_MAX_THETA_DEG
        grid, valid = remap_grid(view, real, max_theta)
        if not valid.all():
            raise ValueError(
                f"{slot.name}: {1 - valid.mean():.1%} of the view is outside {real.name}"
            )
        views.append(view)
        grids.append(grid)
    return views, grids


def dashboard_masks(
    snippet: Path, views: list[VirtualCamera], grids: list[np.ndarray], device: torch.device
) -> dict[int, torch.Tensor]:
    """Goal: view index -> (H, W) bool, the pixels of views from the windshield camera that
    show the dashboard. Found per snippet from its moving frames (birmingham.dashboard_rows)."""
    if not any(v.source == WIDE for v in views):
        return {}
    rows = dashboard_rows(snippet, WIDE, WIDE_SIZE)
    masks = {}
    for i, view in enumerate(views):
        if view.source == WIDE:
            mask = occluded_below(grids[i], rows, *WIDE_SIZE)
            masks[i] = torch.from_numpy(mask).to(device)
            print(f"{snippet.name}: dashboard covers {mask.mean():.1%} of {view.name}")
    return masks


def detect_snippet(snippet, keyframes, cameras, views, grids, model, args, config, device):
    """Goal: our detections on the chosen keyframes of one snippet, as ego-frame rows, and the
    per-keyframe times (decode; upload + resampling + network + decode to the CPU), s."""
    image, classes = config.detector.image, config.detector.architecture.classes
    ref = config.detector.reference_to_ego
    reference_to_ego = pose(ref.rotation_wxyz, ref.translation)
    reference_from_ego = np.linalg.inv(reference_to_ego)
    identity = ResizeCrop(1.0, (image.width, image.height), (0, 0, image.width, image.height))
    intrinsics = np.stack([v.k for v in views])
    grid = torch.from_numpy(np.stack(grids)).to(device)  # (6, H, W, 2)
    masks = dashboard_masks(snippet, views, grids, device)
    fill = torch.tensor(image.mean, device=device)[:, None]
    wide_poses = load_frame_poses(snippet, WIDE) if any(v.source == WIDE for v in views) else {}
    streams = [Stream(model, device) for _ in range(args.streams)]  # new memories per snippet

    sources = sorted({v.source for v in views})
    readers = {
        s: VideoReader(snippet / "video" / f"{s}.mkv", (cameras[s].width, cameras[s].height),
                       scale=s == WIDE)
        for s in sources
    }  # fmt: skip
    rows, decode_s, gpu_s = [], [], []
    try:
        for n, kf in enumerate(keyframes):
            start = time.perf_counter()
            frames = {
                s: torch.from_numpy(readers[s].array(kf.frame_index[s]).copy()) for s in sources
            }
            decode_s.append(time.perf_counter() - start)

            start = time.perf_counter()
            raw = {s: f.to(device).permute(2, 0, 1)[None].float() for s, f in frames.items()}
            sampled = torch.cat([
                F.grid_sample(raw[v.source], grid[i : i + 1], mode="bilinear", align_corners=False)
                for i, v in enumerate(views)
            ])  # fmt: skip
            for i, mask in masks.items():
                sampled[i][:, mask] = fill
            sampled = sampled.round().clamp(0, 255)  # uint8 values, like decoded images
            images = prepare_images(sampled, identity, image, resized=True)
            # each camera at the keyframe time: T_ego(t_kf)<-ego(t_capture) @ T_ego<-cam
            moved = {}
            if wide_poses:
                _, wide_ego_to_world = wide_poses[kf.frame_index[WIDE]]
                moved[WIDE] = np.linalg.inv(kf.ego_to_world) @ wide_ego_to_world
            camera_to_ref = np.stack([
                reference_from_ego @ moved.get(v.source, np.eye(4)) @ v.camera_to_ego for v in views
            ])  # fmt: skip
            _, image_to_ref, focal = camera_inputs(intrinsics, camera_to_ref, identity)
            det = streams[n % len(streams)](
                images, image_to_ref, focal, kf.timestamp_s, kf.ego_to_world @ reference_to_ego
            )
            gpu_s.append(time.perf_counter() - start)

            boxes = to_ego_rows(det.boxes, det.scores, det.labels, classes, reference_to_ego,
                                args.min_score)  # fmt: skip
            rows += [{"keyframe": kf.index, "timestamp": kf.timestamp_s, **b} for b in boxes]
            if n % 100 == 0:
                strong = sum(b["score"] >= args.score for b in boxes)
                print(f"{snippet.name} keyframe {kf.index}: {strong} boxes with score >= "
                      f"{args.score:g}, {gpu_s[-1] * 1000:.0f} ms")  # fmt: skip
    finally:
        for reader in readers.values():
            reader.close()
    return rows, decode_s, gpu_s


def main():
    args = parse_args()
    overrides = ["data.dataset=birmingham", *args.set]
    config = load_config(overrides)
    run_folder = start_run(config, overrides)
    device = get_device()
    root = data_root() / config.dataset.path

    cameras = load_cameras(root)
    source = dict(SOURCE)
    if args.front == "wide":
        source["CAM_FRONT"] = WIDE
        cameras[WIDE] = cameras[WIDE].resized(*WIDE_SIZE)  # decoded at this size by ffmpeg
    views, grids = build_views(config.detector, cameras, source)

    model = StreamPETR(config.detector).eval()
    load_checkpoint(model, data_root() / config.detector.checkpoint)
    model.to(device)
    print(f"device {device} -> {run_folder}")

    start, stop = (int(x) if x else None for x in args.keyframes.split(":"))
    chosen = [root / s for s in args.snippets] if args.snippets else snippets(root)
    summary = {"device": str(device)}
    with torch.no_grad():
        for snippet in chosen:
            keyframes = load_keyframes(snippet)[start:stop][:: args.every]
            rows, decode_s, gpu_s = detect_snippet(
                snippet, keyframes, cameras, views, grids, model, args, config, device
            )
            (run_folder / snippet.name).mkdir()
            with open(run_folder / snippet.name / "detections.csv", "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["keyframe", "timestamp", *COLUMNS])
                writer.writeheader()
                writer.writerows(rows)
            summary[snippet.name] = {
                "keyframes": len(keyframes),
                "decode_ms_median": float(np.median(decode_s) * 1000),
                "network_ms_median": float(np.median(gpu_s) * 1000),
                "network_ms_p95": float(np.percentile(gpu_s, 95) * 1000),
            }
            print(yaml.safe_dump({snippet.name: summary[snippet.name]}, sort_keys=False))
    (run_folder / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))

    result = compare_run(run_folder, root, args.score, args.max_range)
    (run_folder / "agreement.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
    print(report(result))
    print(f"\n-> {run_folder}: <snippet>/detections.csv, summary.yaml, agreement.yaml")


if __name__ == "__main__":
    main()
