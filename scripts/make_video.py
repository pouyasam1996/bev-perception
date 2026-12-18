"""Draw a run's detections as videos: the six cameras with 3D boxes, next to a top view.

  uv run python scripts/make_video.py outputs/nuscenes_mini/<date-time>
  uv run python scripts/make_video.py <run folder> --set video.score_threshold=0.4

Reads <run folder>/results_nusc.json (written by scripts/run_nuscenes.py; the network does not
run again) and writes <run folder>/video/<scene>.mp4, one per scene. Settings: yamls/video.yaml.
Needs the ffmpeg program.
"""

import argparse
import itertools
import json
from pathlib import Path

from bev_perception.app.datasets.nuscenes import CAMERAS, load_frames, load_ground_truth
from bev_perception.app.viz.render import render_frame
from bev_perception.app.viz.video import write_video
from bev_perception.base.common.env import data_root
from bev_perception.base.config.loader import load_config

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("run_folder", type=Path)
parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override settings")
args = parser.parse_args()

config = load_config(args.set)
root = data_root() / config.dataset.path
results = json.loads((args.run_folder / "results_nusc.json").read_text())["results"]
frames = load_frames(root, version="v1.0-mini", split="mini_val")
if missing := [f.token for f in frames if f.token not in results]:
    raise SystemExit(f"{len(missing)} of {len(frames)} frames have no results in {args.run_folder}")
ground_truth = load_ground_truth(root, "v1.0-mini", frames) if config.video.ground_truth else {}


def render(scene_frames):
    """The scene's video frames, drawn one at a time."""
    for k, frame in enumerate(scene_frames, start=1):
        seconds = frame.timestamp_s - scene_frames[0].timestamp_s
        yield render_frame(
            frame=frame,
            cameras=CAMERAS,
            detections=results[frame.token],
            ground_truth=ground_truth.get(frame.token, []),
            config=config.video,
            caption=f"{frame.scene}  {k}/{len(scene_frames)}  {seconds:.1f} s"
            f"  score >= {config.video.score_threshold:g}",
        )


folder = args.run_folder / "video"
folder.mkdir(exist_ok=True)
# frames are in time order and scenes do not overlap, so each scene is one consecutive group
for scene, group in itertools.groupby(frames, key=lambda f: f.scene):
    scene_frames = list(group)
    path = folder / f"{scene}.mp4"
    write_video(path, render(scene_frames), config.video.fps)
    print(f"{path}: {len(scene_frames)} frames, {len(scene_frames) / config.video.fps:.0f} s")
