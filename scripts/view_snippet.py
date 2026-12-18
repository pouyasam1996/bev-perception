"""Draw a vehicle snippet's 3D boxes on its five cameras, next to a top view, as an mp4.

  uv run python scripts/view_snippet.py data/birmingham/driving_snippets_package/snippet_03_20261030T190246Z
  uv run python scripts/view_snippet.py <snippet folder> --keyframes 150:300 --fps 5
  uv run python scripts/view_snippet.py <snippet folder> --detections <run>/<snippet>/detections.csv

One video frame per keyframe (about 10 Hz, unevenly spaced: the caption gives the real time).
The vehicle's own logged detections (boxes.csv, not ground truth) are drawn coloured by class
(vehicle orange, pedestrian blue, cyclist pink) with their track id; with --detections, they
are drawn thin and white instead, and ours (scripts/run_snippet.py) coloured by class, only
keyframes that have our detections, scores >= --score.
Writes outputs/<snippet>/reference_boxes.mp4, or detections.mp4 next to the detections file
(gitignored: the footage is held-out data). Needs the ffmpeg program.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bev_perception.app.datasets.birmingham import (
    VideoReader,
    load_cameras,
    load_keyframes,
    load_logged_boxes,
)
from bev_perception.app.viz.render import (
    BACKGROUND,
    EDGES,
    FRONT_CROSS,
    GROUPS,
    TEXT,
    box_corners,
    draw_bev,
    transform,
)
from bev_perception.app.viz.video import write_video
from bev_perception.geometry.virtual_camera import kannala_brandt

# camera views as seen from above: front row, then back row; the top view goes on the right
GRID = (
    ("CAM_LEFT_FISHEYE", "CAM_FRONT_FISHEYE", "CAM_RIGHT_FISHEYE"),
    ("CAM_FRONT_WIDE", "CAM_REAR_FISHEYE", None),
)
CELL = (480, 384)  # px per camera view: a 1920 x 1536 fisheye scaled by 1/4
COLOR = {"vehicle": GROUPS["vehicle"][0], "pedestrian": GROUPS["pedestrian"][0]}
COLOR["cyclist"] = GROUPS["cycle"][0]
LOGGED = (235, 235, 235)  # the logged boxes, when ours are drawn too
# largest angle off the optical axis that is drawn: half of the 196 deg fisheye field of view;
# the 120 deg front camera is cut at 85 deg, beyond its image and its calibrated range
MAX_THETA = {"CAM_FRONT_WIDE": np.radians(85)}
FISHEYE_MAX_THETA = np.radians(98)
SAMPLES = 16  # points per box edge: straight edges are curves in a fisheye image


def record(row: dict) -> dict:
    """A box row (ego frame, centre, length/width/height, yaw) as the nuScenes-style record
    render.box_corners expects."""
    yaw = float(row["yaw"])
    return {
        "size": [float(row["width"]), float(row["length"]), float(row["height"])],
        "rotation": [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)],
        "translation": [float(row["x"]), float(row["y"]), float(row["z"])],
        "label": row.get("track_id", ""),
    }


def draw_camera(image, camera, camera_from_ego, boxes, max_theta, font):
    """Goal: draw each (record, colour, width) box's edges, and its label, on `image`; camera
    is the FisheyeCamera at the image's size."""
    draw = ImageDraw.Draw(image)
    steps = np.linspace(0.0, 1.0, SAMPLES)[:, None]
    for rec, color, width in boxes:
        corners = transform(camera_from_ego, box_corners(rec))
        for i, j in EDGES + FRONT_CROSS:
            points = corners[i] + steps * (corners[j] - corners[i])
            pixels, theta = kannala_brandt(points, camera.k, camera.d)
            line_width = width if (i, j) in EDGES else 1
            # draw each run of consecutive visible points as one polyline
            run = []
            for pixel, ok in zip(pixels, theta < max_theta, strict=True):
                if ok:
                    run.append(tuple(pixel))
                    continue
                if len(run) > 1:
                    draw.line(run, fill=color, width=line_width)
                run = []
            if len(run) > 1:
                draw.line(run, fill=color, width=line_width)
        if rec["label"]:
            top, theta = kannala_brandt(corners[[0, 1, 4, 5]].mean(0), camera.k, camera.d)
            if theta < max_theta:
                draw.text(tuple(top), rec["label"], color, font, anchor="mb",
                          stroke_width=1, stroke_fill=(0, 0, 0))  # fmt: skip


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snippet", type=Path, help="a snippet_XX_<start> folder")
    parser.add_argument("--keyframes", default=":", help="START:STOP slice, e.g. 100:250")
    parser.add_argument("--detections", type=Path, help="detections.csv of scripts/run_snippet.py")
    parser.add_argument("--score", type=float, default=0.3, help="our boxes below are not drawn")
    parser.add_argument("--fps", type=float, default=10.0, help="10 is about real time")
    parser.add_argument("--range", type=float, default=60.0, help="top view half-width, m")
    parser.add_argument("--out", type=Path, help="output mp4")
    args = parser.parse_args()

    cameras = load_cameras(args.snippet.parent)
    logged = load_logged_boxes(args.snippet)
    keyframes = load_keyframes(args.snippet)
    ours: dict[int, list] = {}
    if args.detections:
        with open(args.detections, newline="") as f:
            for row in csv.DictReader(f):
                ours.setdefault(int(row["keyframe"]), [])
                if float(row["score"]) >= args.score:
                    ours[int(row["keyframe"])].append(row)
        keyframes = [k for k in keyframes if k.index in ours]
    start, stop = (int(s) if s else None for s in args.keyframes.split(":"))
    keyframes = keyframes[start:stop]

    views = {}
    for name in (n for row in GRID for n in row if n):
        full = cameras[name]
        s = min(CELL[0] / full.width, CELL[1] / full.height)
        size = (round(full.width * s / 2) * 2, round(full.height * s / 2) * 2)
        views[name] = {
            "camera": full.resized(*size),
            "camera_from_ego": np.linalg.inv(full.camera_to_ego),
            "max_theta": MAX_THETA.get(name, FISHEYE_MAX_THETA),
            "reader": VideoReader(args.snippet / "video" / f"{name}.mkv", size, scale=True),
        }

    font = ImageFont.load_default(13)
    side = 2 * CELL[1]
    t0 = keyframes[0].timestamp_s

    def render():
        for kf in keyframes:
            if args.detections:
                boxes = [(record(b), LOGGED, 1) for b in logged.get(kf.index, [])]
                boxes += [(record(b), COLOR[b["category"]], 2) for b in ours[kf.index]]
            else:
                boxes = [(record(b), COLOR[b["category"]], 2) for b in logged.get(kf.index, [])]
            canvas = Image.new("RGB", (3 * CELL[0] + side, side), BACKGROUND)
            for r, names in enumerate(GRID):
                for col, name in enumerate(names):
                    if name is None:
                        continue
                    view = views[name]
                    image = view["reader"].get(kf.frame_index[name])
                    draw_camera(image, view["camera"], view["camera_from_ego"], boxes,
                                view["max_theta"], font)  # fmt: skip
                    ImageDraw.Draw(image).text((6, 4), name, TEXT, font, stroke_width=2,
                                               stroke_fill=(0, 0, 0))  # fmt: skip
                    x = col * CELL[0] + (CELL[0] - image.width) // 2
                    y = r * CELL[1] + (CELL[1] - image.height) // 2
                    canvas.paste(image, (x, y))
            bev = draw_bev(np.eye(4), boxes, side, args.range, font)
            draw = ImageDraw.Draw(bev)
            count = f"{len(logged.get(kf.index, []))} logged"
            if args.detections:
                count += f", {len(ours[kf.index])} ours (score >= {args.score:g})"
            caption = f"{args.snippet.name}  keyframe {kf.index}  t = {kf.timestamp_s - t0:.2f} s"
            draw.text((8, 6), caption, TEXT, font)
            draw.text((8, 24), count, TEXT, font)
            legend = list(COLOR.items())
            if args.detections:
                legend = [(f"ours: {n}", c) for n, c in legend] + [("logged (vehicle)", LOGGED)]
            for line, (name, color) in enumerate(reversed(legend), start=1):
                draw.text((8, side - 6 - line * 17), name, color, font)
            canvas.paste(bev, (3 * CELL[0], 0))
            yield canvas

    if args.out:
        out = args.out
    elif args.detections:
        out = args.detections.parent / "detections.mp4"
    else:
        out = Path("outputs") / args.snippet.name / "reference_boxes.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_video(out, render(), args.fps)
    finally:
        for view in views.values():
            view["reader"].close()
    print(
        f"{out}: {len(keyframes)} keyframes, {len(keyframes) / args.fps:.0f} s at {args.fps:g} fps"
    )


if __name__ == "__main__":
    main()
