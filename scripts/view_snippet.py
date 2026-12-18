"""Draw a vehicle snippet's logged 3D boxes on its five cameras, next to a top view, as an mp4.

  uv run python scripts/view_snippet.py data/birmingham/driving_snippets_package/snippet_03_20261030T190246Z
  uv run python scripts/view_snippet.py <snippet folder> --keyframes 150:300 --fps 5

One video frame per keyframe (about 10 Hz, unevenly spaced: the caption gives the real time).
Boxes are the car's own onboard detections (boxes.csv), not ground truth. Colours: vehicle
orange, pedestrian blue, cyclist pink; the number on a box is its track id.
Writes outputs/<snippet>/reference_boxes.mp4 (gitignored: the footage is held-out data).
Needs the ffmpeg program. Calibration is read from <snippet folder>/../calibration/cameras.json.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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

# camera views as seen from above: front row, then back row; the top view goes on the right
GRID = (
    ("CAM_LEFT_FISHEYE", "CAM_FRONT_FISHEYE", "CAM_RIGHT_FISHEYE"),
    ("CAM_FRONT_WIDE", "CAM_REAR_FISHEYE", None),
)
CELL = (480, 384)  # px per camera view: a 1920 x 1536 fisheye scaled by 1/4
COLOR = {"vehicle": GROUPS["vehicle"][0], "pedestrian": GROUPS["pedestrian"][0]}
COLOR["cyclist"] = GROUPS["cycle"][0]
# largest angle off the optical axis that is drawn: half of the 196 deg fisheye field of view;
# the 120 deg front camera is cut at 85 deg, beyond its image and its calibrated range
MAX_THETA = {"CAM_FRONT_WIDE": np.radians(85)}
FISHEYE_MAX_THETA = np.radians(98)
SAMPLES = 16  # points per box edge: straight edges are curves in a fisheye image


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def kannala_brandt(points: np.ndarray, k: np.ndarray, d: np.ndarray) -> tuple:
    """Goal: (N, 3) points in the camera frame (x right, y down, z forward), m -> (N, 2) pixels
    and (N,) angle off the optical axis, rad.

    OpenCV's fisheye model (cv2.fisheye.projectPoints), written with atan2 instead of atan(r):
    the same for z > 0, and still defined for points 90 deg or more off the axis, which a
    196 deg lens sees."""
    x, y, z = points.T
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    theta_d = theta * (1 + d[0] * t2 + d[1] * t2**2 + d[2] * t2**3 + d[3] * t2**4)
    scale = np.where(r > 1e-9, theta_d / np.maximum(r, 1e-9), 0.0)
    pixels = np.stack([k[0, 0] * x * scale + k[0, 2], k[1, 1] * y * scale + k[1, 2]], axis=1)
    return pixels, theta


class VideoReader:
    """Frames of one video in decode order, scaled to (w, h) by ffmpeg, read through a pipe."""

    def __init__(self, path: Path, size: tuple[int, int]):
        self.size, self.index, self.frame = size, -1, None
        command = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={size[0]}:{size[1]}"]
        command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE)

    def get(self, index: int) -> Image.Image:
        """Goal: frame `index` (0 = first decoded). Indices must not decrease between calls."""
        if index < self.index:
            raise ValueError(f"frame {index} is behind the reader, at {self.index}")
        n = self.size[0] * self.size[1] * 3
        while self.index < index:
            data = self.process.stdout.read(n)
            if len(data) < n:
                raise RuntimeError(f"video ended before frame {index}")
            self.frame, self.index = data, self.index + 1
        return Image.frombytes("RGB", self.size, self.frame)

    def close(self):
        self.process.kill()
        self.process.wait()


def draw_camera(image, k, d, camera_from_ego, boxes, max_theta, font):
    """Goal: draw each box's edges, and its track id, on `image` (already scaled; k matches it)."""
    draw = ImageDraw.Draw(image)
    steps = np.linspace(0.0, 1.0, SAMPLES)[:, None]
    for record, color in boxes:
        corners = transform(camera_from_ego, box_corners(record))
        for i, j in EDGES + FRONT_CROSS:
            points = corners[i] + steps * (corners[j] - corners[i])
            pixels, theta = kannala_brandt(points, k, d)
            visible = theta < max_theta
            # draw each run of consecutive visible points as one polyline
            run = []
            for pixel, ok in zip(pixels, visible, strict=True):
                if ok:
                    run.append(tuple(pixel))
                elif run:
                    if len(run) > 1:
                        draw.line(run, fill=color, width=2 if (i, j) in EDGES else 1)
                    run = []
            if len(run) > 1:
                draw.line(run, fill=color, width=2 if (i, j) in EDGES else 1)
        top, theta = kannala_brandt(corners[[0, 1, 4, 5]].mean(0, keepdims=True), k, d)
        if theta[0] < max_theta:
            draw.text(tuple(top[0]), record["track_id"], color, font, anchor="mb",
                      stroke_width=1, stroke_fill=(0, 0, 0))  # fmt: skip


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snippet", type=Path, help="a snippet_XX_<start> folder")
    parser.add_argument("--keyframes", default=":", help="START:STOP slice, e.g. 100:250")
    parser.add_argument("--fps", type=float, default=10.0, help="10 is about real time")
    parser.add_argument("--range", type=float, default=60.0, help="top view half-width, m")
    parser.add_argument("--out", type=Path, help="default outputs/<snippet>/reference_boxes.mp4")
    args = parser.parse_args()

    calibration = json.loads((args.snippet.parent / "calibration/cameras.json").read_text())
    start, stop = (int(s) if s else None for s in args.keyframes.split(":"))
    keyframes = read_csv(args.snippet / "keyframes.csv")[start:stop]
    boxes_by_keyframe: dict[str, list] = {}
    for row in read_csv(args.snippet / "boxes.csv"):
        yaw = float(row["yaw"])
        record = {  # nuScenes-style record in the ego frame, as render.box_corners expects
            "size": [float(row["width"]), float(row["length"]), float(row["height"])],
            "rotation": [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)],
            "translation": [float(row["x"]), float(row["y"]), float(row["z"])],
            "track_id": row["track_id"],
        }
        boxes_by_keyframe.setdefault(row["keyframe"], []).append((record, COLOR[row["category"]]))

    # each camera: scaled intrinsics and a reader. ffmpeg's scaling maps pixel centres, so
    # u' = s (u + 0.5) - 0.5, i.e. f' = s f and c' = s (c + 0.5) - 0.5
    cameras = {}
    for name in (n for row in GRID for n in row if n):
        c = calibration[name]
        s = min(CELL[0] / c["width"], CELL[1] / c["height"])
        size = (round(c["width"] * s / 2) * 2, round(c["height"] * s / 2) * 2)
        k = np.array(c["K"], dtype=np.float64)
        k[:2, :2] *= s
        k[:2, 2] = s * (k[:2, 2] + 0.5) - 0.5
        cameras[name] = {
            "k": k,
            "d": np.array(c["D"]),
            "camera_from_ego": np.linalg.inv(np.array(c["sensor2ego"])),
            "max_theta": MAX_THETA.get(name, FISHEYE_MAX_THETA),
            "reader": VideoReader(args.snippet / c["video"], size),
        }

    font = ImageFont.load_default(13)
    side = 2 * CELL[1]
    t0 = float(keyframes[0]["timestamp"])

    def render():
        for row in keyframes:
            boxes = boxes_by_keyframe.get(row["keyframe"], [])
            canvas = Image.new("RGB", (3 * CELL[0] + side, side), BACKGROUND)
            for r, names in enumerate(GRID):
                for col, name in enumerate(names):
                    if name is None:
                        continue
                    cam = cameras[name]
                    image = cam["reader"].get(int(row[f"frame_{name}"]))
                    draw_camera(image, cam["k"], cam["d"], cam["camera_from_ego"], boxes,
                                cam["max_theta"], font)  # fmt: skip
                    ImageDraw.Draw(image).text((6, 4), name, TEXT, font, stroke_width=2,
                                               stroke_fill=(0, 0, 0))  # fmt: skip
                    x = col * CELL[0] + (CELL[0] - image.width) // 2
                    y = r * CELL[1] + (CELL[1] - image.height) // 2
                    canvas.paste(image, (x, y))
            bev = draw_bev(np.eye(4), [(rec, color, 2) for rec, color in boxes], side,
                           args.range, font)  # fmt: skip
            draw = ImageDraw.Draw(bev)
            caption = (f"{args.snippet.name}  keyframe {row['keyframe']}"
                       f"  t = {float(row['timestamp']) - t0:.2f} s  {len(boxes)} logged boxes")  # fmt: skip
            draw.text((8, 6), caption, TEXT, font)
            for line, (name, color) in enumerate(reversed(COLOR.items()), start=1):
                draw.text((8, side - 6 - line * 17), name, color, font)
            canvas.paste(bev, (3 * CELL[0], 0))
            yield canvas

    out = args.out or Path("outputs") / args.snippet.name / "reference_boxes.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_video(out, render(), args.fps)
    finally:
        for cam in cameras.values():
            cam["reader"].close()
    print(
        f"{out}: {len(keyframes)} keyframes, {len(keyframes) / args.fps:.0f} s at {args.fps:g} fps"
    )


if __name__ == "__main__":
    main()
