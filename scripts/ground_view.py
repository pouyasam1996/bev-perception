"""Top-down view of the ground from the four fisheyes, using only the calibration: a check
of the calibration and a detector-free reference for where nearby objects touch the ground.

  uv run python scripts/ground_view.py <snippet folder> <keyframe>
  uv run python scripts/ground_view.py <snippet folder> 200 --detections <run>/<snippet>/detections.csv

Every ground point (x, y, z = 0 in the ego frame, the ground under the car) is coloured from the
fisheye that sees it nearest its optical axis. Only things ON the ground are drawn in the right
place: lane lines, crosswalks, curbs, tyre contact points, shadows. Anything above the ground
(car bodies, poles) is smeared away from the camera that sees it.
Checks: lines must run straight and unbroken across the seams between cameras (thin grey lines
where the chosen camera changes); widths must be right (US lane ~3.4-3.7 m). Boxes: footprints
of the logged detections (white) and of ours (orange, score >= --score); a box is right where
its footprint sits on the tyres. Grid every 5 m; the ego outline is yellow.
Writes outputs/ground_view/<snippet>_<keyframe>.png (gitignored: footage is held-out data).
"""

import argparse
import csv
import io
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bev_perception.app.datasets.birmingham import load_cameras, load_keyframes, load_logged_boxes

FISHEYES = ("CAM_FRONT_FISHEYE", "CAM_LEFT_FISHEYE", "CAM_RIGHT_FISHEYE", "CAM_REAR_FISHEYE")
MAX_THETA = np.radians(80)  # beyond this the fisheye is too compressed to be useful


def frame(path: Path, index: int) -> np.ndarray:
    png = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{index})",
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float32)


def bilinear(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    x = np.clip(uv[..., 0], 0, image.shape[1] - 1.001)
    y = np.clip(uv[..., 1], 0, image.shape[0] - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def footprint(row: dict) -> np.ndarray:
    """(4, 2) ego x-y corners of a box row (centre, length, width, yaw)."""
    x, y, yaw = float(row["x"]), float(row["y"]), float(row["yaw"])
    half_l, half_w = float(row["length"]) / 2, float(row["width"]) / 2
    local = np.array([[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]])
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + [x, y]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snippet", type=Path)
    parser.add_argument("keyframe", type=int)
    parser.add_argument("--detections", type=Path)
    parser.add_argument("--score", type=float, default=0.4)
    parser.add_argument("--range", type=float, default=20.0, help="half-width of the view, m")
    parser.add_argument("--px-per-m", type=float, default=25.0)
    args = parser.parse_args()

    cameras = load_cameras(args.snippet.parent)
    kf = next(k for k in load_keyframes(args.snippet) if k.index == args.keyframe)
    side = int(2 * args.range * args.px_per_m)
    # image row r, column c <-> ego x (forward, up the image), y (left, left in the image)
    rows, cols = np.mgrid[0:side, 0:side] + 0.5
    ground = np.stack(
        [args.range - rows / args.px_per_m, args.range - cols / args.px_per_m, np.zeros_like(rows)],
        axis=-1,
    )
    best_theta = np.full((side, side), np.inf)
    chosen = np.full((side, side), -1)
    out = np.zeros((side, side, 3), np.float32)
    for n, name in enumerate(FISHEYES):
        camera = cameras[name]
        cam_from_ego = np.linalg.inv(camera.camera_to_ego)
        pixels, theta = camera.project(ground @ cam_from_ego[:3, :3].T + cam_from_ego[:3, 3])
        inside = (
            (pixels[..., 0] >= 0)
            & (pixels[..., 0] <= camera.width - 1)
            & (pixels[..., 1] >= 0)
            & (pixels[..., 1] <= camera.height - 1)
        )
        take = inside & (theta < MAX_THETA) & (theta < best_theta)
        image = frame(args.snippet / "video" / f"{name}.mkv", kf.frame_index[name])
        out[take] = bilinear(image, pixels[take])
        best_theta[take], chosen[take] = theta[take], n

    canvas = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    seam = np.zeros((side, side), bool)  # where the chosen camera changes
    seam[:, 1:] |= chosen[:, 1:] != chosen[:, :-1]
    seam[1:] |= chosen[1:] != chosen[:-1]
    canvas_array = np.asarray(canvas).copy()
    canvas_array[seam] = (128, 128, 128)
    canvas = Image.fromarray(canvas_array)
    draw = ImageDraw.Draw(canvas)

    def px(xy):
        return [(side / 2 - p[1] * args.px_per_m, side / 2 - p[0] * args.px_per_m) for p in xy]

    for m in np.arange(-args.range, args.range + 0.1, 5):
        draw.line(px([(m, -args.range), (m, args.range)]), fill=(70, 70, 70), width=1)
        draw.line(px([(-args.range, m), (args.range, m)]), fill=(70, 70, 70), width=1)
    ego = footprint({"x": 0.0, "y": 0.0, "yaw": 0.0, "length": 4.8, "width": 1.9})
    draw.polygon(px(ego), outline=(255, 255, 0))
    for row in load_logged_boxes(args.snippet).get(args.keyframe, []):
        draw.polygon(px(footprint(row)), outline=(255, 255, 255), width=2)
    if args.detections:
        with open(args.detections, newline="") as f:
            for row in csv.DictReader(f):
                if int(row["keyframe"]) == args.keyframe and float(row["score"]) >= args.score:
                    draw.polygon(px(footprint(row)), outline=(255, 150, 40), width=2)
    draw.text((6, 6), f"{args.snippet.name} keyframe {args.keyframe}: ground view, 5 m grid",
              fill=(255, 255, 0))  # fmt: skip
    folder = Path("outputs") / "ground_view"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.snippet.name}_{args.keyframe}.png"
    canvas.save(path)
    print(path)


if __name__ == "__main__":
    main()
