"""The vehicle's snippets (yamls/datasets/birmingham.yaml): cameras, keyframes, logged boxes,
and video frames.

Layout (one package, several snippets):
  calibration/cameras.json      per camera: K, D (Kannala-Brandt k1..k4), sensor2ego, size
  snippet_XX_<start>/video/<CAM>.mkv, keyframes.csv, frames.csv, boxes.csv
Ego frame: x forward, y left, z up, origin mid-wheelbase on the ground. Poses are ego->global
(quaternion w x y z, RTK). The four fisheyes are captured at the same instant: a keyframe's
timestamp is theirs, and its pose is the ego pose at that time.
"""

import csv
import itertools
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from bev_perception.base.common.rotation import pose
from bev_perception.geometry.virtual_camera import FisheyeCamera

CATEGORIES = ("vehicle", "pedestrian", "cyclist")  # classes of the logged boxes


@dataclass(frozen=True)
class Keyframe:
    index: int  # keyframe number in the snippet
    timestamp_s: float  # capture time of the four fisheyes, unix s
    frame_index: dict[str, int]  # video frame of each camera
    ego_to_world: np.ndarray  # (4, 4) T_world<-ego at timestamp_s


def snippets(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("snippet_*") if p.is_dir())


def load_cameras(root: Path) -> dict[str, FisheyeCamera]:
    """Goal: every camera of calibration/cameras.json, by name."""
    raw = json.loads((root / "calibration" / "cameras.json").read_text())
    return {
        name: FisheyeCamera(
            name=name,
            k=np.array(c["K"], dtype=np.float64),
            d=np.array(c["D"], dtype=np.float64),
            width=int(c["width"]),
            height=int(c["height"]),
            camera_to_ego=np.array(c["sensor2ego"], dtype=np.float64),
        )
        for name, c in raw.items()
    }


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_keyframes(snippet: Path) -> list[Keyframe]:
    """Goal: the snippet's keyframes in time order."""
    out = []
    for row in _rows(snippet / "keyframes.csv"):
        rotation = [float(row[k]) for k in ("ego_qw", "ego_qx", "ego_qy", "ego_qz")]
        translation = [float(row[k]) for k in ("ego_x", "ego_y", "ego_z")]
        frames = {k[len("frame_") :]: int(v) for k, v in row.items() if k.startswith("frame_")}
        out.append(
            Keyframe(
                int(row["keyframe"]), float(row["timestamp"]), frames, pose(rotation, translation)
            )
        )
    return sorted(out, key=lambda k: k.timestamp_s)


def load_frame_poses(snippet: Path, camera: str) -> dict[int, tuple[float, np.ndarray]]:
    """Goal: frame index -> (capture time, unix s; T_world<-ego at that time) for one camera's
    video, from frames.csv. Needed for the front wide camera, which is not captured at the
    keyframe time (up to ~30 ms off)."""
    out = {}
    for row in _rows(snippet / "frames.csv"):
        if row["camera"] == camera:
            rotation = [float(row[k]) for k in ("ego_qw", "ego_qx", "ego_qy", "ego_qz")]
            translation = [float(row[k]) for k in ("ego_x", "ego_y", "ego_z")]
            out[int(row["frame_index"])] = (float(row["timestamp"]), pose(rotation, translation))
    return out


def load_logged_boxes(snippet: Path) -> dict[int, list[dict]]:
    """Goal: the vehicle's own detections (boxes.csv) by keyframe; values as floats, except
    track_id and category (strings). Ego frame, centre of the box (z = height / 2)."""
    out: dict[int, list[dict]] = {}
    for row in _rows(snippet / "boxes.csv"):
        box = {k: (v if k in ("track_id", "category") else float(v)) for k, v in row.items()}
        out.setdefault(int(row["keyframe"]), []).append(box)
    return out


def still_bottom_rows(
    frames: np.ndarray,
    threshold: float = 8.0,
    blur_px: int = 15,
    smooth_cols: int = 41,
    margin_px: int = 4,
) -> np.ndarray:
    """Goal: per image column, the first row of the still region at the bottom of the image:
    the part of the car the camera sees (CAM_FRONT_WIDE: the dashboard, ~1/3 of the image).

    Inputs: frames (N, H, W, 3) uint8 spread over a drive, so the road and scene change.
    A pixel is still if its temporal std (mean over channels, box-blurred by blur_px) is below
    threshold grey levels. The still run touching the bottom edge is the car; a sliding median
    over smooth_cols columns stops single columns leaking up along still scenery. The blur
    pulls the edge down by up to blur_px / 2 next to moving scene (and rounds off steps in the
    edge over as many columns); margin_px moves it back up.
    Output: (W,) int rows; H - margin_px where the column has no still bottom run."""
    std = frames.astype(np.float32).std(0).mean(-1)
    k = blur_px
    padded = np.pad(std, k // 2, mode="edge").cumsum(0).cumsum(1)
    padded = np.pad(padded, ((1, 0), (1, 0)))
    blurred = (padded[k:, k:] - padded[:-k, k:] - padded[k:, :-k] + padded[:-k, :-k]) / k**2
    still = blurred < threshold
    run = np.cumprod(still[::-1], axis=0).sum(0)  # still rows counted up from the bottom edge
    first = still.shape[0] - run
    half = smooth_cols // 2
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(first, half, mode="edge"), smooth_cols
    )
    return np.maximum(np.median(windows, axis=1).astype(int) - margin_px, 0)


def dashboard_rows(
    snippet: Path, camera: str, size: tuple[int, int], frames: int = 30, min_speed: float = 2.0
) -> np.ndarray:
    """Goal: still_bottom_rows of one camera's video, scaled to size (w, h), from `frames`
    keyframes spread over the snippet. Only keyframes where the car moves faster than
    min_speed m/s are used: while it waits at a light the road is still too, and would be
    taken for dashboard."""
    keyframes = load_keyframes(snippet)
    moving = [
        b
        for a, b in itertools.pairwise(keyframes)
        if np.linalg.norm(b.ego_to_world[:3, 3] - a.ego_to_world[:3, 3])
        > min_speed * (b.timestamp_s - a.timestamp_s)
    ]
    if len(moving) < frames:
        raise ValueError(f"{snippet.name}: {len(moving)} moving keyframes, {frames} needed")
    chosen = [moving[i] for i in np.linspace(0, len(moving) - 1, frames).astype(int)]
    reader = VideoReader(snippet / "video" / f"{camera}.mkv", size, scale=True)
    try:
        images = np.stack([reader.array(i) for i in sorted(k.frame_index[camera] for k in chosen)])
    finally:
        reader.close()
    return still_bottom_rows(images)


class VideoReader:
    """Frames of one video in decode order, optionally scaled to (w, h) by ffmpeg, through a
    pipe. frame_index in the csv files counts decoded frames from the start, as here."""

    def __init__(self, path: Path, size: tuple[int, int], scale: bool = False):
        self.size, self.index, self.frame = size, -1, None
        command = ["ffmpeg", "-v", "error", "-i", str(path)]
        if scale:
            command += ["-vf", f"scale={size[0]}:{size[1]}"]
        command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE)

    def read(self, index: int) -> bytes:
        """Goal: raw RGB bytes of frame `index`. Indices must not decrease between calls."""
        if index < self.index:
            raise ValueError(f"frame {index} is behind the reader, at {self.index}")
        n = self.size[0] * self.size[1] * 3
        while self.index < index:
            data = self.process.stdout.read(n)
            if len(data) < n:
                raise RuntimeError(f"video ended before frame {index}")
            self.frame, self.index = data, self.index + 1
        return self.frame

    def get(self, index: int) -> Image.Image:
        return Image.frombytes("RGB", self.size, self.read(index))

    def array(self, index: int) -> np.ndarray:
        """(h, w, 3) uint8 view of frame `index` (read-only)."""
        return np.frombuffer(self.read(index), np.uint8).reshape(self.size[1], self.size[0], 3)

    def close(self):
        self.process.kill()
        self.process.wait()
