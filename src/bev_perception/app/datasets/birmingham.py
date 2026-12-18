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
