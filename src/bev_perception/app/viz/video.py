"""Images -> an H.264 mp4, by piping raw frames to the ffmpeg program."""

import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

from PIL import Image


def write_video(path: Path, images: Iterable[Image.Image], fps: int) -> None:
    """Goal: write RGB images, all of one even-sized (w, h), as an mp4 that common players open.

    Images are taken one at a time, so a generator keeps only one in memory. An existing file
    is replaced. Raises RuntimeError if ffmpeg is missing or fails (its message is printed)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found: install it, e.g. brew install ffmpeg")
    images = iter(images)
    first = next(images)
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{first.width}x{first.height}"]
    command += ["-r", str(fps), "-i", "-"]
    command += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]
    command += ["-movflags", "+faststart", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        process.stdin.write(first.tobytes())
        for image in images:
            if image.size != first.size:
                raise ValueError(f"video frames differ in size: {first.size}, {image.size}")
            process.stdin.write(image.tobytes())
    except BrokenPipeError:
        pass  # ffmpeg stopped early: reported below from its exit code
    finally:
        process.communicate()  # closes the pipe and waits, so ffmpeg never outlives the call
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {process.returncode} writing {path}")
