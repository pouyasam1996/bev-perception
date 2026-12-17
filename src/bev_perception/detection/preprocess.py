"""Camera images and calibration -> the detector's inputs, on the GPU.

Reproduces StreamPETR's test-time image pipeline (thirdparty/StreamPETR/projects/
mmdet3d_plugin/datasets/pipelines/transform_3d.py, ResizeCropFlipRotImage with
training=False, then NormalizeMultiviewImage):
  1. resize by s = max(out_h / H, out_w / W) to (int(W s), int(H s)), bicubic, as PIL does
     on uint8 images (antialiased, result rounded to uint8);
  2. crop out_h rows at the bottom of the resized image and out_w columns in the middle;
  3. RGB, (x - mean) / std.
The camera matrix follows the image: K' = A K with A = [[s, 0, -crop_x], [0, s, -crop_y]].
"""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from bev_perception.base.config.detector import ImageConfig


@dataclass(frozen=True)
class ResizeCrop:
    scale: float  # resize factor
    resized: tuple[int, int]  # (width, height) after resizing, px
    crop: tuple[int, int, int, int]  # (x0, y0, x1, y1) in the resized image, px

    @property
    def image_matrix(self) -> np.ndarray:
        """(3, 3) A: original pixel -> network-input pixel."""
        return np.array(
            [[self.scale, 0, -self.crop[0]], [0, self.scale, -self.crop[1]], [0, 0, 1.0]]
        )


def streampetr_resize_crop(height: int, width: int, config: ImageConfig) -> ResizeCrop:
    """Goal: StreamPETR's test-time resize and crop for an image of height x width px
    (_sample_augmentation, training=False, bot_pct_lim (0, 0)). nuScenes 1600x900 -> scale
    0.44, 704x396, crop rows 140-396."""
    scale = max(config.height / height, config.width / width)
    new_w, new_h = int(width * scale), int(height * scale)
    crop_y = new_h - config.height
    crop_x = int(max(0, new_w - config.width) / 2)
    return ResizeCrop(
        scale, (new_w, new_h), (crop_x, crop_y, crop_x + config.width, crop_y + config.height)
    )


def pil_resize_crop(image: np.ndarray, rule: ResizeCrop) -> np.ndarray:
    """Goal: the official resize and crop on the CPU, with PIL (bicubic, uint8), exactly.

    Input: (H, W, 3) uint8. Output: (out_h, out_w, 3) uint8. PIL releases the GIL while it
    resizes, so the decode threads can run this in parallel."""
    return np.asarray(Image.fromarray(image).resize(rule.resized).crop(rule.crop))


def prepare_images(
    images: torch.Tensor, rule: ResizeCrop, config: ImageConfig, resized: bool = False
) -> torch.Tensor:
    """Goal: network input from camera images, on the images' device.

    Input: images (N, 3, H, W) uint8 RGB; resized: True if they are already resized and
    cropped (pil_resize_crop). Output: (N, 3, out_h, out_w) float32, normalized."""
    x = images.float()
    if not resized:
        width, height = rule.resized
        x = F.interpolate(
            x, size=(height, width), mode="bicubic", align_corners=False, antialias=True
        )
        x = x.round().clamp(0, 255)  # PIL works on uint8: its output is rounded to 0..255
        x0, y0, x1, y1 = rule.crop
        x = x[:, :, y0:y1, x0:x1]
    mean = torch.tensor(config.mean, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(config.std, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def camera_inputs(
    intrinsics: np.ndarray, camera_to_reference: np.ndarray, rule: ResizeCrop
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Goal: the head's camera inputs, float64 on the CPU (cast to float32 by the caller).

    Inputs: intrinsics (N, 3, 3) of the original images; camera_to_reference (N, 4, 4).
    Outputs: reference_to_image (N, 4, 4), the official lidar2img = K' T_cam<-ref;
    its inverse (N, 4, 4), what the head takes; focal_px (N, 2) of the network input."""
    cameras = intrinsics.shape[0]
    k = np.tile(np.eye(4), (cameras, 1, 1))
    k[:, :3, :3] = rule.image_matrix @ intrinsics
    reference_to_image = k @ np.linalg.inv(camera_to_reference)
    return (
        reference_to_image,
        np.linalg.inv(reference_to_image),
        np.stack([k[:, 0, 0], k[:, 1, 1]], -1),
    )
