"""One StreamPETR memory carried through a sequence of frames: the per-frame step every run
script shares.

At each frame the memory left by the previous frame is moved into the current reference frame
with the ego motion T_ref(t)<-ref(t_prev) and aged by the elapsed time (memory.advance_memory);
at the first frame of a sequence, or after reset(), it starts empty (model.initial_memory).
Geometry is computed on the CPU in float64 and handed to the GPU as float32 once per frame.
"""

from dataclasses import dataclass

import numpy as np
import torch

from bev_perception.detection.streampetr.memory import StreamMemory, advance_memory
from bev_perception.detection.streampetr.model import StreamPETR


@dataclass(frozen=True)
class FrameDetections:
    """One frame's boxes on the CPU, in the model's reference frame, best score first."""

    boxes: np.ndarray  # (K, 9) float32: x y z_bottom (m), dx dy dz (m), yaw (rad), vx vy (m/s)
    scores: np.ndarray  # (K,) float32
    labels: np.ndarray  # (K,) int64, index into architecture.classes


class Stream:
    """Runs `model` on consecutive frames of one sequence, keeping its memory between them.

    Not thread-safe: one Stream belongs to one thread. Call under torch.no_grad()."""

    def __init__(self, model: StreamPETR, device: torch.device):
        self.model, self.device = model, device
        self.memory_len = model.config.architecture.memory_len
        self.reset()

    def reset(self) -> None:
        """Forget the past: the next frame starts a new sequence (new scene or snippet)."""
        self._memory: StreamMemory | None = None
        self._last: tuple[float, np.ndarray] | None = None  # (time s, T_world<-ref)

    def __call__(
        self,
        images: torch.Tensor,
        image_to_ref: np.ndarray,
        focal_px: np.ndarray,
        timestamp_s: float,
        reference_to_world: np.ndarray,
    ) -> FrameDetections:
        """Goal: the frame's detections; the memory moves on to this frame.

        Inputs: images (N, 3, H, W) normalized, on the device (preprocess.prepare_images);
        image_to_ref (N, 4, 4) and focal_px (N, 2) from preprocess.camera_inputs, float64;
        timestamp_s, the frame time; reference_to_world (4, 4) T_world<-ref at that time.
        Timestamps must increase within a sequence."""
        if self._last is None:
            memory = self.model.initial_memory(batch=1)
        else:
            last_time, last_pose = self._last
            motion = np.linalg.inv(reference_to_world) @ last_pose  # T_ref(t)<-ref(t_prev)
            memory = advance_memory(
                memory=self._memory,
                current_from_previous=self._tensor(motion),
                elapsed_s=torch.tensor([timestamp_s - last_time], device=self.device),
                length=self.memory_len,
            )
        output = self.model(
            images=images[None],
            image_from_ref_inv=self._tensor(image_to_ref),
            focal_px=self._tensor(focal_px),
            memory=memory,
        )
        self._memory, self._last = output.memory, (timestamp_s, reference_to_world)
        det = self.model.detections(output)[0]
        return FrameDetections(
            boxes=det.boxes.cpu().numpy(),
            scores=det.scores.cpu().numpy(),
            labels=det.labels.cpu().numpy(),
        )

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        """float64 numpy -> float32 tensor on the device, with a batch axis of 1."""
        return torch.from_numpy(array.astype(np.float32))[None].to(self.device)
