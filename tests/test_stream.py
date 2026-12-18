"""Stream: the memory carried from frame to frame, with a stand-in model (no checkpoint)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bev_perception.base.common.rotation import pose
from bev_perception.detection.streampetr.decode import Detections
from bev_perception.detection.streampetr.memory import reset_memory
from bev_perception.detection.streampetr.stream import Stream


class FakeModel:
    """Records the memory and camera inputs of each call; returns its memory unchanged."""

    config = SimpleNamespace(architecture=SimpleNamespace(memory_len=6))

    def __init__(self):
        self.calls = []

    def initial_memory(self, batch):
        return reset_memory(batch, length=6, embed_dims=4, pseudo_points=torch.ones(2, 3))

    def __call__(self, images, image_from_ref_inv, focal_px, memory):
        self.calls.append(
            SimpleNamespace(images=images, matrices=image_from_ref_inv, memory=memory)
        )
        return SimpleNamespace(memory=memory)

    def detections(self, output):
        boxes = torch.zeros(1, 9)
        return [Detections(boxes, torch.tensor([0.5]), torch.tensor([3]))]


def run(stream, t, reference_to_world):
    return stream(torch.zeros(6, 3, 4, 4), np.eye(4)[None].repeat(6, 0), np.ones((6, 2)), t,
                  reference_to_world)  # fmt: skip


def test_memory_moves_with_the_ego_and_ages_between_frames():
    model = FakeModel()
    stream = Stream(model, torch.device("cpu"))
    run(stream, 10.0, np.eye(4))
    # the reference frame moved 2 m forward along its x: memory points are 2 m further back
    out = run(stream, 10.25, pose(np.eye(3), [2.0, 0.0, 0.0]))
    first, second = model.calls[0].memory, model.calls[1].memory
    assert torch.equal(
        second.reference_point[0, :2], first.reference_point[0, :2] - torch.tensor([2.0, 0, 0])
    )
    assert torch.allclose(second.age_s, first.age_s + 0.25)
    assert model.calls[1].images.shape == (1, 6, 3, 4, 4)  # batch axis added
    assert model.calls[1].matrices.dtype == torch.float32
    assert out.boxes.shape == (1, 9) and out.scores.dtype == np.float32 and out.labels[0] == 3


def test_reset_starts_a_new_sequence():
    model = FakeModel()
    stream = Stream(model, torch.device("cpu"))
    run(stream, 10.0, np.eye(4))
    stream.reset()
    run(stream, 99.0, pose(np.eye(3), [500.0, 0.0, 0.0]))  # another scene: no motion, no age
    assert torch.equal(model.calls[1].memory.reference_point, model.calls[0].memory.reference_point)
    assert not model.calls[1].memory.age_s.any()


@pytest.mark.parametrize("streams", [1, 5])
def test_streams_dealt_in_turn_each_see_their_own_frames(streams):
    model = FakeModel()
    pool = [Stream(model, torch.device("cpu")) for _ in range(streams)]
    for n in range(10):
        run(pool[n % streams], 0.1 * n, np.eye(4))
    ages = [float(call.memory.age_s.max()) for call in model.calls]
    # frame n is the (n // streams)-th frame of its stream, which advances 0.1 * streams s
    assert ages == pytest.approx([0.1 * streams * (n // streams) for n in range(10)])
