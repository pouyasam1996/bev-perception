"""StreamPETR port: memory contracts, shapes, and equality with the official code.

The reference test needs data/checkpoints/<checkpoint> and data/reference/streampetr_reference.npz
(scripts/reference/dump_reference.py); it is skipped when they are missing (as in CI).
"""

import pytest
import torch

from bev_perception.base.common.device import get_device
from bev_perception.base.common.env import data_root
from bev_perception.base.config.loader import load_config
from bev_perception.detection.streampetr.head import depth_samples
from bev_perception.detection.streampetr.memory import advance_memory, push_memory, reset_memory
from bev_perception.detection.streampetr.model import StreamPETR

CONFIG = load_config().detector
REFERENCE = data_root() / "reference" / "streampetr_reference.npz"
CHECKPOINT = data_root() / CONFIG.checkpoint


def test_depth_samples_match_the_checkpoint():
    depths = depth_samples(CONFIG.architecture)
    assert depths.shape == (64,)
    assert depths[0].item() == pytest.approx(1.0) and depths[-1].item() == pytest.approx(
        59.3477, abs=1e-3
    )


def test_reset_memory_has_pseudo_points_first():
    pseudo = torch.rand(4, 3)
    memory = reset_memory(batch=2, length=10, embed_dims=8, pseudo_points=pseudo)
    assert torch.equal(memory.reference_point[1, :4], pseudo)
    assert torch.equal(memory.egopose[0, :4], torch.eye(4).expand(4, 4, 4))
    assert not memory.egopose[:, 4:].any()  # official: zero poses past the pseudo points
    assert not memory.embedding.any() and not memory.age_s.any()


def test_advance_moves_points_with_the_ego_and_ages_them():
    memory = reset_memory(
        batch=1, length=6, embed_dims=8, pseudo_points=torch.tensor([[10.0, 0.0, 0.0]])
    )
    # the car drove 2 m forward: a point 10 m ahead is now 8 m ahead
    current_from_previous = torch.eye(4)[None].clone()
    current_from_previous[0, 0, 3] = -2.0
    moved = advance_memory(
        memory=memory,
        current_from_previous=current_from_previous,
        elapsed_s=torch.tensor([0.5]),
        length=4,
    )
    assert moved.length == 4
    assert torch.allclose(moved.reference_point[0, 0], torch.tensor([8.0, 0.0, 0.0]))
    assert torch.allclose(moved.age_s, torch.full((1, 4, 1), 0.5))
    assert torch.equal(moved.egopose[0, 0], current_from_previous[0])
    assert memory.reference_point[0, 0, 0] == 10.0  # the input record is unchanged


def test_push_puts_the_best_queries_first():
    memory = reset_memory(batch=1, length=3, embed_dims=2, pseudo_points=torch.zeros(1, 3))
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.7]])
    centers = torch.arange(12.0).view(1, 4, 3)
    pushed = push_memory(
        memory=memory,
        embedding=torch.arange(8.0).view(1, 4, 2),
        centers=centers,
        velocity=torch.zeros(1, 4, 2),
        scores=scores,
        count=2,
    )
    assert pushed.length == 5
    assert torch.equal(pushed.reference_point[0, :2], centers[0, [1, 3]])  # scores 0.9, 0.7
    assert not pushed.age_s[0, :2].any()


def test_forward_shapes_with_random_weights():
    model = StreamPETR(CONFIG).eval()
    cameras, height, width = 2, 64, 176  # small image: 4 x 11 feature cells
    image_from_ref_inv = torch.linalg.inv(torch.eye(4) + 0.01 * torch.rand(cameras, 4, 4))[None]
    with torch.no_grad():
        out = model(
            images=torch.randn(1, cameras, 3, height, width),
            image_from_ref_inv=image_from_ref_inv,
            focal_px=torch.full((1, cameras, 2), 500.0),
            memory=model.initial_memory(batch=1),
        )
    queries = CONFIG.architecture.num_query + CONFIG.architecture.num_propagated
    assert out.cls_logits.shape == (1, queries, 10) and out.boxes.shape == (1, queries, 10)
    assert out.memory.length == CONFIG.architecture.memory_len + CONFIG.architecture.topk_proposals
    det = model.detections(out)[0]
    assert det.boxes.shape[1] == 9 and len(det.scores) <= CONFIG.decode.max_boxes


# Largest |port - official| allowed per stage. Measured on an M3 (CPU and MPS), the largest
# differences were 9e-4 (neck, values up to ~480), 2e-4 (logits), 4e-3 (decoded boxes: yaw
# and velocity of low-score boxes), 3e-4 m (memory points), 3e-5 (memory poses: the official
# code goes through world coordinates in float32). Limits are ~3-5x those: float32 sums in a
# different order, not a different computation.
TOLERANCE = {
    "neck features": 3e-3,
    "class logits": 1e-3,
    "box centres (m)": 3e-3,
    "box other values": 2e-3,
    "decoded scores": 5e-5,
    "decoded labels": 0.0,
    "decoded boxes": 2e-2,
    "memory embedding": 1e-3,
    "memory reference_point": 2e-3,
    "memory age_s": 1e-5,
    "memory egopose": 2e-4,
    "memory velocity": 2e-3,
}
DEVICES = sorted({"cpu", get_device().type})


@pytest.mark.slow
@pytest.mark.skipif(not (REFERENCE.exists() and CHECKPOINT.exists()), reason="no reference dump")
@pytest.mark.parametrize("device", DEVICES)
def test_port_matches_official_streampetr(device):
    from bev_perception.detection.streampetr.checkpoint import load_checkpoint
    from bev_perception.detection.streampetr.reference import compare

    model = StreamPETR(CONFIG).eval()
    load_checkpoint(model, CHECKPOINT)
    diffs = compare(model.to(device), REFERENCE, torch.device(device))
    failures = [
        f"frame {d.frame} {d.stage}: {d.max_abs:.3g} > {TOLERANCE[d.stage]:.3g}"
        for d in diffs
        if d.stage in TOLERANCE and d.max_abs > TOLERANCE[d.stage]
    ]
    assert not failures, "\n".join(failures)
    assert {d.stage for d in diffs} - {"rank swaps (near-ties)"} == set(TOLERANCE)
