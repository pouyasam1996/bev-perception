"""StreamPETR's memory: the best queries of past frames, carried from frame to frame.

The official head keeps the memory in module attributes, in the world frame, with absolute
timestamps in float64 (pre_update_memory / post_update_memory). Here it is an explicit record,
always in the CURRENT reference frame, with each entry's AGE in seconds:

  official, at frame t (after pre_update)       here
  memory_reference_point  = T_t<-world p_world  reference_point = T_t<-prev p_prev
  memory_timestamp        = t - t_stored        age_s += t - t_prev
  memory_egopose          = T_t<-world T_world<-stored = T_t<-stored

Same quantities, so the network sees the same inputs; but no absolute time (1.5e9 s needs
float64, which Apple GPUs lack) and no round trip through world coordinates (~1000 m, where
float32 keeps ~0.1 mm). T_t<-prev is computed once per frame in float64 on the CPU.

A record is never changed after it is made: every function returns a new one.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StreamMemory:
    embedding: torch.Tensor  # (B, L, C) decoder output of each stored query
    reference_point: torch.Tensor  # (B, L, 3) m, its box centre in the current reference frame
    age_s: torch.Tensor  # (B, L, 1) s since it was stored
    egopose: torch.Tensor  # (B, L, 4, 4) T_current<-stored (identity for this frame's)
    velocity: torch.Tensor  # (B, L, 2) m/s, its predicted (vx, vy), in the frame it was stored

    @property
    def length(self) -> int:
        return self.embedding.shape[1]


def reset_memory(
    batch: int, length: int, embed_dims: int, pseudo_points: torch.Tensor
) -> StreamMemory:
    """Goal: the memory at the first frame of a sequence (official: zeros, then prev_exists=0).

    Inputs: batch size; length (memory_len); embed_dims; pseudo_points (P, 3) m, learned
    starting points that fill the first P entries (P = num_propagated). Output: entries are 0,
    except reference_point[:, :P] = pseudo_points and egopose[:, :P] = identity. The other
    entries' egopose stays 0, as in the official code."""
    device = pseudo_points.device
    count = pseudo_points.shape[0]
    reference_point = torch.zeros(batch, length, 3, device=device)
    reference_point[:, :count] = pseudo_points
    egopose = torch.zeros(batch, length, 4, 4, device=device)
    egopose[:, :count] = torch.eye(4, device=device)
    return StreamMemory(
        embedding=torch.zeros(batch, length, embed_dims, device=device),
        reference_point=reference_point,
        age_s=torch.zeros(batch, length, 1, device=device),
        egopose=egopose,
        velocity=torch.zeros(batch, length, 2, device=device),
    )


def advance_memory(
    memory: StreamMemory, current_from_previous: torch.Tensor, elapsed_s: torch.Tensor, length: int
) -> StreamMemory:
    """Goal: carry the memory from the previous frame into the current one.

    Inputs: memory as left by the previous frame; current_from_previous (B, 4, 4) float32,
    T_current<-previous of the reference frame (ego motion); elapsed_s (B,) float32, time
    between the frames; length, entries to keep (memory_len, the newest first).
    Output: memory with points and poses moved into the current frame, ages increased."""
    keep = slice(0, length)
    rotation, translation = (
        current_from_previous[:, None, :3, :3],
        current_from_previous[:, None, :3, 3],
    )
    points = memory.reference_point[:, keep]
    moved = (rotation @ points[..., None])[..., 0] + translation
    return StreamMemory(
        embedding=memory.embedding[:, keep],
        reference_point=moved,
        age_s=memory.age_s[:, keep] + elapsed_s[:, None, None],
        egopose=current_from_previous[:, None] @ memory.egopose[:, keep],
        velocity=memory.velocity[:, keep],
    )


def push_memory(
    memory: StreamMemory,
    embedding: torch.Tensor,
    centers: torch.Tensor,
    velocity: torch.Tensor,
    scores: torch.Tensor,
    count: int,
) -> StreamMemory:
    """Goal: put this frame's `count` best queries in front of the memory.

    Inputs: memory used this frame (B, L, ...); embedding (B, Q, C), centers (B, Q, 3) m and
    velocity (B, Q, 2) of every query; scores (B, Q), each query's best class probability.
    Output: memory of length count + L, new entries first with age 0 and identity egopose."""
    _, index = torch.topk(scores, count, dim=1)

    def take(x):
        return torch.gather(
            x, 1, index.view(*index.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])
        )

    batch = scores.shape[0]
    eye = torch.eye(4, device=scores.device).expand(batch, count, 4, 4)
    return StreamMemory(
        embedding=torch.cat([take(embedding), memory.embedding], dim=1),
        reference_point=torch.cat([take(centers), memory.reference_point], dim=1),
        age_s=torch.cat([scores.new_zeros(batch, count, 1), memory.age_s], dim=1),
        egopose=torch.cat([eye, memory.egopose], dim=1),
        velocity=torch.cat([take(velocity), memory.velocity], dim=1),
    )
