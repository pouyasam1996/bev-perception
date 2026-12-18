"""Agreement between two detectors in the bird's-eye view, neither taken as ground truth.

Matching as nuScenes does (detection/algo.py accumulate): one frame and one class at a time,
our boxes in descending score each take the nearest unmatched reference box whose centre is
within max_dist_m in x-y. Greedy, O(N M) per frame.
"""

import numpy as np


def greedy_match(
    ours_xy: np.ndarray, ours_score: np.ndarray, ref_xy: np.ndarray, max_dist_m: float
) -> list[tuple[int, int]]:
    """Goal: (our index, reference index) pairs.

    Inputs: ours_xy (N, 2) m, ours_score (N,), ref_xy (M, 2) m, same frame and class.
    Each box is in at most one pair; distances are x-y centre distances."""
    if len(ours_xy) == 0 or len(ref_xy) == 0:
        return []
    dist = np.linalg.norm(ours_xy[:, None] - ref_xy[None], axis=-1)  # (N, M)
    taken = np.zeros(len(ref_xy), bool)
    pairs = []
    for i in np.argsort(-ours_score, kind="stable"):
        d = np.where(taken, np.inf, dist[i])
        j = int(np.argmin(d))
        if d[j] <= max_dist_m:
            taken[j] = True
            pairs.append((int(i), j))
    return pairs


def heading_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| wrapped to [0, pi], rad."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
