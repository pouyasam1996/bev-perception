"""BEV matching between two detectors."""

import numpy as np

from bev_perception.app.eval.agreement import greedy_match, heading_difference


def test_best_score_takes_the_nearest_box_first():
    ours = np.array([[0.0, 0], [0.5, 0]])
    ref = np.array([[0.4, 0], [3.0, 0]])
    # the second box scores higher: it takes ref 0 (0.1 m); the first finds ref 1 too far (3 m)
    assert greedy_match(ours, np.array([0.2, 0.9]), ref, 2.0) == [(1, 0)]
    assert greedy_match(ours, np.array([0.2, 0.9]), ref, 4.0) == [(1, 0), (0, 1)]


def test_empty_inputs():
    assert greedy_match(np.zeros((0, 2)), np.zeros(0), np.ones((3, 2)), 2.0) == []
    assert greedy_match(np.ones((3, 2)), np.ones(3), np.zeros((0, 2)), 2.0) == []


def test_heading_difference_wraps():
    assert np.allclose(
        heading_difference(np.radians([170.0, 10]), np.radians([-170.0, 350])),
        np.radians([20.0, 20]),
    )
