"""The vehicle-specific helpers that need no data files."""

import numpy as np

from bev_perception.app.datasets.birmingham import still_bottom_rows


def test_still_bottom_rows_finds_the_part_of_the_car_in_view():
    # 12 frames of changing scene above a still "dashboard" whose edge slopes from row 40 to 30
    rng = np.random.default_rng(0)
    n, h, w = 12, 60, 50
    frames = rng.integers(0, 256, (n, h, w, 3), dtype=np.uint8)
    edge = np.round(40 - 10 * np.arange(w) / (w - 1)).astype(int)
    still = np.arange(h)[:, None] >= edge[None, :]
    frames[:, still] = 20
    rows = still_bottom_rows(frames, blur_px=3, smooth_cols=5, margin_px=0)
    # the 3 px blur spreads the scene's variance into the still region: one row below the edge,
    # two where the edge steps and the scene is also beside the pixel
    assert np.all((rows >= edge) & (rows <= edge + 2)), rows - edge
    # the margin moves the edge up, so the whole dashboard is covered
    margin = still_bottom_rows(frames, blur_px=3, smooth_cols=5, margin_px=4)
    np.testing.assert_array_equal(margin, rows - 4)
    # a fully changing image has no still bottom run
    top = still_bottom_rows(frames[:, :20], blur_px=3, smooth_cols=5, margin_px=0)
    assert np.all(top == 20)
