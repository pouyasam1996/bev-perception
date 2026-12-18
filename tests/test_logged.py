"""Comparison with the vehicle's logged detections, on a hand-built keyframe."""

import pytest

from bev_perception.app.eval.logged import (
    agreement_table,
    discrepancies,
    match_snippets,
    position_errors,
)


def box(x, y, category="vehicle", score=None, yaw=0.0, speed=0.0, size=(4.5, 1.8, 1.5)):
    b = {"category": category, "x": x, "y": y, "yaw": yaw, "speed": speed,
         "length": size[0], "width": size[1], "height": size[2]}  # fmt: skip
    if score is not None:
        b["score"] = score
    return b


def test_counts_by_class_range_and_threshold():
    logged = {7: [box(5.0, 0.0), box(15.0, 0.0), box(25.0, 0.0), box(5.0, 2.0, "pedestrian")]}
    ours = {
        7: [
            box(5.5, 0.0, score=0.9),  # 0.5 m from a logged car: matched at 2 m and 4 m
            box(18.0, 0.0, score=0.8),  # 3 m off: matched at 4 m only
            box(40.0, 0.0, score=0.95),  # nothing logged near it
            box(25.0, 0.0, score=0.2),  # below the score cut: ignored
            box(60.0, 0.0, score=0.9),  # beyond max range: ignored
        ]
    }
    counts, pairs = match_snippets([(ours, logged)], score=0.4, max_range_m=50.0)
    table = agreement_table(counts)
    assert table["vehicle all"] == {"logged": 3, "ours": 3, "logged_matched": [0.333, 0.667],
                                    "ours_matched": [0.333, 0.667]}  # fmt: skip
    assert table["vehicle 0-10 m"]["logged_matched"] == [1.0, 1.0]
    assert table["vehicle 20-30 m"] == {"logged": 1, "ours": 0, "logged_matched": [0.0, 0.0],
                                        "ours_matched": [0.0, 0.0]}  # fmt: skip
    assert table["pedestrian all"]["logged"] == 1 and table["pedestrian all"]["ours"] == 0
    assert len(pairs) == 2  # at the largest threshold, 4 m


def test_keyframes_without_our_rows_are_not_compared():
    counts, _ = match_snippets([({}, {3: [box(5.0, 0.0)]})], score=0.4, max_range_m=50.0)
    assert agreement_table(counts) == {}


def test_position_error_signs():
    # ours 1 m farther along the ray and 0.5 m to its left
    rng, lat = position_errors([("vehicle", box(11.0, 0.5), box(10.0, 0.0))])
    assert rng[0] == pytest.approx((11.0**2 + 0.25) ** 0.5 - 10.0)
    assert lat[0] == pytest.approx(0.5)


def test_heading_flips_and_size_ratio():
    pairs = [
        ("vehicle", box(10.0, 0.0, yaw=3.1, size=(5.0, 2.0, 1.5)), box(10.0, 0.0, yaw=0.0)),
        ("vehicle", box(12.0, 0.0, yaw=0.1, size=(5.0, 2.0, 1.5)), box(12.0, 0.0, yaw=0.0)),
    ]
    d = discrepancies(pairs, "vehicle")
    assert d["heading_flips_over_150deg"] == 0.5
    assert d["size_ratio length"]["median"] == pytest.approx(5.0 / 4.5, abs=1e-3)
    assert discrepancies(pairs, "pedestrian") is None
