"""Result videos: box geometry, projection, what gets drawn, and the mp4 writer."""

import shutil

import numpy as np
import pytest
from PIL import Image, ImageFont

from bev_perception.app.viz.render import box_corners, draw_bev, project_edge
from bev_perception.app.viz.video import write_video
from bev_perception.base.config.loader import load_config

HALF = np.sqrt(0.5)
# a car 20 m along x, 10 m along y, heading +90 deg (along y); nuScenes size is (w, l, h)
CAR = {"translation": [20.0, 10.0, 1.0], "size": [2.0, 4.0, 1.5], "rotation": [HALF, 0, 0, HALF]}
K = np.array([[500.0, 0, 320], [0, 500, 180], [0, 0, 1]])


def test_box_corners_front_face_is_along_the_heading():
    corners = box_corners(CAR)
    assert np.allclose(corners.mean(0), CAR["translation"])
    assert np.allclose(corners[:4].mean(0), [20, 12, 1])  # half the length ahead, along +y
    assert np.allclose(np.ptp(corners, axis=0), [2, 4, 1.5])


def test_project_edge():
    # 1 m right at 10 m depth: 320 + 500 * 1 / 10
    a, b = project_edge(np.array([0, 0, 10.0]), np.array([1.0, 0, 10]), K)
    assert np.allclose(a, [320, 180]) and np.allclose(b, [370, 180])
    assert project_edge(np.array([0, 0, -5.0]), np.array([1.0, 0, -1]), K) is None


def test_project_edge_cuts_the_part_behind_the_camera():
    front, behind = np.array([1.0, 0, 10]), np.array([1.0, 0, -10])
    for line in (project_edge(front, behind, K), project_edge(behind, front, K)[::-1]):
        assert np.allclose(line[0], [370, 180])
        assert np.allclose(line[1], [320 + 500 * 1 / 0.1, 180])  # cut at 0.1 m, still right


def test_bev_is_forward_up_and_left_on_the_left():
    ahead_left = {**CAR, "translation": [30.0, 20.0, 1.0]}
    font = ImageFont.load_default(11)
    red = (255, 0, 0)
    image = draw_bev(np.eye(4), [(ahead_left, red, 2)], side=400, range_m=50.0, font=font)
    rows, columns = np.nonzero((np.asarray(image) == red).all(-1))
    # 4 px per m: 20 m left of and 30 m above the middle
    assert abs(columns.mean() - (200 - 20 * 4)) < 5 and abs(rows.mean() - (200 - 30 * 4)) < 5


@pytest.mark.parametrize("bad", ["video.score_threshold=1.5", "video.fps=0"])
def test_video_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        load_config([bad])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_write_video(tmp_path):
    path = tmp_path / "a.mp4"
    write_video(path, (Image.new("RGB", (64, 48), (i * 20, 0, 0)) for i in range(5)), fps=2)
    assert path.read_bytes()[4:8] == b"ftyp"  # an mp4 file
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        write_video(tmp_path / "missing" / "a.mp4", [Image.new("RGB", (64, 48))], fps=2)
