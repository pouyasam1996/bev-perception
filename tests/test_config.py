"""Settings: main.yaml plus one YAML file per section, overrides checked."""

import pytest

from bev_perception.base.config.loader import CONFIG_DIR, SECTIONS, load_config, read_yaml
from bev_perception.base.config.run import RunConfig
from bev_perception.base.config.video import VideoConfig


def test_each_section_comes_from_its_own_file():
    load_config()
    for section in SECTIONS:
        assert (CONFIG_DIR / f"{section}.yaml").exists()
        assert section not in read_yaml(CONFIG_DIR / "main.yaml")
    assert set(SECTIONS) | {"data", "dataset"} == set(RunConfig.__dataclass_fields__)


def test_overrides_reach_any_section():
    config = load_config(["video.fps=5", "video.bev_range_m=30"])
    assert config.video.fps == 5
    assert config.video.bev_range_m == 30.0 and isinstance(config.video.bev_range_m, float)


@pytest.mark.parametrize("bad", ["video.fsp=5", "video=3", "video.bev_range_m=far"])
def test_bad_overrides_fail(bad):
    with pytest.raises((KeyError, TypeError)):
        load_config([bad])


@pytest.mark.parametrize("bad", [{"score_threshold": 1.5}, {"fps": 0}, {"bev_range_m": 0.0}])
def test_video_config_rejects_bad_values(bad):
    values = dict(
        score_threshold=0.25, ground_truth=True, fps=2, camera_width=640, bev_range_m=50.0
    )
    with pytest.raises(ValueError):
        VideoConfig(**{**values, **bad})


def test_dataset_facts_follow_the_choice():
    dataset = load_config(["data.dataset=nuscenes_mini"]).dataset
    assert dataset.name == "nuscenes_mini" and not dataset.held_out
