"""Settings: main.yaml plus one YAML file per section, overrides checked."""

import pytest

from bev_perception.base.config.loader import CONFIG_DIR, SECTIONS, load_config, read_yaml
from bev_perception.base.config.pipeline import PipelineConfig
from bev_perception.base.config.run import RunConfig


def test_each_section_comes_from_its_own_file():
    load_config()
    for section in SECTIONS:
        assert (CONFIG_DIR / f"{section}.yaml").exists()
        assert section not in read_yaml(CONFIG_DIR / "main.yaml")
    assert set(SECTIONS) | {"data", "dataset"} == set(RunConfig.__dataclass_fields__)


def test_overrides_reach_any_section():
    config = load_config(["pipeline.gpu_queue_size=1", "pipeline.stop_poll_s=1"])
    assert config.pipeline.gpu_queue_size == 1
    assert config.pipeline.stop_poll_s == 1.0 and isinstance(config.pipeline.stop_poll_s, float)


@pytest.mark.parametrize(
    "bad", ["pipeline.gpu_queue_sise=1", "pipeline=3", "pipeline.stop_poll_s=fast"]
)
def test_bad_overrides_fail(bad):
    with pytest.raises((KeyError, TypeError)):
        load_config([bad])


@pytest.mark.parametrize("bad", [{"stop_poll_s": 0.0}, {"gpu_queue_size": 0}])
def test_pipeline_config_rejects_bad_values(bad):
    values = dict(stop_poll_s=0.1, frame_queue_size=4, gpu_queue_size=2)
    with pytest.raises(ValueError):
        PipelineConfig(**{**values, **bad})


def test_dataset_facts_follow_the_choice():
    dataset = load_config(["data.dataset=nuscenes_mini"]).dataset
    assert dataset.name == "nuscenes_mini" and not dataset.held_out
