"""All settings of a run: YAML files -> one checked RunConfig (run.py).

  yamls/main.yaml             data       run.py (which dataset)
  yamls/pipeline.yaml         pipeline   pipeline.py
  yamls/detector.yaml         detector   detector.py
  yamls/video.yaml            video      video.py
  yamls/datasets/<name>.yaml  dataset    dataset.py (facts, never tuned)

Section name = YAML file name, so `cfg.pipeline.gpu_queue_size` is `gpu_queue_size:` in
yamls/pipeline.yaml. Single values can be changed from the command line:
    --set data.dataset=birmingham pipeline.gpu_queue_size=1

Everything is checked at the start of a run: an unknown key (a typo like `datset`), a missing
key or a wrong type is an error, never silently ignored. An int where a float is expected is
fine (`stop_poll_s: 1`).

Adding a setting: the field in its base/config/<section>.py AND the value in its YAML file.
Adding a section: base/config/<name>.py, yamls/<name>.yaml, a field of RunConfig, and its name
in SECTIONS.
"""

import argparse
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

import yaml

from bev_perception.base.config.run import RunConfig

# src/bev_perception/base/config/loader.py -> repository root
CONFIG_DIR = Path(__file__).resolve().parents[4] / "yamls"
# sections with their own file, yamls/<name>.yaml
SECTIONS = ("pipeline", "detector", "video")


def load_config(overrides: list[str] | None = None) -> RunConfig:
    """The YAML files + command-line overrides + the chosen dataset's facts, checked."""
    raw = read_yaml(CONFIG_DIR / "main.yaml")
    for section in SECTIONS:
        if section in raw:
            raise KeyError(f"main.yaml must not hold {section!r}: it lives in {section}.yaml")
        raw[section] = read_yaml(CONFIG_DIR / f"{section}.yaml")
    raw = merge(raw, parse_overrides(overrides or []))
    raw["dataset"] = read_yaml(CONFIG_DIR / "datasets" / f"{raw['data']['dataset']}.yaml")
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> RunConfig:
    """A RunConfig from a plain dict, e.g. a run folder's saved config.yaml."""
    return build(RunConfig, raw)


def config_from_args(description: str | None = None) -> tuple[RunConfig, list[str]]:
    """Parse the command line (--set KEY=VALUE ...); returns the config and the overrides."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--set",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="override single settings, e.g. --set data.dataset=birmingham pipeline.gpu_queue_size=1",
    )
    overrides = parser.parse_args().set
    return load_config(overrides), overrides


def read_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def parse_overrides(items: list[str]) -> dict:
    """["data.dataset=birmingham"] -> {"data": {"dataset": "birmingham"}}.

    Values are read as YAML, so 500 is an int, 0.5 a float, true a bool, null None.
    """
    out: dict = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        *parents, last = key.strip().split(".")
        node = out
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    return out


def merge(base: dict, update: dict, where: str = "") -> dict:
    """Copy of `base` with values from `update`. Keys that `base` doesn't have are an error."""
    out = dict(base)
    for key, value in update.items():
        name = f"{where}{key}"
        if key not in base:
            raise KeyError(f"unknown setting {name!r} (not in yamls/; typo?)")
        if isinstance(base[key], dict) and isinstance(value, dict):
            out[key] = merge(base[key], value, f"{name}.")
        elif isinstance(base[key], dict) or isinstance(value, dict):
            raise TypeError(f"{name!r}: cannot replace a section with a value, or the reverse")
        else:
            out[key] = value
    return out


# ----------------------------------------------------------------- dict <-> dataclasses


def build(cls, raw: dict, where: str = ""):
    """An instance of the dataclass `cls` from a plain dict, every field checked."""
    if not isinstance(raw, dict):
        raise TypeError(f"{where or 'config'}: expected a section, got {raw!r}")
    hints = get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    missing = [n for n in names if n not in raw]
    unknown = [k for k in raw if k not in names]
    if missing or unknown:
        raise KeyError(f"{where or 'config'}: missing {missing}, unknown {unknown}")
    return cls(**{n: _coerce(raw[n], hints[n], f"{where}{n}") for n in names})


def _coerce(value, typ, where: str):
    """Check `value` against the type `typ` (int -> float allowed). Returns the value."""
    if is_dataclass(typ):
        return build(typ, value, f"{where}.")
    options = get_args(typ)
    if type(None) in options:  # X | None
        if value is None:
            return None
        typ = next(t for t in options if t is not type(None))
    if get_origin(typ) is list:
        if not isinstance(value, list):
            raise TypeError(f"{where}: expected a list, got {value!r}")
        (item,) = get_args(typ)
        return [_coerce(v, item, f"{where}[{i}]") for i, v in enumerate(value)]
    if typ is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if typ is float and isinstance(value, str):  # PyYAML reads 1e-6 (no dot) as text
        try:
            return float(value)
        except ValueError:
            raise TypeError(f"{where}: expected float, got {value!r}") from None
    if not isinstance(value, typ) or (typ is not bool and isinstance(value, bool)):
        raise TypeError(f"{where}: expected {typ.__name__}, got {value!r}")
    return value
