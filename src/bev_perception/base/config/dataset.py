"""Facts about a dataset: yamls/datasets/<name>.yaml -> cfg.dataset. Never tuned."""

from dataclasses import dataclass


@dataclass
class DatasetConfig:
    name: str  # also the run folder's parent: <BEV_OUTPUT_ROOT>/<name>/<date-time>/
    loader: str  # which app/datasets/ module reads it
    path: str  # relative to BEV_DATA_ROOT
    held_out: bool  # true: never used for training or tuning (the Birmingham snippet)
