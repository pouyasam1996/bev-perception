"""One output folder per run, so runs never overwrite each other and can be compared.

<BEV_OUTPUT_ROOT>/<dataset>/<date-time>/
    config.yaml   the merged settings this run used (load it with config_from_dict)
    run.yaml      how it was started: command, overrides, git commit, paths
"""

import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml

from bev_perception.base.common.env import data_root, output_root
from bev_perception.base.config.run import RunConfig


def git_commit() -> str:
    """Short commit hash, with '+changes' if there are uncommitted edits; 'unknown' outside git."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit.strip() + ("+changes" if dirty else "")


def start_run(cfg: RunConfig, overrides=()) -> Path:
    """Create the run folder and save the settings into it. Returns the folder."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder = output_root() / cfg.dataset.name / stamp
    candidate, k = folder, 1
    while candidate.exists():  # two runs in the same second
        candidate, k = folder.with_name(f"{folder.name}_{k}"), k + 1
    candidate.mkdir(parents=True)

    with open(candidate / "config.yaml", "w") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)
    info = {
        "command": " ".join(sys.argv),
        "overrides": list(overrides),
        "git_commit": git_commit(),
        "data": str(data_root() / cfg.dataset.path),
        "started": stamp,
    }
    with open(candidate / "run.yaml", "w") as f:
        yaml.safe_dump(info, f, sort_keys=False)
    return candidate
