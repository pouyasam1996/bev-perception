"""Score a nuScenes results file with the official nuscenes-devkit (reference environment):

  .venv-reference/bin/python scripts/reference/evaluate_nuscenes.py RESULTS_JSON [--set mini_val]

Writes metrics_summary.json next to RESULTS_JSON and prints mAP, NDS and per-class AP.
Python 3.8 syntax.
"""

import argparse
import json
import os
from pathlib import Path

from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.detection.evaluate import NuScenesEval

parser = argparse.ArgumentParser()
parser.add_argument("results")
parser.add_argument("--set", default="mini_val")
parser.add_argument("--version", default="v1.0-mini")
args = parser.parse_args()
root = (
    Path(os.environ.get("BEV_DATA_ROOT", Path(__file__).resolve().parents[2] / "data")) / "nuscenes"
)
results = Path(args.results).resolve()
nusc = NuScenes(version=args.version, dataroot=str(root), verbose=False)
evaluation = NuScenesEval(
    nusc,
    config=config_factory("detection_cvpr_2019"),
    result_path=str(results),
    eval_set=args.set,
    output_dir=str(results.parent),
    verbose=False,
)
evaluation.main(render_curves=False)
summary = json.loads((results.parent / "metrics_summary.json").read_text())
print("mAP {:.4f}  NDS {:.4f}".format(summary["mean_ap"], summary["nd_score"]))
for name, value in summary["tp_errors"].items():
    print(f"  {name:<16} {value:.4f}")
for name, ap in summary["mean_dist_aps"].items():
    print(f"  AP {name:<22} {ap:.4f}")
