"""Compare the StreamPETR port with the official code on the reference dump, stage by stage.

  .venv-reference/bin/python scripts/reference/dump_reference.py   # once: official outputs
  uv run python scripts/compare_reference.py                        # this machine's device
  uv run python scripts/compare_reference.py --device cpu

Prints, per frame and stage, the largest absolute difference and the largest official value.
"""

import argparse

from bev_perception.base.common.device import get_device
from bev_perception.base.common.env import data_root
from bev_perception.base.config.loader import load_config
from bev_perception.detection.streampetr.checkpoint import load_checkpoint
from bev_perception.detection.streampetr.model import StreamPETR
from bev_perception.detection.streampetr.reference import compare

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--device", default=None, help="auto (default), cpu, mps or cuda")
args = parser.parse_args()

device = get_device(args.device)
config = load_config()
model = StreamPETR(config.detector).eval()
load_checkpoint(model, data_root() / config.detector.checkpoint)
model.to(device)
print(f"device {device}")
print(f"{'frame':>5}  {'stage':<24} {'max |port - official|':>22} {'max |official|':>15}")
for d in compare(model, data_root() / "reference" / "streampetr_reference.npz", device):
    print(f"{d.frame:>5}  {d.stage:<24} {d.max_abs:>22.3g} {d.max_ref:>15.3g}")
