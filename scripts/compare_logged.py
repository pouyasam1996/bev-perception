"""Compare a finished run's detections with the vehicle's logged detections (a noisy
reference) again, e.g. at another score cut. scripts/run_snippet.py already does this once.

  uv run python scripts/compare_logged.py outputs/birmingham/<date-time>
  uv run python scripts/compare_logged.py <run folder> --score 0.3 --max-range 40

Matching and the reported numbers: app/eval/logged.py. Writes <run folder>/agreement.yaml.
"""

import argparse
from pathlib import Path

import yaml

from bev_perception.app.eval.logged import compare_run, report
from bev_perception.base.common.env import data_root
from bev_perception.base.config.loader import load_config


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("--score", type=float, default=0.4, help="our boxes below are ignored")
    parser.add_argument("--max-range", type=float, default=50.0, help="m, from the ego")
    args = parser.parse_args()

    data = data_root() / load_config(["data.dataset=birmingham"]).dataset.path
    result = compare_run(args.run_folder, data, args.score, args.max_range)
    (args.run_folder / "agreement.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
    print(report(result))
    print(f"\n-> {args.run_folder / 'agreement.yaml'}")


if __name__ == "__main__":
    main()
