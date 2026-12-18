"""Compare a run's detections with the vehicle's logged detections (a noisy reference).

  uv run python scripts/compare_logged.py outputs/birmingham/<date-time>
  uv run python scripts/compare_logged.py <run folder> --score 0.4 --max-range 40

Per keyframe and class, our boxes with score >= --score and both systems' boxes within
--max-range of the ego (x-y) are matched by centre distance (app/eval/agreement.py) at 2 m and
at 4 m. Neither system is ground truth: "logged matched" is the share of logged boxes we also
found, "ours matched" the share of ours the logged system also has.
Matched pairs (4 m): signed range error (ours - logged, + = we place it farther), lateral
error, size ratios, heading difference (vehicles), speed difference. Written to
<run folder>/agreement.yaml and printed.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from bev_perception.app.datasets.birmingham import load_logged_boxes
from bev_perception.app.eval.agreement import greedy_match, heading_difference
from bev_perception.base.common.env import data_root
from bev_perception.base.config.loader import load_config

RANGES = ((0, 10), (10, 20), (20, 30), (30, 50))  # m
# direction of the logged object from the ego, deg (0 = ahead, + = left), folded left/right
SECTORS = {"front (0-35)": (0, 35), "front side (35-80)": (35, 80), "side (80-125)": (80, 125),
           "rear side (125-160)": (125, 160), "rear (160-180)": (160, 181)}  # fmt: skip
THRESHOLDS_M = (2.0, 4.0)

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("run_folder", type=Path)
parser.add_argument("--score", type=float, default=0.3)
parser.add_argument("--max-range", type=float, default=50.0)
args = parser.parse_args()

root = data_root() / load_config(["data.dataset=birmingham"]).dataset.path
counts = defaultdict(lambda: np.zeros(2 + 2 * len(THRESHOLDS_M), int))  # logged, ours, matched...
pairs = []  # (category, ours row, logged row)
for folder in sorted(p for p in args.run_folder.iterdir() if (p / "detections.csv").exists()):
    logged = load_logged_boxes(root / folder.name)
    ours = defaultdict(list)
    with open(folder / "detections.csv", newline="") as f:
        for row in csv.DictReader(f):
            ours[int(row["keyframe"])].append(
                {
                    k: (v if k in ("category", "detection_name") else float(v))
                    for k, v in row.items()
                }
            )
    for kf in ours:  # keyframes the run covered (all, or every n-th)
        for cat in ("vehicle", "pedestrian", "cyclist"):
            a = [
                b
                for b in ours[kf]
                if b["category"] == cat
                and b["score"] >= args.score
                and np.hypot(b["x"], b["y"]) <= args.max_range
            ]
            r = [
                b
                for b in logged.get(kf, [])
                if b["category"] == cat and np.hypot(b["x"], b["y"]) <= args.max_range
            ]
            a_xy = np.array([[b["x"], b["y"]] for b in a]).reshape(-1, 2)
            r_xy = np.array([[b["x"], b["y"]] for b in r]).reshape(-1, 2)
            scores = np.array([b["score"] for b in a])

            def bucket(xy):
                rng = np.hypot(*xy)
                return next((f"{lo}-{hi} m" for lo, hi in RANGES if lo <= rng < hi), None)

            for k, t in enumerate(THRESHOLDS_M):
                matched = greedy_match(a_xy, scores, r_xy, t)
                got_r = {j for _, j in matched}
                got_a = {i for i, _ in matched}
                for j, xy in enumerate(r_xy):
                    c = counts[(cat, bucket(xy))]
                    c[0] += k == 0
                    c[2 + 2 * k] += j in got_r
                for i, xy in enumerate(a_xy):
                    c = counts[(cat, bucket(xy))]
                    c[1] += k == 0
                    c[3 + 2 * k] += i in got_a
                if t == THRESHOLDS_M[-1]:
                    pairs += [(cat, a[i], r[j]) for i, j in matched]

agreement = {}
print(f"score >= {args.score}, range <= {args.max_range} m; share matched at "
      + " / ".join(f"{t:g} m" for t in THRESHOLDS_M))  # fmt: skip
print(f"{'class':11s}{'range':>9s}{'logged':>8s}{'ours':>7s}   logged matched     ours matched")
for cat in ("vehicle", "pedestrian", "cyclist"):
    for name in [f"{lo}-{hi} m" for lo, hi in RANGES] + ["all"]:
        keys = [k for k in counts if k[0] == cat and name in (k[1], "all")]
        if not keys:
            continue
        c = sum(counts[k] for k in keys)
        rec = [c[2 + 2 * k] / max(c[0], 1) for k in range(len(THRESHOLDS_M))]
        prec = [c[3 + 2 * k] / max(c[1], 1) for k in range(len(THRESHOLDS_M))]
        agreement[f"{cat} {name}"] = {"logged": int(c[0]), "ours": int(c[1]),
                                      "logged_matched": [round(float(x), 3) for x in rec],
                                      "ours_matched": [round(float(x), 3) for x in prec]}  # fmt: skip
        print(f"{cat:11s}{name:>9s}{c[0]:8d}{c[1]:7d}   "
              + " / ".join(f"{x:5.2f}" for x in rec) + "        "
              + " / ".join(f"{x:5.2f}" for x in prec))  # fmt: skip


def stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    return {"n": len(x), "median": round(float(np.median(x)), 3),
            "p25": round(float(np.percentile(x, 25)), 3), "p75": round(float(np.percentile(x, 75)), 3)}  # fmt: skip


def errors(selected):
    """Signed range error and lateral error of matched pairs, m."""
    out_r, out_l = [], []
    for _, a, r in selected:
        ra, rr = np.hypot(a["x"], a["y"]), np.hypot(r["x"], r["y"])
        out_r.append(ra - rr)
        ray = np.array([r["x"], r["y"]]) / rr
        out_l.append(float(ray[0] * (a["y"] - r["y"]) - ray[1] * (a["x"] - r["x"])))
    return out_r, out_l


print(
    f"\nmatched pairs within {THRESHOLDS_M[-1]:g} m: range error = ours - logged (m, + = ours farther)"
)
discrepancy = {}
for cat in ("vehicle", "pedestrian"):
    sel = [p for p in pairs if p[0] == cat]
    if not sel:
        continue
    d = {}
    for lo, hi in RANGES:
        s = [p for p in sel if lo <= np.hypot(p[2]["x"], p[2]["y"]) < hi]
        rng, lat = errors(s)
        d[f"range_error {lo}-{hi} m"] = stats(rng)
        d[f"lateral_error {lo}-{hi} m"] = stats(lat)
        if s:
            print(f"{cat:11s}{lo:>3d}-{hi:<3d} m  n={len(s):5d}  range err median {np.median(rng):+.2f} "
                  f"[{np.percentile(rng, 25):+.2f}, {np.percentile(rng, 75):+.2f}]   lateral |median| {np.median(np.abs(lat)):.2f}")  # fmt: skip
    for name, (lo, hi) in SECTORS.items():
        s = [p for p in sel if lo <= abs(np.degrees(np.arctan2(p[2]["y"], p[2]["x"]))) < hi]
        rng, _ = errors(s)
        rel = [e / np.hypot(p[2]["x"], p[2]["y"]) for e, p in zip(rng, s, strict=True)]
        d[f"relative_range_error {name}"] = stats(rel)
        if s:
            print(
                f"{cat:11s}{name:>20s}  n={len(s):5d}  relative range err median {np.median(rel):+.1%}"
            )
    for key, col in (("length", "length"), ("width", "width"), ("height", "height")):
        d[f"size_ratio {key}"] = stats([a[col] / r[col] for _, a, r in sel])
    if cat == "vehicle":
        dh = np.degrees(
            heading_difference(
                np.array([a["yaw"] for _, a, _ in sel]), np.array([r["yaw"] for _, _, r in sel])
            )
        )
        d["heading_difference_deg"] = stats(dh)
        d["heading_flips_over_150deg"] = round(float(np.mean(dh > 150)), 4)
    d["speed_difference"] = stats([a["speed"] - r["speed"] for _, a, r in sel])
    discrepancy[cat] = d
    sr = {k: d[f"size_ratio {k}"]["median"] for k in ("length", "width", "height")}
    print(f"{cat:11s} size ratio ours/logged (median) l {sr['length']:.2f} w {sr['width']:.2f} h {sr['height']:.2f}; "
          f"speed diff median {d['speed_difference']['median']:+.2f} m/s"
          + (f"; heading diff median {d['heading_difference_deg']['median']:.1f} deg, flips >150 deg {d['heading_flips_over_150deg']:.1%}" if cat == "vehicle" else ""))  # fmt: skip

out = {"score": args.score, "max_range_m": args.max_range, "thresholds_m": list(THRESHOLDS_M),
       "agreement": agreement, "discrepancy_on_matches": discrepancy}  # fmt: skip
(args.run_folder / "agreement.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
print(f"\n-> {args.run_folder / 'agreement.yaml'}")
