"""Our detections against the vehicle's logged detections (boxes.csv), a noisy reference.

Neither system is ground truth. Per keyframe and class, our boxes with score >= `score` and
both systems' boxes within `max_range_m` of the ego (x-y) are matched by centre distance
(agreement.greedy_match) at each of THRESHOLDS_M. Reported per class and range bucket of each
box's own distance:
  logged_matched  share of logged boxes we also found (recall, if the log were right)
  ours_matched    share of ours the log also has (precision, if the log were right)
Matched pairs at the largest threshold: signed range error (ours - logged, + = we place it
farther), lateral error, size ratios, heading difference (vehicles), speed difference.

Only keyframes with at least one of our rows are compared (a run may cover a slice of each
snippet, or every n-th keyframe).
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from bev_perception.app.datasets.birmingham import CATEGORIES, load_logged_boxes
from bev_perception.app.eval.agreement import greedy_match, heading_difference

RANGES = ((0, 10), (10, 20), (20, 30), (30, 50))  # m
# direction of the logged object from the ego, deg (0 = ahead), left and right folded together
SECTORS = {"front (0-35)": (0, 35), "front side (35-80)": (35, 80), "side (80-125)": (80, 125),
           "rear side (125-160)": (125, 160), "rear (160-180)": (160, 181)}  # fmt: skip
THRESHOLDS_M = (2.0, 4.0)
TEXT_COLUMNS = ("category", "detection_name")


def load_detections(path: Path) -> dict[int, list[dict]]:
    """Goal: a detections.csv of scripts/run_snippet.py by keyframe; numbers as floats."""
    out: dict[int, list[dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            box = {k: (v if k in TEXT_COLUMNS else float(v)) for k, v in row.items()}
            out[int(row["keyframe"])].append(box)
    return out


def _bucket(xy: np.ndarray) -> str | None:
    rng = np.hypot(*xy)
    return next((f"{lo}-{hi} m" for lo, hi in RANGES if lo <= rng < hi), None)


def _xy(boxes: list[dict]) -> np.ndarray:
    return np.array([[b["x"], b["y"]] for b in boxes]).reshape(-1, 2)


def match_snippets(
    snippets: list[tuple[dict[int, list[dict]], dict[int, list[dict]]]],
    score: float,
    max_range_m: float,
) -> tuple[dict, list]:
    """Goal: match counts and matched pairs over all snippets.

    Inputs: per snippet (ours, logged), each keyframe -> boxes (load_detections,
    load_logged_boxes). Outputs: counts, (category, bucket) -> {"logged", "ours",
    "logged_matched" (per threshold), "ours_matched"}; pairs, (category, ours box, logged box)
    matched at the largest threshold."""
    n = len(THRESHOLDS_M)
    counts = defaultdict(
        lambda: {"logged": 0, "ours": 0, "logged_matched": [0] * n, "ours_matched": [0] * n}
    )
    pairs = []
    for ours, logged in snippets:
        for kf, our_boxes in ours.items():
            for cat in CATEGORIES:
                a = [b for b in our_boxes if b["category"] == cat and b["score"] >= score
                     and np.hypot(b["x"], b["y"]) <= max_range_m]  # fmt: skip
                r = [b for b in logged.get(kf, []) if b["category"] == cat
                     and np.hypot(b["x"], b["y"]) <= max_range_m]  # fmt: skip
                a_xy, r_xy = _xy(a), _xy(r)
                for xy in r_xy:
                    counts[(cat, _bucket(xy))]["logged"] += 1
                for xy in a_xy:
                    counts[(cat, _bucket(xy))]["ours"] += 1
                for k, threshold in enumerate(THRESHOLDS_M):
                    matched = greedy_match(a_xy, np.array([b["score"] for b in a]), r_xy, threshold)
                    for i, j in matched:
                        counts[(cat, _bucket(r_xy[j]))]["logged_matched"][k] += 1
                        counts[(cat, _bucket(a_xy[i]))]["ours_matched"][k] += 1
                    if k == n - 1:
                        pairs += [(cat, a[i], r[j]) for i, j in matched]
    return counts, pairs


def agreement_table(counts: dict) -> dict:
    """Goal: "<category> <bucket>" and "<category> all" -> counts and matched shares."""
    out = {}
    for cat in CATEGORIES:
        for name in [f"{lo}-{hi} m" for lo, hi in RANGES] + ["all"]:
            keys = [k for k in counts if k[0] == cat and name in (k[1], "all")]
            if not keys:
                continue
            logged = sum(counts[k]["logged"] for k in keys)
            ours = sum(counts[k]["ours"] for k in keys)
            shares = {}
            for side, total in (("logged_matched", logged), ("ours_matched", ours)):
                matched = np.sum([counts[k][side] for k in keys], axis=0)
                shares[side] = [round(float(m / max(total, 1)), 3) for m in matched]
            out[f"{cat} {name}"] = {"logged": logged, "ours": ours, **shares}
    return out


def _stats(x) -> dict | None:
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    return {"n": len(x), "median": round(float(np.median(x)), 3),
            "p25": round(float(np.percentile(x, 25)), 3),
            "p75": round(float(np.percentile(x, 75)), 3)}  # fmt: skip


def position_errors(pairs: list) -> tuple[list[float], list[float]]:
    """Goal: per matched pair, signed range error |ours| - |logged| and lateral error (ours'
    offset across the ray from the ego to the logged box, + = to the left of the ray), m."""
    range_error, lateral_error = [], []
    for _, a, r in pairs:
        ra, rr = np.hypot(a["x"], a["y"]), np.hypot(r["x"], r["y"])
        range_error.append(ra - rr)
        ray = np.array([r["x"], r["y"]]) / rr
        lateral_error.append(float(ray[0] * (a["y"] - r["y"]) - ray[1] * (a["x"] - r["x"])))
    return range_error, lateral_error


def discrepancies(pairs: list, category: str) -> dict | None:
    """Goal: position, size, heading and speed differences on one category's matched pairs."""
    sel = [p for p in pairs if p[0] == category]
    if not sel:
        return None
    d = {}
    for lo, hi in RANGES:
        rng, lat = position_errors([p for p in sel if lo <= np.hypot(p[2]["x"], p[2]["y"]) < hi])
        d[f"range_error {lo}-{hi} m"] = _stats(rng)
        d[f"lateral_error {lo}-{hi} m"] = _stats(lat)
        d[f"lateral_abs_error {lo}-{hi} m"] = _stats(np.abs(lat))
    for name, (lo, hi) in SECTORS.items():
        s = [p for p in sel if lo <= abs(np.degrees(np.arctan2(p[2]["y"], p[2]["x"]))) < hi]
        rng, _ = position_errors(s)
        rel = [e / np.hypot(p[2]["x"], p[2]["y"]) for e, p in zip(rng, s, strict=True)]
        d[f"relative_range_error {name}"] = _stats(rel)
    for key in ("length", "width", "height"):
        d[f"size_ratio {key}"] = _stats([a[key] / r[key] for _, a, r in sel])
    if category == "vehicle":
        dh = np.degrees(
            heading_difference(
                np.array([a["yaw"] for _, a, _ in sel]), np.array([r["yaw"] for _, _, r in sel])
            )
        )
        d["heading_difference_deg"] = _stats(dh)
        d["heading_flips_over_150deg"] = round(float(np.mean(dh > 150)), 4)
    d["speed_difference"] = _stats([a["speed"] - r["speed"] for _, a, r in sel])
    return d


def compare_run(run_folder: Path, data: Path, score: float, max_range_m: float) -> dict:
    """Goal: the whole comparison of one run folder (snippet folders with detections.csv)
    against the logged boxes in `data` (the snippet package), as written to agreement.yaml."""
    folders = sorted(p for p in run_folder.iterdir() if (p / "detections.csv").exists())
    if not folders:
        raise FileNotFoundError(f"no <snippet>/detections.csv in {run_folder}")
    snippets = [
        (load_detections(f / "detections.csv"), load_logged_boxes(data / f.name)) for f in folders
    ]
    counts, pairs = match_snippets(snippets, score, max_range_m)
    discrepancy = {c: d for c in ("vehicle", "pedestrian") if (d := discrepancies(pairs, c))}
    return {"score": score, "max_range_m": max_range_m, "thresholds_m": list(THRESHOLDS_M),
            "snippets": [f.name for f in folders], "agreement": agreement_table(counts),
            "discrepancy_on_matches": discrepancy}  # fmt: skip


def report(result: dict) -> str:
    """Goal: compare_run's result as a short text table."""
    thresholds = " / ".join(f"{t:g} m" for t in result["thresholds_m"])
    lines = [
        f"score >= {result['score']}, range <= {result['max_range_m']} m; "
        f"share matched at {thresholds}",
        f"{'class':11s}{'range':>9s}{'logged':>8s}{'ours':>7s}   logged matched     ours matched",
    ]
    for key, row in result["agreement"].items():
        cat, name = key.split(" ", 1)
        shares = ["  /  ".join(f"{x:4.2f}" for x in row[side])
                  for side in ("logged_matched", "ours_matched")]  # fmt: skip
        lines.append(f"{cat:11s}{name:>9s}{row['logged']:8d}{row['ours']:7d}   "
                     f"{shares[0]:17s}  {shares[1]}")  # fmt: skip
    lines.append(f"\nmatched pairs within {result['thresholds_m'][-1]:g} m "
                 "(range error = ours - logged, + = ours farther):")  # fmt: skip
    for cat, d in result["discrepancy_on_matches"].items():
        for lo, hi in RANGES:
            r, lat = d[f"range_error {lo}-{hi} m"], d[f"lateral_abs_error {lo}-{hi} m"]
            if r:
                lines.append(f"{cat:11s}{lo:>3d}-{hi:<3d} m  n={r['n']:5d}  range error median "
                             f"{r['median']:+.2f} [{r['p25']:+.2f}, {r['p75']:+.2f}]  "
                             f"|lateral| median {lat['median']:.2f}")  # fmt: skip
        sizes = " ".join(f"{k[0]} {d[f'size_ratio {k}']['median']:.2f}"
                         for k in ("length", "width", "height"))  # fmt: skip
        line = (f"{cat:11s} size ours/logged (median) {sizes}; "
                f"speed difference median {d['speed_difference']['median']:+.2f} m/s")  # fmt: skip
        if "heading_difference_deg" in d:
            line += (f"; heading difference median {d['heading_difference_deg']['median']:.1f}"
                     f" deg, flips > 150 deg {d['heading_flips_over_150deg']:.1%}")  # fmt: skip
        lines.append(line)
    return "\n".join(lines)
