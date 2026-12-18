# bev-perception

Camera-only 3D detection in the ego bird's-eye view: StreamPETR (ResNet-50, nuScenes weights)
ported to plain PyTorch, checked against the official code, adapted to a test vehicle with
four fisheye cameras and a windshield camera, and evaluated on its held-out snippets against
the vehicle's own logged detections, treated as a noisy reference rather than ground truth.

## Results

**The port equals the official model.** Stage-by-stage against the official code on a fixed
4-frame input, the largest differences are 2e-4 on the class logits and 4e-3 m on the decoded
boxes, on CPU and on the Apple GPU. On nuScenes v1.0-mini val (81 keyframes) both score
**mAP 0.4473, NDS 0.4837** with the official evaluator ([docs/findings.md](docs/findings.md)).

**The adaptation path is lossless on nuScenes.** The same virtual-camera resampling used on the
vehicle, run on nuScenes with an identity lookup, gives the port's own score (mAP 0.4432). The
six nominal level camera slots that the vehicle gets cost 0.001 mAP / 0.005 NDS.

**Birmingham, 3 snippets x 60 s (1796 keyframes), against the logged detections.** Our boxes
with score >= 0.4 within 50 m are matched to logged ones by BEV centre distance (2 m):

| class | range | logged | ours | logged boxes we also find | our boxes the log also has |
| --- | --- | ---: | ---: | ---: | ---: |
| vehicle | 0-10 m | 2828 | 2039 | 0.74 | 0.97 |
| vehicle | 10-20 m | 3247 | 5021 | 0.83 | 0.56 |
| vehicle | 20-30 m | 1295 | 3831 | 0.78 | 0.28 |
| vehicle | 30-50 m | 1978 | 3700 | 0.23 | 0.11 |
| pedestrian | all | 822 | 1496 | 0.39 | 0.22 |
| cyclist | all | 0 | 2 | - | - |

On matched vehicles (4 m): range error ours - logged has median +0.48 m at 0-10 m and -1.29 m
at 30-50 m. Our boxes are 10-13 % larger. The median heading difference is 3.4 deg, and 8.8 %
of headings are flipped (> 150 deg). The two systems' speeds have the same median. The low
"also has" shares at range are not
all our false positives: the log misses most parked cars (checked on the video). The log has
no cyclist within 50 m, so cyclists cannot be evaluated.

**Latency** (Apple M3, MPS, fp32): about 167 ms per six-view frame for upload, resampling,
network and decode to the CPU (p95 167-175 ms per snippet), plus 25 ms of video decode.

## Run

Setup: `uv sync` (pinned in `uv.lock`), `cp .env.example .env` (`BEV_DATA_ROOT`,
`BEV_OUTPUT_ROOT`, `BEV_DEVICE`), `ffmpeg` on the path. Data goes under `BEV_DATA_ROOT`; nothing
under `data/` and no video, log or output is ever committed (`.gitignore`).

**The vehicle's snippets: inference and evaluation in one command.** Needs the snippet package in
`<BEV_DATA_ROOT>/birmingham/driving_snippets_package` and the checkpoint named in
`yamls/detector.yaml`.

```bash
uv run python scripts/run_snippet.py                       # all 3 snippets, ~6 min on an M3
uv run python scripts/run_snippet.py --snippets snippet_03_20261030T190246Z --keyframes 200:300
```

It writes a run folder `outputs/birmingham/<date-time>/` holding `<snippet>/detections.csv`
(ego frame), `summary.yaml` (timings), `agreement.yaml` (the comparison above) and the
settings used. To inspect a run:

```bash
RUN=$(ls -d outputs/birmingham/* | tail -1)
SNIPPET=data/birmingham/driving_snippets_package/snippet_03_20261030T190246Z
uv run python scripts/view_snippet.py $SNIPPET --detections $RUN/$(basename $SNIPPET)/detections.csv
uv run python scripts/ground_view.py $SNIPPET 200 --detections $RUN/$(basename $SNIPPET)/detections.csv
uv run python scripts/compare_logged.py $RUN --score 0.3      # compare again at another cut
```

`view_snippet.py` draws ours and the logged boxes on the five cameras next to a top view.
`ground_view.py` builds a top view of the ground from the calibration alone: lane lines must
run straight across the camera seams, and boxes must sit on their tyres.

**nuScenes v1.0-mini: the reproduction.** Needs nuScenes in `<BEV_DATA_ROOT>/nuscenes`.
Scoring needs the official code, built once with `bash scripts/reference/setup_reference.sh`
(CPU, in `.venv-reference`).

```bash
uv run python scripts/run_nuscenes.py --set detector.image.resize=pil   # exact official inputs
RUN=$(ls -d outputs/nuscenes_mini/* | tail -1)
.venv-reference/bin/python scripts/reference/evaluate_nuscenes.py $RUN/results_nusc.json
uv run python scripts/run_nuscenes_virtual.py --slots config            # the vehicle's path
uv run python scripts/make_video.py $RUN                                # boxes on the cameras
uv run python scripts/compare_reference.py     # port vs official, stage by stage
```

`compare_reference.py` needs the reference dump from `scripts/reference/dump_reference.py`.

Tests and lint (also run in CI and before each commit after `uv run pre-commit install`):

```bash
uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```

## Layout

```
src/bev_perception/
  base/        settings (one dataclass per YAML file, checked at start), env, device, run folders
  geometry/    Kannala-Brandt fisheye cameras; virtual pinhole cameras resampled from them
  detection/   GPU image preprocessing; streampetr/ (the port, checkpoint loading, Stream:
               the memory carried from frame to frame)
  app/         datasets/ (nuScenes, the vehicle's snippets), eval/ (ego-frame rows, matching,
               comparison with the log, nuScenes format), viz/ (videos)
scripts/       run_snippet.py, compare_logged.py, view_snippet.py, ground_view.py,
               run_nuscenes.py, run_nuscenes_virtual.py, make_video.py, compare_reference.py,
               reference/ (the official code, built as a CPU reference; never imported)
yamls/         detector.yaml, video.yaml, main.yaml, datasets/<name>.yaml (facts)
docs/          design.md (model choice, frames and time), findings.md (what was measured)
```

Imports go one way: `base` <- `geometry` <- `detection` <- `app`. Every tunable value is in
`yamls/`; change one with `--set section.key=value` (an unknown key or a wrong type stops the
run). `.env` holds only paths and the device.

## Not covered yet

From the brief: the temporal stability metrics (track flicker, jitter of static objects in
the world frame), the hand-labelled sample of disagreements (who was right), the failure
gallery, ONNX/TensorRT export with a numerical check, and the 2-page report. The run is one
loop on the main thread. Decode, GPU work and writing do not overlap, so the latency above is
the sum of the stages.

## Rules for this repository

- The vehicle's snippets are held-out validation only: never trained or tuned on, never
  committed, deleted after the interview process.
- Work stays on the GPU from upload to decoded boxes. Geometry is float64 on the CPU and goes
  to the GPU as float32 once per frame.
