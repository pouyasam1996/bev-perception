# bev-perception

Camera-only 3D perception: a multi-camera BEV detector (StreamPETR, nuScenes weights) run as
a threaded GPU pipeline, adapted to a new vehicle's cameras, and evaluated on a held-out log
against the vehicle's own detections as a noisy reference.

**Status:** the StreamPETR port runs on nuScenes mini and reproduces the official model
([docs/findings.md](docs/findings.md)). The threaded pipeline and the new vehicle are next; the
plan, coordinate frames and thread layout are in [docs/design.md](docs/design.md).

Setup: `uv sync`, then `cp .env.example .env` if missing (`BEV_DATA_ROOT`, `BEV_OUTPUT_ROOT`,
`BEV_DEVICE`). Datasets go under `BEV_DATA_ROOT`; nothing under `data/` or any video/log file
is ever committed (`.gitignore`).

```bash
uv run pytest -q
uv run pre-commit install
```

The second command runs ruff and the other checks before each commit.

## Run on nuScenes mini

Needs nuScenes v1.0-mini in `<BEV_DATA_ROOT>/nuscenes` and the checkpoint named in
`yamls/detector.yaml`. Scoring needs the reference environment
(`bash scripts/reference/setup_reference.sh`), videos need `ffmpeg`.

```bash
uv run python scripts/run_nuscenes.py
RUN=$(ls -d outputs/nuscenes_mini/* | tail -1)
.venv-reference/bin/python scripts/reference/evaluate_nuscenes.py $RUN/results_nusc.json
uv run python scripts/make_video.py $RUN
```

In order: detect (writes a new folder `outputs/nuscenes_mini/<date-time>/`), pick the newest
run folder, score it, and make its videos (`video/<scene>.mp4` inside the run folder).

The videos show the six cameras with 3D boxes next to a top view: detections coloured by
class group, labelled boxes in green. Settings: `yamls/video.yaml`.

## Run on the vehicle's snippets

Needs the snippet package in `<BEV_DATA_ROOT>/birmingham/driving_snippets_package` (held out:
never committed, deleted after review) and `ffmpeg`.

```bash
uv run python scripts/run_snippet.py
RUN=$(ls -d outputs/birmingham/* | tail -1)
uv run python scripts/compare_logged.py $RUN
uv run python scripts/view_snippet.py data/birmingham/driving_snippets_package/<snippet> --detections $RUN/<snippet>/detections.csv
```

In order: detect on every keyframe of the three snippets (the fisheyes resampled into six
nuScenes-like virtual cameras, `geometry/virtual_camera.py`), compare with the vehicle's logged
detections (`agreement.yaml`), and draw both on the five cameras (`detections.mp4`).

## Layout

```
src/bev_perception/
  base/            shared building blocks (imports nothing else from the project)
    config/        settings: one dataclass per YAML section, and the loader
    schema/        data records the stages pass each other
    common/        env, run folders, device
    threads/       Stage (worker thread base), queue helpers and Mailbox
  geometry/        camera models: fisheye cameras, virtual pinhole cameras
  detection/       StreamPETR port and GPU preprocessing
  app/             datasets/ (nuScenes), eval/ (results format), viz/ (result videos)
scripts/           run_nuscenes.py, make_video.py, compare_reference.py, reference/ (official code)
yamls/             main.yaml + one file per section, datasets/<name>.yaml (facts)
docs/design.md     the plan: model, frames, time sync, threads, evaluation, deployment
tests/
```

`geometry/` holds the camera models: fisheye (Kannala-Brandt) cameras and the pinhole virtual
cameras resampled from them (`virtual_camera.py`; the six slots are in `yamls/detector.yaml`).
Planned (docs/design.md section 4): `tracking/`, and in `app/` the reader, pipeline runner,
evaluation and export. Imports go one way:
`base` <- `geometry` <- `detection` <- `tracking` <- `app`.

## Settings

`yamls/main.yaml` is the main file (which dataset). Every other section has its own file,
named like the section, read into its dataclass in `src/bev_perception/base/config/`:

| YAML | dataclass | in code |
| --- | --- | --- |
| `yamls/main.yaml` | `base/config/run.py` | `cfg.data` |
| `yamls/pipeline.yaml` | `base/config/pipeline.py` | `cfg.pipeline` |
| `yamls/detector.yaml` | `base/config/detector.py` | `cfg.detector` |
| `yamls/video.yaml` | `base/config/video.py` | `cfg.video` |
| `yamls/datasets/<name>.yaml` | `base/config/dataset.py` | `cfg.dataset` (facts) |

Change single values with `--set section.key=value`. A key that doesn't exist, a missing key
or a wrong type is an error at the start of the run. A new setting goes into its YAML file
**and** its `base/config/<section>.py`.

## Rules for this repository

- Every tunable number lives in `yamls/`; `.env` holds only paths and the device.
- Work stays on the GPU from upload to decoded boxes; stages hand tensors on and never
  change them afterwards.
- The vehicle log is held-out validation only: never trained or tuned on, never committed,
  deleted after the interview process.
