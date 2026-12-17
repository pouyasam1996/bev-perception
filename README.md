# bev-perception

Camera-only 3D perception: a multi-camera BEV detector (StreamPETR, nuScenes weights) run as
a threaded GPU pipeline, adapted to a new vehicle's cameras, and evaluated on a held-out log
against the vehicle's own detections as a noisy reference.

**Status:** skeleton and shared base layer. The plan, model choice, coordinate frames and
thread layout are in [docs/design.md](docs/design.md), for review before the model code.

Setup: `uv sync`, then `cp .env.example .env` if missing (`BEV_DATA_ROOT`, `BEV_OUTPUT_ROOT`,
`BEV_DEVICE`). Datasets go under `BEV_DATA_ROOT`; nothing under `data/` or any video/log file
is ever committed (`.gitignore`).

```bash
uv run pytest -q
uv run pre-commit install    # ruff and checks before each commit
```

## Layout

```
src/bev_perception/
  base/            shared building blocks (imports nothing else from the project)
    config/        settings: one dataclass per YAML section, and the loader
    schema/        data records the stages pass each other
    common/        env, run folders, device
    threads/       Stage (worker thread base), queue helpers and Mailbox
yamls/             main.yaml + one file per section, datasets/<name>.yaml (facts)
docs/design.md     the plan: model, frames, time sync, threads, evaluation, deployment
tests/
```

Planned (docs/design.md section 4): `geometry/` (camera models, virtual cameras, frames),
`detection/` (StreamPETR port, GPU preprocessing, decoding), `tracking/`, and `app/`
(datasets, reader, pipeline runner, evaluation, export, viewer). Imports go one way:
`base` <- `geometry` <- `detection` <- `tracking` <- `app`.

## Settings

`yamls/main.yaml` is the main file (which dataset). Every other section has its own file,
named like the section, read into its dataclass in `src/bev_perception/base/config/`:

| YAML | dataclass | in code |
| --- | --- | --- |
| `yamls/main.yaml` | `base/config/run.py` | `cfg.data` |
| `yamls/pipeline.yaml` | `base/config/pipeline.py` | `cfg.pipeline` |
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
