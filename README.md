# bev-perception

Finds the cars, pedestrians and cyclists around a vehicle in 3D, from its cameras only, and
reports them as boxes in a top-down (bird's-eye) view around the car: position, size,
heading and speed.

It runs a public model trained on the nuScenes dataset on a different test vehicle, with
different cameras, and checks how well it does against that vehicle's own logged detections.

The full write-up is in [docs/report.md](docs/report.md) ([PDF](docs/report.pdf), 2 pages).

## The model and how it works

The model is **StreamPETR** (ResNet-50 backbone), with its published nuScenes weights. It is
not retrained.

1. **Images in.** Six camera images, one for each direction around the car.
2. **Features.** A standard image network (ResNet-50) turns each image into a feature map.
3. **3D position from the cameras.** Each camera's calibration tells the model which 3D
   direction every pixel looks along. The model adds this to the features, so it knows
   where in 3D each part of each image points.
4. **Object queries.** A few hundred learned "queries" each look over all six cameras at
   once (attention) and each one turns into a 3D box with a class and a score.
5. **Memory over time.** The best queries from the last frame are moved by how far the car
   has driven, using GPS, and are reused in the next frame. This keeps objects steady and
   gives their speed.

**Making it work on the test vehicle.** The test car has four very wide fisheye cameras and
a windshield camera, while nuScenes has six normal cameras. Each frame, the fisheye and
windshield images are reshaped into six "virtual" normal cameras that look like the ones the
model was trained on. The model then runs unchanged.

We rewrote the model in plain PyTorch, so it runs on a Mac GPU as well as on NVIDIA GPUs. It
gives the same outputs as the original code.

## Results

- **Same accuracy as the original.** On nuScenes mini, our version and the official code
  both score mAP 0.447, NDS 0.484.
- **On the test vehicle** (3 clips of 60 s, compared with the car's own logged detections,
  which are not perfect either):
  - within 30 m we also find 74–83 % of the cars the log has; at 30–50 m only 23 %;
  - within 10 m, 97 % of the cars we find are also in the log;
  - distance errors are about 0.5 m near the car and about 1.3 m at 30–50 m.
- **Main weaknesses:** we may miss pedestrians very close to the car (not yet checked on
  the video), we see false "construction vehicles" on hedges and walls, and distance gets
  worse with range.
- **Speed:** about 190 ms per frame (about 5 frames per second) on an Apple M3 laptop.

Not done yet: the stability-over-time measurements, hand-checking a sample of
disagreements, a gallery of failure images, and export to ONNX/TensorRT.

## Install

You need Python 3.11, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on your path.

```bash
git clone <this repo> && cd bev-perception
uv sync                    # installs the exact pinned packages from uv.lock
cp .env.example .env       # data folder, output folder, and device (cuda, mps or cpu)
```

Download the model weights,
[stream_petr_r50_flash_704_bs2_seq_428q_nui_60e.pth](https://github.com/exiawsh/storage/releases/download/v1.0/stream_petr_r50_flash_704_bs2_seq_428q_nui_60e.pth),
into `data/checkpoints/`.

Put the test vehicle's clips in `data/birmingham/driving_snippets_package/`. They are never
committed and are used only for testing, never for training.

## Use

**Run detection and evaluation on all the clips with one command** (about 6 minutes on an
M3 laptop):

```bash
uv run python scripts/run_snippet.py
```

Or only a short part of one clip:

```bash
uv run python scripts/run_snippet.py --snippets snippet_03_20261030T190246Z --keyframes 200:300
```

The results go to `outputs/birmingham/<date-time>/`: the detected boxes for each clip
(`detections.csv`), the comparison with the log (`agreement.yaml`), and the timings
(`summary.yaml`).

**Look at the results.** This draws our boxes and the logged ones on the cameras, next to a
top-down view:

```bash
RUN=$(ls -d outputs/birmingham/* | tail -1)
CLIP=data/birmingham/driving_snippets_package/snippet_03_20261030T190246Z
uv run python scripts/view_snippet.py $CLIP --detections $RUN/$(basename $CLIP)/detections.csv
```

**Run the tests:**

```bash
uv run pytest -q
```

## More detail

- [docs/report.md](docs/report.md): the 2-page report, with results, failures and next steps.
- [docs/design.md](docs/design.md): why this model, coordinate frames, timing, the GPU path.
- [docs/findings.md](docs/findings.md): every measurement, including the nuScenes
  reproduction and how to rerun it.
- All settings are in `yamls/`. Change one for a single run with `--set section.key=value`.
