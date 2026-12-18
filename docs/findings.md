# Findings: what we tried and what we learned

## StreamPETR port matches the official code (2026-12-17)

Target model: StreamPETR R50, 428 queries, nuImages-pretrained, 60 epochs. Published nuScenes
val (6019 samples), from the checkpoint's training log: **mAP 0.4489, NDS 0.5458**; per class AP
car 0.631, truck 0.418, bus 0.431, trailer 0.201, construction 0.128, pedestrian 0.505,
motorcycle 0.445, bicycle 0.461, traffic cone 0.653, barrier 0.616.

Check: the official code (thirdparty/StreamPETR at 95f6470, built here on the CPU,
scripts/reference/setup_reference.sh) and the port get the same 4-frame input (synthetic
six-camera nuScenes-shaped rig; scene A for 3 frames with ego motion, then scene B), and
every stage is compared (`uv run python scripts/compare_reference.py`,
tests/test_streampetr.py). Largest |port - official| over the 4 frames:

| stage | CPU | MPS (M3 GPU) | scale of the values |
|---|---|---|---|
| neck features | 3.1e-4 | 8.9e-4 | 480 |
| class logits | 1.9e-4 | 1.8e-4 | 9 |
| box centres (m) | 8.9e-4 | 9e-4 | 51 |
| decoded scores | 7.9e-6 | 7.9e-6 | 0.29 |
| decoded labels | equal | equal | |
| decoded boxes (m, rad, m/s) | 4.2e-3 | 3.8e-3 | 51 |
| memory points (m) | 3.0e-4 | 3.0e-4 | 60 |
| memory ages (s) | 0 | 0 | 1 |
| memory poses | 2.9e-5 | 2.9e-5 | 8 |

- The error does not grow from frame to frame (frame 2, carried through memory twice, has the
  logit error of frame 1): the memory is carried correctly.
- One pair of boxes at frame 2 swaps rank: scores 0.0644492 vs 0.0644490. Compared as sets.
- Memory poses differ by 3e-5 because the official code goes through world coordinates
  (~1200 m) in float32; the port uses one float64 relative transform per frame.

Differences from the official run that remain, by design:
- Both sides use fp32 cross-attention here. The published numbers used flash-attn's fp16 on
  CUDA; its effect on mAP is still to be measured.
- The official dataset gives absolute timestamps in float64; the port carries ages in
  float32 (MPS has no float64). Same values reach the network (memory ages: difference 0).

See the next section for the data side, checked on nuScenes mini.

Problems met while building the reference: mmdet3d 1.0.0rc6 pins numba 0.53, whose llvmlite
has no Apple-silicon build (numba 0.58.1 used); later installs silently upgraded torch, which
broke mmcv's compiled ops (fixed by constraints.txt); flash-attn is CUDA only (stand-in).

## nuScenes v1.0-mini val: the port reproduces the official model (2026-12-17)

81 keyframes, 2 scenes (scene-0103, scene-0916). Both runs scored by the official evaluator
(nuscenes-devkit in .venv-reference, detection_cvpr_2019), fp32 attention on both sides.

| run | device | image resize | mAP | NDS | car | truck | bus | ped | moto | bicycle | cone |
|---|---|---|---|---|---|---|---|---|---|---|---|
| official (scripts/reference/run_official_nuscenes.py) | CPU | PIL | 0.4473 | 0.4837 | 0.725 | 0.804 | 0.661 | 0.612 | 0.532 | 0.369 | 0.770 |
| port, `--set detector.image.resize=pil` | MPS | PIL | **0.4473** | **0.4837** | 0.7255 | 0.8039 | 0.6606 | 0.6118 | 0.5325 | 0.3691 | 0.7696 |
| port, default | MPS | GPU bicubic | 0.4432 | 0.4819 | 0.7221 | 0.8018 | 0.6454 | 0.6143 | 0.5106 | 0.3621 | 0.7758 |

Inputs, port vs official, over all 81 frames (scripts/run_nuscenes.py, input_check.yaml):
- camera matrices (lidar2img, with each camera's own ego pose): max relative difference 7.5e-8;
- JPEG decoding: torchvision and OpenCV give identical pixels;
- resize: PyTorch's antialiased bicubic differs from PIL's by +-1 grey level on 13.5% of
  pixels (PIL uses fixed-point integer arithmetic). That is the whole input difference, and
  it costs 0.004 mAP here (bus and motorcycle, few objects: 41 and 259 boxes). With PIL the
  inputs are equal to 1.4e-5 and every metric is equal.

Not comparable with the paper's val mAP 0.4489: mini val has no trailer, construction
vehicle or barrier (0 boxes), which the evaluator still averages in with AP 0; the mean
over the 7 classes present is 0.639. Reproducing 0.4489 needs the full val split (6019
samples, trainval download, too large for this machine's disk). What is shown: the model
equals the official one tensor by tensor, and on real data it gives the official metrics.

Still open: the published run used flash-attn's fp16 cross-attention (CUDA); both runs here
are fp32. Default image.resize is `gpu` (the deployment path, all on the GPU);
`pil` is the exact-reproduction path.

## The vehicle's snippets: adaptation and agreement with its log (2026-12-18)

Data (verified, from the package): 3 snippets of 60 s, 1796 keyframes in all, 15,582 logged
boxes. Four 196 deg fisheyes (1920x1536, 15 fps, captured together, pitched down, 0.8-1.1 m
high) and a 120 deg windshield camera (3840x2160, ~28 fps, 1.38 m high, the dashboard in the
bottom third). All five use the Kannala-Brandt model. Keyframes average 10 Hz but snap to
fisheye frames, so they are 65-270 ms apart. The windshield video starts ~4-5 s before the
fisheyes, so timing comes from frames.csv, not the video's own timestamps.

The reference is the car's own camera perception: vehicle / pedestrian / cyclist, scalar
speed only, out to 180 m. Seen on the video (earlier session): it misses most parked cars
in a lot (snippet 03, keyframe 279) while boxing moving traffic 60 m away; tracks change
category and have gaps; one car carried two track ids (snippet 03, keyframe 200). Its only
cyclist track is 58-69 m away (snippet 03). So "our boxes the log also has" is not precision,
and cyclists cannot be evaluated.

What the adaptation does: [design.md](design.md) section 3. The two choices made on the data,
with their effect measured on earlier full runs (not kept; numbers from the session notes):
- CAM_FRONT from the windshield camera instead of the bumper fisheye, and 5 memories in
  turn instead of 1: logged vehicles we also find at 2 m went from 0.40 to 0.66.
- The windshield view's dashboard (~11 % of CAM_FRONT) made a still "bus" ~6 m ahead: 530
  large boxes ahead over the 3 snippets. Filling the dashboard with black still gave the
  phantom at a crossing (snippet 01). Filling it with the normalization mean, i.e. zeros at
  the network input, left 1. The dashboard is found from moving frames only: while the car
  waits at a light the road is still too.

Near-range offset (+0.5 m at 0-10 m, below): the ground view puts a nearby car's tyres within
0.15 m of its logged box (snippet 03, keyframe 200), and per-car errors are +-1 m with mixed signs. Calibration accounts
for ~0.15-0.3 m of it; the rest is the network's monocular depth.

Final run: `uv run python scripts/run_snippet.py` (the defaults), commit 96b434e, Apple M3
(MPS). Our boxes with score >= 0.4, both within 50 m, matched at 2 m / 4 m:

| class | range | logged | ours | logged we find | ours the log has |
|---|---|---:|---:|---|---|
| vehicle | 0-10 m | 2828 | 2039 | 0.74 / 0.74 | 0.97 / 0.97 |
| vehicle | 10-20 m | 3247 | 5021 | 0.83 / 0.85 | 0.56 / 0.58 |
| vehicle | 20-30 m | 1295 | 3831 | 0.78 / 0.90 | 0.28 / 0.33 |
| vehicle | 30-50 m | 1978 | 3700 | 0.23 / 0.36 | 0.11 / 0.16 |
| vehicle | all | 9348 | 14591 | 0.67 / 0.72 | 0.43 / 0.46 |
| pedestrian | 0-10 m | 157 | 47 | 0.27 / 0.27 | 0.79 / 0.79 |
| pedestrian | 10-20 m | 218 | 472 | 0.94 / 0.94 | 0.44 / 0.44 |
| pedestrian | 20-30 m | 67 | 820 | 0.39 / 0.54 | 0.04 / 0.07 |
| pedestrian | 30-50 m | 380 | 157 | 0.14 / 0.24 | 0.29 / 0.47 |
| pedestrian | all | 822 | 1496 | 0.39 / 0.45 | 0.22 / 0.25 |

Matched vehicles (4 m), range error ours - logged, median [p25, p75]:

| range | n | range error (m) | median abs lateral error (m) |
|---|---:|---|---:|
| 0-10 m | 2106 | +0.48 [-0.06, +0.97] | 0.29 |
| 10-20 m | 2758 | +0.16 [-0.44, +0.73] | 0.16 |
| 20-30 m | 1166 | -0.46 [-1.19, +0.29] | 0.16 |
| 30-50 m | 708 | -1.29 [-2.30, -0.24] | 0.33 |

- We place far cars nearer than the log does, and near ones farther. As a share of range the
  error is largest to the side (+8.6 % at 80-125 deg) and behind (-6.5 %), where views come
  from the steeply pitched fisheyes.
- Size, ours / logged (median): length 1.10, width 1.13, height 1.11. Pedestrians 1.19 /
  1.12 / 1.22.
- Heading difference: median 3.4 deg; 8.8 % of matched vehicles flipped (> 150 deg).
- Speed difference: median 0.00 m/s for vehicles and pedestrians.
- Time per keyframe: decode 25 ms; upload, resampling, network and decode to the CPU
  166-167 ms median, p95 167-175 ms per snippet.

## How to rerun

nuScenes v1.0-mini, the reproduction. Needs nuScenes in `<BEV_DATA_ROOT>/nuscenes`. Scoring
needs the official code, built once on the CPU with `bash scripts/reference/setup_reference.sh`
(into `.venv-reference`).

```bash
uv run python scripts/run_nuscenes.py --set detector.image.resize=pil   # exact official inputs
RUN=$(ls -d outputs/nuscenes_mini/* | tail -1)
.venv-reference/bin/python scripts/reference/evaluate_nuscenes.py $RUN/results_nusc.json
uv run python scripts/run_nuscenes_virtual.py --slots config            # the vehicle's path
uv run python scripts/make_video.py $RUN                                # boxes on the cameras
uv run python scripts/compare_reference.py     # port vs official, stage by stage
```

`compare_reference.py` needs the reference dump from `scripts/reference/dump_reference.py`.

The vehicle's snippets, after `scripts/run_snippet.py`:

```bash
RUN=$(ls -d outputs/birmingham/* | tail -1)
SNIPPET=data/birmingham/driving_snippets_package/snippet_03_20261030T190246Z
uv run python scripts/ground_view.py $SNIPPET 200 --detections $RUN/$(basename $SNIPPET)/detections.csv
uv run python scripts/compare_logged.py $RUN --score 0.3      # compare again at another cut
```

`ground_view.py` builds a top view of the ground from the calibration alone: lane lines must
run straight across the camera seams, and boxes must sit on their tyres.
