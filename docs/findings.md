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
