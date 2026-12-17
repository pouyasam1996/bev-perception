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

Not yet checked: the data side (nuScenes images, resize / crop, camera matrices). The port
equals the official model; reproducing the published mAP also needs the official input
pipeline, checked on nuScenes next.

Problems met while building the reference: mmdet3d 1.0.0rc6 pins numba 0.53, whose llvmlite
has no Apple-silicon build (numba 0.58.1 used); later installs silently upgraded torch, which
broke mmcv's compiled ops (fixed by constraints.txt); flash-attn is CUDA only (stand-in).
