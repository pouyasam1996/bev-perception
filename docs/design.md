# Design: camera-only 3D perception, adapted to a new vehicle

Status: **proposal, for review before the model code is written.** Claims are marked
**verified** (read or ran it) or **inferred** (from memory or papers, to check while building).

## 1. Problem

A planner needs vehicles, pedestrians and cyclists around the car as 3D boxes (position,
size, heading, velocity) in the ego bird's-eye-view (BEV) frame, from cameras only, in real
time. We must (1) run a multi-camera BEV detector, (2) move it onto a vehicle whose cameras,
mounts and lenses differ from the training data, (3) evaluate it on a 1-2 min log with no
human labels, against the vehicle's own logged detections as a *noisy* reference, (4) group
its failures, (5) measure latency and export it for deployment.

Constraints: 6-8 h; the vehicle log is held out (never trained or tuned on, never committed,
deleted after review); one command runs inference + evaluation; dependencies pinned (uv.lock).

## 2. Model choice: StreamPETR (ResNet-50, 704x256, nuScenes), ported to plain PyTorch

| Option | Custom GPU ops | Velocity / temporal | How camera geometry enters | Export |
|---|---|---|---|---|
| **StreamPETR** | none (attention + MLPs) | yes: object queries carried across frames, ego-motion compensated | explicit: 3D position embedding from each camera's image-to-reference matrix | clean ONNX; NVIDIA publishes a TensorRT deployment (inferred) |
| BEVDet / BEVDepth | `bev_pool` (voxel pooling) | BEVDet4D / BEVDepth: yes | explicit: lift-splat with the camera matrices | needs a plugin or a scatter rewrite |
| BEVFormer | multi-scale deformable attention | yes | explicit: projection of BEV pillars into images | needs a plugin; slow base model |
| PETR v1 | none | no (no velocity) | explicit | clean |

Why StreamPETR:
- **Runs where we are.** No custom CUDA ops, so the same code runs on this Mac's GPU (MPS,
  **verified**: the project picks `mps`) and on CUDA, and exports to ONNX without plugins.
- **Rig adaptation is a matrix change.** The network sees the camera only through the
  image-to-reference matrices that build its 3D position embedding. A new rig means new
  matrices and images resampled to what the network expects, not retraining.
- **Velocity and stability come from the model.** Its query memory is carried across frames
  with the ego motion, which we have from RTK.
- **Speed.** The paper reports about 30 fps for this configuration on an RTX 3090
  (inferred; we will measure our own number).

Why a port and not the official repository: the official code needs mmcv / mmdet3d 1.x,
which needs CUDA to build and does not run on Apple GPUs. The port is the network only
(backbone, neck, head, query memory), loading the published checkpoint's weights. The port
is checked in three ways: every checkpoint key is used exactly once; layer output shapes match
the config; and on nuScenes v1.0-mini its detections score in the range of the published model
(exact equality cannot be checked without running the official code on CUDA).

Training data: nuScenes (published weights, no fine-tuning). It is the largest public
multi-camera set with 3D boxes and velocities in a US/Asian urban setting, and the checkpoint
exists. No training on the Birmingham log; detection score thresholds are chosen on nuScenes.

Classes: nuScenes' 10 map to the three asked for, set in a YAML file:
car / truck / bus / trailer / construction_vehicle -> vehicle, pedestrian -> pedestrian,
bicycle / motorcycle -> cyclist (nuScenes boxes a bicycle together with its rider, so
"cyclist" = the bicycle box; inferred, to check against the vehicle's reference classes).

## 3. Coordinate frames and time

| Frame | Axes | Used for |
|---|---|---|
| image | u right, v down, pixels | inputs, projections for checks |
| camera | OpenCV: x right, y down, z forward, m | calibration |
| model reference | the frame the checkpoint was trained in (nuScenes LIDAR_TOP as mmdet3d uses it; inferred, checked by projecting nuScenes boxes) | network input matrices and output boxes |
| ego | our vehicle's frame from its calibration (axes and origin to be read from the files) | all outputs, BEV, evaluation |
| world | RTK pose frame (local ENU or UTM) | tracking, static-object jitter, ego-motion checks |

The model reference frame is *virtual* on our vehicle: we place it where nuScenes' reference
sits relative to its car (same height above the ground plane, axes aligned with ego), so the
geometry the network learned (camera heights, depth range 1-61 m of its position embedding)
stays as close as possible. One fixed transform T_ego<-ref maps its boxes into our ego frame.

**Images.** The network learned object size in pixels at nuScenes' scale (about 560 px focal
length at 704x256 after its resize and crop; inferred, computed exactly from the checkpoint
config). Each camera is resampled on the GPU into a *virtual pinhole camera* with that focal
length, the same rotation as the real camera, and a 704x256 window: one precomputed
`grid_sample` grid per camera that undistorts (including fisheye, if our lenses are) and
rescales at once. The matrices fed to the network describe the virtual cameras.

**Time.** Cameras are not exposed at the same instant. For each camera image at time t_i,
its matrix uses the ego pose *at t_i* (RTK, interpolated), expressed in the reference frame
at the frame time t_0:

    T_ref(t0) <- cam(ti) = T_ref<-ego · T_ego(t0)<-world · T_world<-ego(ti) · T_ego<-cam

At 15 m/s a 20 ms offset is 30 cm, so this matters at speed. The query memory is
moved between frames with T_ref(t1) <- ref(t0) from the same poses.

**Checks** (each a script with a saved figure):
1. nuScenes: project ground-truth boxes through our matrices into the six images (frames and
   matrices are right), then project our detections (the port is right).
2. Birmingham: project detections into all cameras; a box seen by two cameras must land on
   the same object in both (extrinsics and the seam between cameras).
3. Birmingham: parked cars, transformed into the world frame with RTK, must stay put over
   time (ego pose, timing, sign of yaw); their spread is the static jitter metric.

## 4. Threads and the GPU

```
decode pool (one worker per camera; video decode releases the GIL)
   |  frames in order; per-camera timestamps; RTK pose interpolated per camera
   v  bounded queue (frame_queue_size, CPU uint8)                      reader thread
preprocess thread (GPU): upload, remap + resize + normalize (grid_sample), build matrices
   v  bounded queue (gpu_queue_size, GPU tensors)
detector thread (GPU): backbone, neck, head with query memory, top-k decode, ref -> ego
   v  bounded queue (small CPU arrays: N boxes)
tracker thread (CPU): ids in the world frame, for flicker / jitter metrics
   v                                    \
writer thread: detections per frame      mailbox (newest only) -> viewer on the main thread
```

| stage | thread (owns the data) | module (planned) | shape | dtype | units | frame |
|---|---|---|---|---|---|---|
| decode | reader + decode pool | app/io/reader.py | 6 x H x W x 3 | uint8 | px | image |
| poses | reader | app/datasets/*.py | 6 x 4 x 4 per frame | float64 | m | world <- ego(t_i) |
| upload, rectify | preprocess (GPU) | detection/preprocess.py | 6 x 3 x 256 x 704 | float32 (fp16 later) | normalized | virtual camera |
| matrices | preprocess (GPU) | geometry/rig.py | 6 x 4 x 4 | float32 | m -> px | ref -> virtual image |
| network | detector (GPU) | detection/streampetr.py | queries x (10 scores + 10 box values) | float32 | m, rad, m/s | ref |
| decode | detector (GPU) | detection/postprocess.py | N x 11 (x y z l w h yaw vx vy score class) | float32 | m, rad, m/s | ego |
| tracks | tracker (CPU) | tracking/tracker.py | M tracks | float64 | m | world |

Hand-offs: a stage never changes a tensor after putting it on a queue. GPU tensors cross only
preprocess -> detector; after that, results are a few hundred numbers and go to the CPU once.

What overlaps with what: on CUDA the preprocess thread uses its own stream with pinned host
memory, so the upload and resampling of frame t+1 run during the network on frame t. On MPS
there is one command queue, so the gain is only that decode, upload, tracking and writing run
beside the GPU work (inferred; measured per stage in the latency report).

Offline evaluation also runs on the GPU: distance matrices between all detections and
reference objects of a frame in one batched call; greedy matching by centre distance (as
nuScenes does), per class and range bucket.

## 5. Evaluation against the vehicle's logged detections

Treated as a second, imperfect detector, not ground truth.
- **Agreement:** greedy BEV centre-distance matching per frame (thresholds 1 / 2 m for
  vehicles, 0.5 / 1 m for pedestrians and cyclists, as in nuScenes), by class and range
  bucket (0-20, 20-40, 40-60 m): matched, ours only, reference only.
- **Discrepancies on matches:** centre error split into along-ray (depth) and across-ray parts,
  size ratio, yaw difference with 180 degree flips counted separately.
- **Stability:** track flicker (gaps inside a track's lifetime, id switches), static jitter
  (world-frame position spread of objects whose speed is below 0.5 m/s), both for both systems.
- **Who was right:** a random sample of disagreements per category, each rendered as a
  six-camera crop with both boxes; labelled by hand (ours right / reference right / both
  wrong / unclear). The labelled rates give a rough precision of each system and, through the
  disagreement counts, a corrected estimate of each system's error rate.

## 6. Deployment

Latency of one six-camera frame on this machine (M3, MPS): decode, upload + rectify, backbone,
head, postprocess, each synchronized and timed after warm-up, median and p95.
Export: the per-frame network with the query memory as explicit inputs and outputs (so the
streaming state is outside the graph), to ONNX; checked against PyTorch with ONNX Runtime
(max absolute difference of scores and boxes, and box-level agreement after decoding).
TensorRT FP16 needs an NVIDIA GPU: the script is included and is run only if one is available.

Path to 10-20 Hz on an embedded GPU (Orin-class): FP16 / INT8 TensorRT, fewer queries, a
lighter backbone, image features at one scale, rectification folded into the camera ISP.

## 7. Plan (about 7 h)

| Step | Output | h |
|---|---|---|
| 1. Skeleton in the project format, base layer, this document | done | 0.5 |
| 2. StreamPETR port, checkpoint loading, shape tests | detection/ | 1.5 |
| 3. nuScenes-mini reader, matrices, box projection check, mini score | app/datasets, geometry, check figures | 1 |
| 4. Threaded pipeline + one command (run_snippet.py) | app/pipeline | 1 |
| 5. Birmingham reader, virtual cameras, alignment checks | geometry/rig, figures | 1 |
| 6. Evaluation, stability, disagreement sampler | app/eval | 1 |
| 7. Latency, ONNX export and check; README and 2-page report | app/export, docs/report.md | 1 |

## 8. Needed from outside the code

- nuScenes v1.0-mini (free account at nuscenes.org; about 4 GB) in `<BEV_DATA_ROOT>/nuscenes`.
- The StreamPETR R50 checkpoint (public release on GitHub).
- The Birmingham snippet: its file layout decides the reader (video container, calibration
  format, timestamp source, ego frame convention, the logged-detection format).
- Optional: an NVIDIA machine for the TensorRT step and a CUDA latency number.
