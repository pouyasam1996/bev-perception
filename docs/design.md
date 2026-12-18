# Design: camera-only 3D perception, adapted to a new vehicle

The design as built. Parts the brief asks for that are not built are marked **not built**.
Claims are marked **verified** (read or ran it) or **inferred** (from papers or memory).
Measurements are in [findings.md](findings.md).

## 1. Problem

A planner needs vehicles, pedestrians and cyclists around the car as 3D boxes (position,
size, heading, velocity) in the ego bird's-eye-view (BEV) frame, from cameras only, in real
time. The work: (1) run a multi-camera BEV detector, (2) move it onto a vehicle whose cameras,
mounts and lenses differ from the training data, (3) evaluate it on three 60 s snippets with
no human labels, against the vehicle's own logged detections as a *noisy* reference,
(4) group its failures, (5) measure latency and export it for deployment.

Constraints: 6-8 h; the snippets are held out (never trained or tuned on, never committed,
deleted after review); one command runs inference + evaluation; dependencies pinned (uv.lock).

## 2. Model: StreamPETR (ResNet-50, 704x256, nuScenes), ported to plain PyTorch

| Option | Custom GPU ops | Velocity / temporal | How camera geometry enters | Export |
|---|---|---|---|---|
| **StreamPETR** | none (attention + MLPs) | yes: object queries carried across frames, ego-motion compensated | explicit: 3D position embedding from each camera's image-to-reference matrix | clean ONNX; NVIDIA publishes a TensorRT deployment (inferred) |
| BEVDet / BEVDepth | `bev_pool` (voxel pooling) | BEVDet4D / BEVDepth: yes | explicit: lift-splat with the camera matrices | needs a plugin or a scatter rewrite |
| BEVFormer | multi-scale deformable attention | yes | explicit: projection of BEV pillars into images | needs a plugin; slow base model |
| PETR v1 | none | no (no velocity) | explicit | clean |

Why StreamPETR:
- **Runs where we are.** It has no custom CUDA ops, so the same code runs on this Mac's GPU
  (MPS, verified) and on CUDA, and should export to ONNX without plugins (inferred).
- **Rig adaptation is a matrix change.** The network sees the cameras only through the
  image-to-reference matrices that build its 3D position embedding. A new rig needs new
  matrices and images resampled to what the network expects, not retraining.
- **Velocity and stability come from the model.** Its query memory is carried across frames
  with the ego motion, which we have from RTK.

Why a port and not the official repository: the official code needs mmcv / mmdet3d 1.x,
which needs CUDA to build its ops and does not run on Apple GPUs. The port is the network
only (backbone, neck, head, query memory) and loads the published checkpoint. Loading checks that every
checkpoint tensor has a place of the right shape and no place is left empty (verified). The official code was built here on the CPU as a
reference (`scripts/reference/`). The port equals it stage by stage, and on nuScenes mini it
gives the official metrics (verified, findings.md).

Training data: nuScenes (the published weights, no fine-tuning). It is the largest public
multi-camera set with 3D boxes and velocities, and the checkpoint exists. Nothing is trained
or tuned on the vehicle's snippets.

Classes: nuScenes' 10 map to the vehicle's three (`app/eval/ego_boxes.py`):
car / truck / bus / trailer / construction_vehicle -> vehicle, pedestrian -> pedestrian,
bicycle / motorcycle -> cyclist (nuScenes boxes a bicycle together with its rider). Barrier
and traffic cone are dropped.

## 3. Coordinate frames and time

| Frame | Axes | Used for |
|---|---|---|
| image | u right, v down, pixels, centres at integers | inputs, projections for checks |
| camera | OpenCV: x right, y down, z forward, m | calibration (`sensor2ego` = T_ego<-cam) |
| model reference | nuScenes LIDAR_TOP as mmdet3d uses it: x right, y forward, z up (verified by the reproduction) | network input matrices and output boxes |
| ego | vehicle: x forward, y left, z up, origin mid-wheelbase on the ground (nuScenes: rear axle) | all outputs, BEV, evaluation |
| world | local metric map frame of the RTK poses | memory motion between frames |

The model reference frame is *virtual* on the vehicle. It is placed where nuScenes' reference
sits on its car (1.84 m up, `detector.reference_to_ego`), so the geometry the network learned
stays close (camera heights relative to the reference, the 1-61 m depth range of its position
embedding). One fixed transform T_ego<-ref maps its boxes into the ego frame.

**Images.** The network learned object size in pixels at nuScenes' scale: 552-557 px focal
length at 704x256 after its resize and crop (verified over mini's 10 scenes). Each of the six
slots is a *virtual pinhole camera* at a real camera's centre, with that focal length, level,
at nuScenes' yaw (`yamls/detector.yaml`). Because the centre is shared, the resampling is a
pure rotation and needs no depth. It is one precomputed `grid_sample` lookup per slot that
undistorts the fisheye and rescales in one step (`geometry/virtual_camera.py`). Each slot
samples the real camera that sees it nearest its optical axis. CAM_FRONT comes from the
windshield camera, which sits 1.38 m high, near nuScenes' 1.5 m, rather than 0.79 m for the
bumper fisheye. The matrices fed to the network describe the virtual cameras.

**Time.** The four fisheyes are captured together, and a keyframe's time and pose are theirs.
The windshield camera is up to ~30 ms off. Its matrix uses the ego pose at its own capture
time (frames.csv), expressed at the keyframe time:

    T_ref(t0) <- cam(ti) = T_ref<-ego · T_ego(t0)<-world · T_world<-ego(ti) · T_ego<-cam

At 15 m/s, 30 ms is 45 cm. The query memory is moved between frames with T_ref(t1)<-ref(t0)
from the same poses, and aged by the real elapsed time (keyframes are 65-270 ms apart).
The network was trained on frames ~0.5 s apart, so keyframes are dealt in turn to 5 memories
(`--streams 5`). Each memory then sees its usual rate, and every keyframe is still detected.

**Checks** (scripts, each writing a figure, video or score):
1. nuScenes: the port's camera matrices equal the official ones (7.5e-8 relative), and its
   score equals the official one (`run_nuscenes.py`, `make_video.py` with labelled boxes).
2. nuScenes through the vehicle's path: virtual cameras with an identity lookup give the
   same score, and the nominal slots cost 0.001 mAP (`run_nuscenes_virtual.py`).
3. Vehicle: a top view of the ground from the calibration alone. Lane lines must be straight
   across the camera seams, and logged and our boxes must sit on their tyres (`ground_view.py`).
4. Vehicle: our and the logged boxes drawn on all five cameras (`view_snippet.py`).
5. Parked cars in the world frame must stay put over time (static jitter): **not built**.

## 4. Execution and the GPU

One loop on the main thread, per keyframe (`scripts/run_snippet.py`):

| stage | function | shape | dtype | units | frame |
|---|---|---|---|---|---|
| decode | `birmingham.VideoReader.array` (ffmpeg pipe) | 4 videos: 3 fisheyes + windshield, H x W x 3 | uint8 | px | image |
| upload, resample | `F.grid_sample` with the precomputed grids | 6 x 3 x 256 x 704 | float32 | 0-255 | virtual camera |
| dashboard fill, normalize | `dashboard_masks`, `preprocess.prepare_images` | 6 x 3 x 256 x 704 | float32 | normalized | virtual camera |
| matrices | `preprocess.camera_inputs` (CPU, float64) | 6 x 4 x 4 | float32 on GPU | m -> px | ref -> virtual image |
| memory, network, decode | `streampetr.stream.Stream.__call__` | <= 300 x 9 boxes | float32 | m, rad, m/s | ref |
| ego rows | `ego_boxes.to_ego_rows` | N rows | float64 | m, rad, m/s | ego |

Tensors stay on the GPU from upload to decoded boxes. The only GPU -> CPU copy is the 300
decoded boxes.

**Not built:** the threaded pipeline (video decode workers, a preprocessing thread on its
own CUDA stream with pinned memory, bounded queues). Decode (25 ms) and GPU work (167 ms) run
one after the other, so the frame time is their sum. On MPS, with one command queue, threads
would hide only the decode and the writing (inferred).

## 5. Evaluation against the vehicle's logged detections

The log is treated as a second, imperfect detector, not ground truth (`app/eval/logged.py`).
- **Agreement:** greedy BEV centre-distance matching per keyframe and class (nuScenes'
  rule: ours in descending score take the nearest free logged box), at 2 m and 4 m, by range
  bucket (0-10, 10-20, 20-30, 30-50 m): logged boxes we also find, our boxes the log also has.
- **Discrepancies on matches:** range error (along the ray from the ego) and lateral error,
  by range bucket and by direction from the ego; size ratios; heading difference with
  > 150 deg flips counted separately; speed difference.
- **Stability: not built.** Track flicker (gaps, id switches) and static jitter (the
  world-frame spread of objects slower than 0.5 m/s), for both systems.
- **Who was right: not built.** A random sample of disagreements per category, each
  labelled by hand from the video (ours right / log right / both wrong / unclear), giving a
  rough precision for each system.

## 6. Deployment

Measured: per-frame time on an Apple M3 (MPS, fp32), decode and GPU work separately, median
and p95 (`summary.yaml` of a run). The GPU time includes the copy of the boxes to the CPU, so
the work is synchronized when the clock stops.

**Not built:** ONNX export of the per-frame network, with the query memory as explicit
inputs and outputs so the streaming state is outside the graph, checked against PyTorch with
ONNX Runtime; TensorRT FP16 (needs an NVIDIA GPU).

Path to 10-20 Hz on an embedded GPU (Orin-class), inferred: TensorRT FP16 / INT8, fewer
queries, a lighter backbone, image features at one scale, the resampling folded into the
camera ISP, and decode on the hardware video decoder overlapped with the network.
