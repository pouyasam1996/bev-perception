# Camera-only 3D perception on the Birmingham test vehicle

**Summary.** StreamPETR (ResNet-50, nuScenes weights, not fine-tuned), ported to plain PyTorch and shown equal to the official code, runs on the vehicle through virtual pinhole cameras resampled from its fisheye and windshield cameras. Against the vehicle's logged detections, used as a noisy reference, it finds 74–83 % of logged vehicles within 30 m but only 23 % at 30–50 m. Within 10 m, 97 % of our vehicle boxes are also in the log. Its main weaknesses are depth at range (median −1.3 m at 30–50 m), false "construction vehicles" on hedges and walls, and possibly missed pedestrians close to the car. It takes 167 ms per frame on an Apple M3 GPU, i.e. about 5 Hz. **Not done within the time budget:** the temporal-stability metrics, the hand-labelled "who was right" sample, an image gallery of failures, and the ONNX/TensorRT export. They are described as plans below, not results.

## 1. Model and training data

**StreamPETR** was chosen over BEVFormer and BEVDet/BEVDepth because it has no custom GPU operators: the same code runs on the Mac GPU and on CUDA, and it should export without plugins. A camera enters the network only through its image-to-reference matrix, so a new rig needs new matrices and resampled images, not retraining. Its query memory, carried across frames with the ego motion, gives velocities. **Training data: nuScenes**, through the published checkpoint. It is the largest public multi-camera set with 3D boxes and velocities. Its 10 classes are mapped to vehicle (car, truck, bus, trailer, construction vehicle), pedestrian, and cyclist (bicycle, motorcycle). **What I changed:** the official code needs mmcv's CUDA operators, so I ported the network (backbone, neck, head, memory) to plain PyTorch. On a fixed 4-frame input, stage by stage against the official code, the largest differences are 2e-4 on the class logits and 4e-3 m on the boxes. On nuScenes mini val, both score **mAP 0.4473, NDS 0.4837** with the official evaluator.

## 2. Adapting it to the vehicle

| differs from nuScenes | what was done | how it was checked |
|---|---|---|
| Lenses: four 196° Kannala-Brandt fisheyes and a 120° windshield camera | Six virtual pinhole cameras: level, each at a real camera's centre, at nuScenes' yaw and focal length (≈555 px at 704×256). Because the centre is shared, resampling is a pure rotation and needs no depth: one precomputed `grid_sample` per slot. | The same path on nuScenes with an identity lookup gives mAP 0.4432 (port: 0.4432). The nominal level slots cost 0.001 mAP. |
| Mounts: fisheyes 0.8–1.1 m high, pitched 21–30° down (nuScenes ≈1.5 m) | The front slot is taken from the windshield camera (1.38 m), not the bumper fisheye. | Share of logged vehicles we find at 2 m: 0.40 → 0.66 (with the next row). |
| Ego frame: origin mid-wheelbase on the ground (nuScenes: rear axle) | The model's reference frame sits where nuScenes puts it (1.84 m up). One fixed transform maps boxes into the vehicle's ego frame. | A top view of the ground built from the calibration alone: lane lines cross the camera seams within 10–30 cm. A nearby car's tyres sit within 0.15 m of its logged box. |
| Timing: keyframes 65–270 ms apart, snapped to fisheye frames. The windshield camera is up to 30 ms off, and its video starts 4–5 s early. | Times come from frames.csv, not from the video timestamps. The windshield matrix uses the RTK pose at its own capture time (30 ms at 15 m/s is 45 cm). The memory is moved by the RTK relative pose and aged by the real time step. Keyframes are dealt in turn to 5 memories, so each memory sees the ≈0.5 s spacing it was trained on. | Boxes drawn on all five cameras next to a top view. A world-frame check of static objects is **not built**. |
| The dashboard covers the bottom ≈11 % of the windshield view | It is found from frames where the car moves (when the car waits, the road is still too) and filled with the normalization mean. Filling it with black still produced the phantom. | Phantom "bus" ≈6 m ahead: 530 boxes → 1 over the three snippets. |

## 3. Evaluation against the logged detections

Setup: 3 snippets × 60 s, 1796 keyframes. Our boxes have score ≥ 0.4, and both sides are cut at 50 m. Matching is greedy by BEV centre distance per keyframe and class, at 2 m (4 m in brackets).

| class, range | logged | ours | logged boxes we find | our boxes the log has |
|---|---:|---:|---:|---:|
| vehicle 0–10 m | 2828 | 2039 | 0.74 (0.74) | 0.97 (0.97) |
| vehicle 10–20 m | 3247 | 5021 | 0.83 (0.85) | 0.56 (0.58) |
| vehicle 20–30 m | 1295 | 3831 | 0.78 (0.90) | 0.28 (0.33) |
| vehicle 30–50 m | 1978 | 3700 | 0.23 (0.36) | 0.11 (0.16) |
| pedestrian 0–10 m / all | 157 / 822 | 47 / 1496 | 0.27 / 0.39 | 0.79 / 0.22 |

**On matched vehicles (4 m):** the range error, ours − logged, has a median of +0.48 m at 0–10 m, +0.16 m at 10–20 m, −0.46 m at 20–30 m and −1.29 m at 30–50 m. The median lateral error is 0.16–0.33 m. As a share of range, the error is +1.0 % ahead (windshield camera), +8.6 % to the side and −6.5 % behind, where the views come from the fisheyes. Our boxes are 10–13 % larger than the logged ones, but the log is itself small for known cars (a BMW 3-series logged at 4.3 m). Headings: median difference 3.4°, with 8.8 % flipped (> 150°). Speeds: median difference 0.00 m/s.

**Reading the table.** "Our boxes the log has" is not precision. On the video, the log misses most parked cars in a lot (snippet 03, keyframe 279) while boxing moving traffic 60 m away. The log has no cyclist within 50 m (its only cyclist track is 58–69 m away), so cyclists cannot be evaluated. **Who was right** was judged only on the examples I watched, not on a random sample, so I cannot give a precision for either system. My best estimate (inferred): within 10 m the two agree. At 10–30 m, most disagreements are parked cars the log misses plus our construction-vehicle false positives. At 30–50 m the log is probably the better system, since we are near the end of the model's 61 m depth range. **Temporal stability is not measured.** Our output has no track ids, so flicker needs an association step first. The plan for static jitter is the world-frame spread of matched objects slower than 0.5 m/s, for both systems.

## 4. Failure analysis

| # | category | evidence (final run unless stated) | planner impact |
|---|---|---|---|
| 1 | Miss: pedestrians near the car | Within 10 m the log has 157 pedestrians and we have 47; we find 27 % of the logged ones. **Not yet checked on video.** | **Highest.** No time to react, and our weakest number. |
| 2 | False positive carried by memory | A phantom cyclist ≈3 m to our right lasted ≈30 keyframes in an earlier run (snippet 02, keyframes 267–474). In the final run it crosses the cut once (snippet 02, keyframe 324, score 0.40). | **High.** Close and persistent, so it can cause hard braking, and temporal filtering does not remove it. |
| 3 | False positive: "construction vehicle" on hedges and walls | 2012 boxes, 12 % of ours, up to 8 in one keyframe (snippet 02). Seen on video in an earlier run. | Medium. Mostly off the road, but a phantom obstacle if it lands in the drivable area. |
| 4 | Depth error | −1.3 m median at 30–50 m. +8.6 % of range to the side. +0.5 m near the car, of which calibration explains only 0.15–0.3 m; per-car errors are ±1 m with mixed signs, i.e. monocular depth. | Medium at range (−1.3 m at 40 m is 3 %). Near-range lateral error matters more, for cut-ins. |
| 5 | Heading flip | 8.8 % of matched vehicles are flipped; not yet attributed to either system. | High for moving cars (reversed predicted motion), harmless for parked ones. |
| 6 | Duplicates across camera seams (the **log**) | 1013 logged vehicle pairs less than 1.5 m apart, each with two different track ids, all in the front half and mostly 0–45° to the left. One was seen on video (snippet 03, keyframe 200, ids 234 and 51). We have 128 such pairs, 19 % of them within 10° of a seam (33 % expected by chance). | Low to medium. Extra agents, and prediction may merge or swerve them. |
| 7 | Miss: parked cars (the **log**) | Seen on video, snippet 03, keyframe 279. | Medium. Doors open and cars pull out. |
| 8 | Phantom from the dashboard (fixed) | 530 boxes → 1 after the fill. | Was high: a still obstacle 6 m ahead. |

The failures that matter most to a planner are **1 and 2**: errors close to the car, where there is no time to recover. A miss gives the planner nothing to avoid. A persistent phantom makes it brake for nothing, and the memory carries it from frame to frame. Far depth errors matter least at urban speeds.

## 5. Deployment readiness

**Measured** on an Apple M3 GPU (MPS, fp32): upload, resampling, network and decode to the CPU take 167 ms median per six-view frame (p95 167–175 ms per snippet), plus 25 ms of video decode. The stages run one after the other, so the total is ≈5 Hz. **ONNX/TensorRT: not done.** The plan is to export the per-frame network with the query memory as explicit inputs and outputs, so the streaming state stays outside the graph. It would then be checked against PyTorch with ONNX Runtime, using the same stage-by-stage maximum differences used to check the port. **To reach 10–20 Hz on an Orin-class GPU:** TensorRT FP16, with INT8 for the backbone after calibration (the fp16 attention's effect on accuracy is not yet measured). Decode on the hardware video decoder, overlapped with inference through bounded queues and pinned memory. Keep the resampling a single remap, or move it into the camera ISP. If still short, use fewer queries or a smaller input.

## 6. Questions

**Domain gap and the first fix.** The gap is large enough to see but is not one number, since there are no labels. The geometry checks bound the calibration's share at 0.15–0.3 m, so most of the gap is in image formation and content. Depth depends on the view (fisheye-derived views at +8.6 % and −6.5 % against +1.0 % for the windshield view), there are construction-vehicle false positives on Michigan hedges and walls, and recall falls at range. First fix: fine-tune on images from this rig. Auto-label a few hours of fleet logs (not the snippets) with a larger offline model, audit a sample by hand, and train through the same virtual cameras. Augmenting camera height and pitch on nuScenes is a cheaper stopgap.

**A trustworthy validation set without human labels.** (1) Offline auto-labels from a large non-causal model that sees past and future frames and every camera, tracked and smoothed, plus lidar where any fleet car has it. (2) Agreement between independent sources (onboard log, offline model, radar) marks confident labels; disagreements go to a human queue. (3) Static-world consistency: parked cars must stay put across repeated drives through the same streets. (4) Humans audit a random sample, not only the disagreements, so each stratum (class, range, light, weather) has a measured label precision and recall, and the metrics carry error bars. Hold out by location and date.

**Detecting unreliable output at runtime, and the planner's response.** Watch the inputs: blocked, blurred or over-exposed cameras, dropped frames, timestamp skew, and calibration drift (e.g. lane lines that break at the seams). Watch the outputs: ego-motion-compensated static objects that move, tracks born or dying mid-field, disagreement between overlapping views or with radar, a score distribution away from nominal, and missed latency deadlines. The planner should never silently drop objects. It should widen the uncertainty for the affected sector, treat that sector as occupied/unknown, slow down and keep larger gaps. If the problem persists or covers the front, it should make a minimal-risk stop.

## Time and AI use

About 8 hours over 17–18 December. Claude Code (Anthropic) was used throughout: writing most of the code (port, adaptation, evaluation), running and inspecting experiments, and drafting the docs and this report.
