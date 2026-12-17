"""Run the OFFICIAL StreamPETR on nuScenes v1.0-mini val (CPU) and score it with the official
evaluator, as tools/test.py would on a GPU machine. Reference environment only:

  .venv-reference/bin/python scripts/reference/run_official_nuscenes.py

Needs <BEV_DATA_ROOT or data>/nuscenes (v1.0-mini). Creates StreamPETR's info files there if
missing (its own tools/create_data_nusc.py code). Writes <data>/reference/nuscenes_mini_official/:
  results_nusc.json      detections in nuScenes' submission format (world frame)
  metrics_summary.json   nuScenes detection metrics (mAP, NDS, per class)
  inputs.npz             per sample: lidar2img, timestamp, ego_pose; for the first 3 samples
                         also the preprocessed images (to compare the data pipeline)

As dump_reference.py: fp32 attention on the CPU in place of flash-attn's fp16 on CUDA.
Python 3.8 syntax.
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_reference import CHECKPOINT, CONFIG, DATA_ROOT, STREAMPETR, build_model

NUSCENES = (DATA_ROOT / "nuscenes").resolve()
OUT = (DATA_ROOT / "reference" / "nuscenes_mini_official").resolve()
KEEP_IMAGES = 3


def main():
    torch.set_grad_enabled(False)
    model = build_model()  # also puts StreamPETR on sys.path and chdirs there
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.datasets import build_dataset
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    if not (NUSCENES / "nuscenes2d_temporal_infos_val.pkl").exists():
        sys.path.insert(0, str(STREAMPETR / "tools"))
        from data_converter import nuscenes_converter

        nuscenes_converter.create_nuscenes_infos(
            str(NUSCENES) + "/", "nuscenes2d", version="v1.0-mini", max_sweeps=10
        )

    cfg = Config.fromfile(str(CONFIG))
    test = cfg.data.test
    test.data_root = str(NUSCENES) + "/"
    test.ann_file = str(NUSCENES / "nuscenes2d_temporal_infos_val.pkl")
    test.test_mode = True
    dataset = build_dataset(test)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    kept = {}
    original = model.simple_test

    def simple_test(img_metas, **data):
        k = len(kept.get("timestamp", []))
        for key in ("lidar2img", "intrinsics", "ego_pose", "timestamp"):
            kept.setdefault(key, []).append(data[key][0].numpy().copy())
        kept.setdefault("scene", []).append(img_metas[0]["scene_token"])
        if k < KEEP_IMAGES:
            kept[f"images{k}"] = data["img"][0].numpy().copy()
        return original(img_metas, **data)

    model.simple_test = simple_test
    parallel = MMDataParallel(model)  # CPU: no device ids
    results = []
    for k, data in enumerate(loader):
        results.extend(parallel(return_loss=False, rescale=True, **data))
        if k % 20 == 0:
            print(f"sample {k}/{len(dataset)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(STREAMPETR)
    metrics = dataset.evaluate(results, jsonfile_prefix=str(OUT))
    for name in ("pts_bbox_NuScenes/mAP", "pts_bbox_NuScenes/NDS"):
        print(name, metrics[name])
    np.savez_compressed(
        OUT / "inputs.npz",
        lidar2img=np.stack(kept["lidar2img"]),
        intrinsics=np.stack(kept["intrinsics"]),
        ego_pose=np.stack(kept["ego_pose"]),
        timestamp=np.stack(kept["timestamp"]),
        scene=np.array(kept["scene"]),
        **{k: v for k, v in kept.items() if k.startswith("images")},
    )
    print("saved", OUT, "checkpoint", CHECKPOINT.name)


if __name__ == "__main__":
    main()
