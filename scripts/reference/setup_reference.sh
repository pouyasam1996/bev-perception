#!/usr/bin/env bash
# Build the official StreamPETR code (thirdparty/StreamPETR) on this machine, CPU only, in its
# own environment (.venv-reference), so the port in src/ can be compared with it tensor by tensor.
#
#   bash scripts/reference/setup_reference.sh
#
# Versions follow thirdparty/StreamPETR/docs/setup.md (mmcv-full 1.6.0, mmdet 2.28.2,
# mmsegmentation 0.30.0, mmdet3d v1.0.0rc6), with two changes forced by an Apple-silicon Mac:
#   - torch 1.13.1 CPU instead of 1.9.0+cu111 (the oldest torch with macOS arm64 wheels);
#   - flash-attn is CUDA only: scripts/reference/flash_attn/ stands in for it with the same
#     math in plain torch (fp32). mmcv-full and mmdet3d are compiled without CUDA.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
VENV=$ROOT/.venv-reference

git submodule update --init thirdparty/StreamPETR thirdparty/mmdetection3d
# StreamPETR's configs find mmdet3d's base configs at <StreamPETR>/mmdetection3d
ln -sfn ../mmdetection3d thirdparty/StreamPETR/mmdetection3d

uv venv --python 3.8 "$VENV"
# constraints.txt holds torch / torchvision / numpy fixed for every install: mmcv's compiled
# ops only load with the exact torch they were built against, and later packages (timm,
# fvcore) would otherwise upgrade it.
PIP="uv pip install --python $VENV/bin/python -c $ROOT/scripts/reference/constraints.txt"
$PIP torch torchvision numpy "setuptools<70" wheel ninja \
     "einops==0.6.1" "yapf==0.40.1" "opencv-python-headless==4.8.1.78"
# mmcv-full with its C++ ops built for the CPU (no prebuilt macOS arm64 wheels exist)
MMCV_WITH_OPS=1 FORCE_CUDA=0 MAX_JOBS=8 $PIP --no-build-isolation "mmcv-full==1.6.0"
$PIP "mmdet==2.28.2" "mmsegmentation==0.30.0"
# mmdet3d's runtime requirements, except numba 0.53 (its llvmlite has no arm64 build): 0.58.1
# is the newest numba for Python 3.8 and is used only by mmdet3d's LiDAR / KITTI helpers.
$PIP "numba==0.58.1" lyft_dataset_sdk "networkx>=2.2,<2.3" nuscenes-devkit plyfile \
     scikit-image tensorboard "trimesh>=2.35.39,<2.35.40"
# imported by StreamPETR's plugin at import time
$PIP fvcore "timm==0.9.12" ipython
# mmdet3d from the submodule, without re-resolving its pins; CUDA ops are skipped
(cd thirdparty/mmdetection3d && FORCE_CUDA=0 $PIP --no-build-isolation --no-deps -e .)
# StreamPETR imports flash_attn at import time: use the plain-torch stand-in
echo "$ROOT/scripts/reference" > "$VENV/lib/python3.8/site-packages/reference_shims.pth"
echo "reference environment ready: $VENV"
