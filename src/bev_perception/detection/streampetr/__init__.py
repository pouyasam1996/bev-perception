"""StreamPETR, inference only, in plain PyTorch (no mmcv / mmdet3d / flash-attn), loading the
published checkpoint. Official code: thirdparty/StreamPETR (reference, never imported).

Order of execution for one multi-camera frame (model.py):
  backbone.py     ResNet-50 -> stride-16 and stride-32 feature maps
  neck.py         CPFPN: one 256-channel stride-16 map per camera
  memory.py       carry last frame's memory into this frame (ego motion, ages) or reset it
  head.py         3D position embedding, queries (learned + from memory), decoder.py,
                  class scores and boxes, new memory
  decode.py       best (query, class) pairs -> boxes, scores, labels

layers.py holds the small pieces shared by the head: positional encodings, MLN, SE gate.
checkpoint.py maps the official checkpoint's names onto these modules and checks every one.
"""
