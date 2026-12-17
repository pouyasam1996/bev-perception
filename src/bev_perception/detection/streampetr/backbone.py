"""ResNet-50 image backbone (official: mmdet ResNet, depth 50, style 'pytorch', frozen BN,
out_indices (2, 3)). torchvision's ResNet-50 has the same layers and parameter names
(stride on the 3x3 conv, as mmdet's 'pytorch' style), so the weights load directly."""

import torch
from torch import nn
from torchvision.models import resnet50


class ResNet50(nn.Module):
    """Goal: stride-16 and stride-32 feature maps of a batch of images.

    Input: (N, 3, H, W) float32, normalized RGB. Output: (C4, C5) with shapes
    (N, 1024, H/16, W/16) and (N, 2048, H/32, W/32). Batch norm always uses its stored
    statistics (the official one is frozen, norm_eval=True); call .eval()."""

    def __init__(self):
        super().__init__()
        trunk = resnet50(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = (
            trunk.conv1,
            trunk.bn1,
            trunk.relu,
            trunk.maxpool,
        )
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            trunk.layer1,
            trunk.layer2,
            trunk.layer3,
            trunk.layer4,
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        c4 = self.layer3(self.layer2(self.layer1(x)))
        return c4, self.layer4(c4)
