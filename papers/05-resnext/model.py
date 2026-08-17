"""
ResNeXt (Xie et al., 2016)
"Aggregated Residual Transformations for Deep Neural Networks"

From-scratch PyTorch implementation of ResNeXt bottleneck blocks with 
configurable cardinality (C) and base width (d) for parameter-matched ablations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNeXtBlock(nn.Module):
    expansion = 2

    def __init__(self, in_planes, planes, cardinality=32, base_width=4, stride=1):
        super(ResNeXtBlock, self).__init__()
        # Calculate internal group width D
        D = int(planes * (base_width / 64.0)) * cardinality
        self.cardinality = cardinality

        # 1x1 conv (compress)
        self.conv1 = nn.Conv2d(in_planes, D, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(D)

        # 3x3 grouped conv (aggregated transformations)
        self.conv2 = nn.Conv2d(D, D, kernel_size=3, stride=stride, padding=1, groups=cardinality, bias=False)
        self.bn2 = nn.BatchNorm2d(D)

        # 1x1 conv (expand back)
        self.conv3 = nn.Conv2d(D, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNeXt(nn.Module):
    """
    ResNeXt Architecture:
    Varying cardinality C and base width d at matched parameter capacity.
    """
    def __init__(self, num_blocks=[3, 3, 3], num_classes=100, cardinality=32, base_width=4):
        super(ResNeXt, self).__init__()
        self.in_planes = 64
        self.cardinality = cardinality
        self.base_width = base_width

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(128, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(256, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(512, num_blocks[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * ResNeXtBlock.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResNeXtBlock(self.in_planes, planes, self.cardinality, self.base_width, s))
            self.in_planes = planes * ResNeXtBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)
        return out

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    dummy = torch.randn(2, 3, 32, 32)
    m_32x4d = ResNeXt(cardinality=32, base_width=4)
    m_8x16d = ResNeXt(cardinality=8, base_width=16)
    m_1x64d = ResNeXt(cardinality=1, base_width=64)

    print(f"ResNeXt 32x4d Params: {get_parameter_count(m_32x4d):,}")
    print(f"ResNeXt 8x16d Params: {get_parameter_count(m_8x16d):,}")
    print(f"ResNeXt 1x64d Params: {get_parameter_count(m_1x64d):,}")
