"""
ResNet (He et al., 2015)
"Deep Residual Learning for Image Recognition"

From-scratch PyTorch implementation of ResNet-18 and Plain Net 
for residual connection and shortcut type ablation studies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, use_residual=True, shortcut_type='identity'):
        super(BasicBlock, self).__init__()
        self.use_residual = use_residual
        self.shortcut_type = shortcut_type

        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            if shortcut_type == 'projection':
                # Option B: 1x1 conv projection shortcut
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(self.expansion * planes)
                )
            else:
                # Option A: Zero-padding / identity shortcut
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(self.expansion * planes)
                )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_residual:
            out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(nn.Module):
    """
    ResNet-18 Architecture:
    Input: (B, 3, 32, 32) or (B, 3, 64, 64)
    Conv1 -> Layer1 (2 blocks) -> Layer2 (2 blocks) -> Layer3 (2 blocks) -> Layer4 (2 blocks) -> AvgPool -> FC
    """
    def __init__(self, block, num_blocks, num_classes=10, use_residual=True, shortcut_type='projection'):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.use_residual = use_residual
        self.shortcut_type = shortcut_type

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, self.use_residual, self.shortcut_type))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)
        return out

def ResNet18(num_classes=10, use_residual=True, shortcut_type='projection'):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, use_residual=use_residual, shortcut_type=shortcut_type)

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    dummy = torch.randn(2, 3, 32, 32)
    resnet = ResNet18(use_residual=True)
    plain = ResNet18(use_residual=False)
    print(f"ResNet-18 Output Shape: {resnet(dummy).shape}")
    print(f"ResNet-18 Params: {get_parameter_count(resnet):,}")
    print(f"PlainNet-18 Params: {get_parameter_count(plain):,}")
