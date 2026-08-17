"""
VGGNet (Simonyan & Zisserman, 2014)
"Very Deep Convolutional Networks for Large-Scale Image Recognition"

Modular PyTorch implementation supporting VGG11, VGG16, VGG19 and 
kernel size ablations (stacked 3x3 vs single 5x5/7x7 kernels).
"""

import torch
import torch.nn as nn

# Standard VGG configurations (number of channels or 'M' for MaxPool)
VGG_CONFIGS = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}

class VGG(nn.Module):
    """
    VGG Architecture:
    Supports depth variants (VGG11, VGG16, VGG19) and kernel size ablations.
    """
    def __init__(self, vgg_name='VGG16', num_classes=100, use_batch_norm=True, override_kernel_size=3):
        super(VGG, self).__init__()
        self.vgg_name = vgg_name
        self.override_kernel = override_kernel_size
        self.use_bn = use_batch_norm

        self.features = self._make_layers(VGG_CONFIGS[vgg_name])
        self.avgpool = nn.AdaptiveAvgPool2d((2, 2))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 2 * 2, 4096),
            nn.ReLU(True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )

    def _make_layers(self, config):
        layers = []
        in_channels = 3
        k = self.override_kernel
        padding = k // 2

        for x in config:
            if x == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                conv2d = nn.Conv2d(in_channels, x, kernel_size=k, padding=padding)
                if self.use_bn:
                    layers.extend([conv2d, nn.BatchNorm2d(x), nn.ReLU(inplace=True)])
                else:
                    layers.extend([conv2d, nn.ReLU(inplace=True)])
                in_channels = x
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    dummy = torch.randn(2, 3, 64, 64)
    model11 = VGG('VGG11', num_classes=100)
    model16 = VGG('VGG16', num_classes=100)
    model19 = VGG('VGG19', num_classes=100)
    print(f"VGG11 Params: {get_parameter_count(model11):,}")
    print(f"VGG16 Params: {get_parameter_count(model16):,}")
    print(f"VGG19 Params: {get_parameter_count(model19):,}")
