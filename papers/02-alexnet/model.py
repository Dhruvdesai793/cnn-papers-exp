"""
AlexNet (Krizhevsky et al., 2012)
"ImageNet Classification with Deep Convolutional Neural Networks"

From-scratch implementation in PyTorch with configurable LRN and Dropout.
"""

import torch
import torch.nn as nn

class AlexNet(nn.Module):
    """
    AlexNet Architecture (adapted for 64x64 inputs):
    Input: (B, 3, 64, 64)
    Conv1: (in=3, out=64, k=11, s=2, p=2) -> (B, 64, 28, 28)
    MaxPool: (k=3, s=2) -> (B, 64, 13, 13)
    Conv2: (in=64, out=192, k=5, p=2) -> (B, 192, 13, 13)
    MaxPool: (k=3, s=2) -> (B, 192, 6, 6)
    Conv3: (in=192, out=384, k=3, p=1) -> (B, 384, 6, 6)
    Conv4: (in=384, out=256, k=3, p=1) -> (B, 256, 6, 6)
    Conv5: (in=256, out=256, k=3, p=1) -> (B, 256, 6, 6)
    MaxPool: (k=3, s=2) -> (B, 256, 2, 2)
    AdaptiveAvgPool: (2, 2) -> (B, 256, 2, 2)
    FC1: 256*2*2 = 1024 -> 4096
    FC2: 4096 -> 4096
    FC3: 4096 -> num_classes
    """
    def __init__(self, num_classes=10, dropout_rate=0.5, use_lrn=True):
        super(AlexNet, self).__init__()
        self.use_lrn = use_lrn
        self.dropout_rate = dropout_rate

        self.lrn = nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0)

        # Feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=2, padding=2), # (64, 28, 28)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                 # (64, 13, 13)

            nn.Conv2d(64, 192, kernel_size=5, padding=2),          # (192, 13, 13)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                 # (192, 6, 6)

            nn.Conv2d(192, 384, kernel_size=3, padding=1),         # (384, 6, 6)
            nn.ReLU(inplace=True),

            nn.Conv2d(384, 256, kernel_size=3, padding=1),         # (256, 6, 6)
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),         # (256, 6, 6)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                 # (256, 2, 2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((2, 2))

        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(256 * 2 * 2, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        # Layer 1
        x = self.features[0](x) # Conv1
        x = self.features[1](x) # ReLU
        if self.use_lrn:
            x = self.lrn(x)
        x = self.features[2](x) # MaxPool

        # Layer 2
        x = self.features[3](x) # Conv2
        x = self.features[4](x) # ReLU
        if self.use_lrn:
            x = self.lrn(x)
        x = self.features[5](x) # MaxPool

        # Remaining Conv layers
        for layer in self.features[6:]:
            x = layer(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    dummy = torch.randn(2, 3, 64, 64)
    model = AlexNet(num_classes=10, dropout_rate=0.5, use_lrn=True)
    out = model(dummy)
    print(f"AlexNet Output Shape: {out.shape}")
    print(f"Total Parameters: {get_parameter_count(model):,}")
