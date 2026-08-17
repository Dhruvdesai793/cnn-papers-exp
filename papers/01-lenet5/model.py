"""
LeNet-5 (LeCun et al., 1998)
"Gradient-Based Learning Applied to Document Recognition"

Implementation from scratch in PyTorch with configurable activation functions 
and pooling mechanisms for ablation studies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet5(nn.Module):
    """
    LeNet-5 Architecture:
    Input: (B, 1, 28, 28) or (B, 1, 32, 32)
    C1: Conv 5x5, out_channels=6, padding=2 -> (B, 6, 28, 28)
    S2: Avg/Max Pool 2x2, stride=2 -> (B, 6, 14, 14)
    C3: Conv 5x5, out_channels=16 -> (B, 16, 10, 10)
    S4: Avg/Max Pool 2x2, stride=2 -> (B, 16, 5, 5)
    C5: Conv 5x5, out_channels=120 -> (B, 120, 1, 1)
    F6: Linear 120 -> 84
    Output: Linear 84 -> 10
    """
    def __init__(self, num_classes=10, activation='tanh', pooling='avg'):
        super(LeNet5, self).__init__()
        self.activation_name = activation.lower()
        self.pooling_name = pooling.lower()

        # Activation selector
        if self.activation_name == 'tanh':
            self.act = nn.Tanh()
        elif self.activation_name == 'relu':
            self.act = nn.ReLU()
        elif self.activation_name == 'sigmoid':
            self.act = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        # Pooling selector
        if self.pooling_name == 'avg':
            self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        elif self.pooling_name == 'max':
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")

        # Feature Extractor
        self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2)
        self.c3 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
        self.c5 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=5, stride=1)

        # Classifier
        self.f6 = nn.Linear(120, 84)
        self.output = nn.Linear(84, num_classes)

    def forward(self, x):
        # Input shape: (B, 1, 28, 28)
        x = self.c1(x)
        x = self.act(x)
        x = self.pool(x)       # (B, 6, 14, 14)

        x = self.c3(x)
        x = self.act(x)
        x = self.pool(x)       # (B, 16, 5, 5)

        x = self.c5(x)
        x = self.act(x)        # (B, 120, 1, 1)

        x = torch.flatten(x, 1) # (B, 120)

        x = self.f6(x)
        x = self.act(x)        # (B, 84)

        logits = self.output(x) # (B, 10)
        return logits

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    dummy_input = torch.randn(4, 1, 28, 28)
    model = LeNet5(activation='tanh', pooling='avg')
    out = model(dummy_input)
    print(f"LeNet-5 Output Shape: {out.shape}")
    print(f"Total Trainable Parameters: {get_parameter_count(model):,}")
