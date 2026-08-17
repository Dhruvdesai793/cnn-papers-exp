"""
U-Net (Ronneberger et al., 2015)
"Convolutional Networks for Biomedical Image Segmentation"

From-scratch PyTorch implementation of U-Net with configurable 
encoder architectures (plain DoubleConv vs ResNet blocks) 
and skip connection merge strategies (Concatenation vs Addition).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class ResNetEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResNetEncoderBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        res = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += res
        return F.relu(out)

class UNet(nn.Module):
    """
    U-Net Architecture:
    Contracting path (Encoder) -> Bottleneck -> Expanding path (Decoder) + Skip Connections
    """
    def __init__(self, in_channels=3, out_channels=1, encoder_type='plain', skip_merge='concat'):
        super(UNet, self).__init__()
        self.encoder_type = encoder_type
        self.skip_merge = skip_merge

        EncBlock = DoubleConv if encoder_type == 'plain' else ResNetEncoderBlock

        # Encoder
        self.enc1 = EncBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = EncBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = EncBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)

        # Decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512 if skip_merge == 'concat' else 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256 if skip_merge == 'concat' else 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128 if skip_merge == 'concat' else 64, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        # Bottleneck
        b = self.bottleneck(self.pool3(e3))

        # Decoder 3
        d3 = self.up3(b)
        if self.skip_merge == 'concat':
            d3 = torch.cat([e3, d3], dim=1)
        else:
            d3 = e3 + d3
        d3 = self.dec3(d3)

        # Decoder 2
        d2 = self.up2(d3)
        if self.skip_merge == 'concat':
            d2 = torch.cat([e2, d2], dim=1)
        else:
            d2 = e2 + d2
        d2 = self.dec2(d2)

        # Decoder 1
        d1 = self.up1(d2)
        if self.skip_merge == 'concat':
            d1 = torch.cat([e1, d1], dim=1)
        else:
            d1 = e1 + d1
        d1 = self.dec1(d1)

        out = self.final_conv(d1)
        return out

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    dummy = torch.randn(2, 3, 128, 128)
    u_plain = UNet(encoder_type='plain', skip_merge='concat')
    u_res = UNet(encoder_type='resnet', skip_merge='concat')
    u_add = UNet(encoder_type='plain', skip_merge='add')

    print(f"U-Net Output Shape: {u_plain(dummy).shape}")
    print(f"U-Net Plain Params: {get_parameter_count(u_plain):,}")
    print(f"U-Net ResNet Enc Params: {get_parameter_count(u_res):,}")
    print(f"U-Net Add Merge Params: {get_parameter_count(u_add):,}")
