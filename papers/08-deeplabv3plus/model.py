"""
DeepLabv3+ (Chen et al., 2018)
"Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation"

From-scratch PyTorch implementation of DeepLabv3+ with Atrous Spatial 
Pyramid Pooling (ASPP), configurable dilation rates, and Decoder module ablations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super(ASPPConv, self).__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(ASPPPooling, self).__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels, atrous_rates=[6, 12, 18], out_channels=256):
        super(ASPP, self).__init__()
        modules = []
        # 1x1 Conv
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))

        # Atrous Convs
        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        # Image Pooling
        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)

class DeepLabv3Plus(nn.Module):
    """
    DeepLabv3+ Architecture:
    Atrous Backbone -> ASPP -> Decoder Module -> Final Output
    Supports ASPP dilation rate selection and Decoder module bypass.
    """
    def __init__(self, num_classes=21, atrous_rates=[6, 12, 18], use_decoder=True):
        super(DeepLabv3Plus, self).__init__()
        self.use_decoder = use_decoder

        # Backbone Feature Extractor
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        ) # Low-level features: (B, 64, H/2, W/2)

        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 512, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        ) # High-level features: (B, 512, H/8, W/8)

        # ASPP Head
        self.aspp = ASPP(in_channels=512, atrous_rates=atrous_rates, out_channels=256)

        if use_decoder:
            # Decoder Module
            self.low_level_proj = nn.Sequential(
                nn.Conv2d(64, 48, 1, bias=False),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True)
            )

            self.decoder_conv = nn.Sequential(
                nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )

        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        input_size = x.shape[-2:]

        low_level = self.layer1(x)
        high_level = self.layer2(low_level)

        aspp_out = self.aspp(high_level)

        if self.use_decoder:
            # Upsample ASPP features by 4x to match low-level feature map
            aspp_up = F.interpolate(aspp_out, size=low_level.shape[-2:], mode='bilinear', align_corners=False)
            low_level_feat = self.low_level_proj(low_level)
            decoder_in = torch.cat([aspp_up, low_level_feat], dim=1)
            dec_out = self.decoder_conv(decoder_in)
            logits = self.classifier(dec_out)
        else:
            # Naive upsampling directly from ASPP
            logits = self.classifier(aspp_out)

        # Final upsample to original image resolution
        output = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)
        return output

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    dummy = torch.randn(2, 3, 216, 216)
    model = DeepLabv3Plus(num_classes=21, atrous_rates=[6, 12, 18], use_decoder=True)
    out = model(dummy)
    print(f"DeepLabv3+ Output Shape: {out.shape}")
    print(f"Total Parameters: {get_parameter_count(model):,}")
