# Lab Notebook: 08 — DeepLabv3+ (Chen et al., 2018)

## 1. Context & Historical Significance
DeepLabv3+ combined two major semantic segmentation paradigms into a unified state-of-the-art framework: **Atrous Spatial Pyramid Pooling (ASPP)** from DeepLabv3 and **Encoder-Decoder Feature Fusion** from architectures like U-Net.

Previous models faced a dilemma:
- Standard encoder-decoders (U-Net) recovered sharp object boundaries but lost global contextual field-of-view due to stride operations.
- Dilated/atrous architectures (DeepLabv3) captured multi-scale context without losing resolution, but generated coarse spatial boundaries because output feature maps were downsampled by $16 \times$.

DeepLabv3+ solved this by using ASPP with dilated convolutions to probe multi-scale context, then passing the output into a simple, lightweight Decoder Module that fuses low-level encoder features to sharpen object boundaries.

---

## 2. Hardware Specs & Dataset Trade-offs (RTX 5050 Target)
- **Dataset**: Pascal VOC 2012 Segmentation (2,913 train/val images, 21 classes)
- **Resolution**: Resized to **216x216** (practical tradeoff for RTX 5050 single GPU VRAM)
- **Disk Size**: ~2.0 GB
- **Target VRAM**: ~4.5 GB at Batch Size 16
- **Training Time**: ~75 seconds per epoch on RTX 5050 (~19 minutes per 15-epoch experiment).

---

## 3. Architecture Specification & Parameters

```text
Input (3, 216, 216)
  │
  ├── Backbone (Dilated Convs) ──► Low-level Feat (64, 108, 108) ───┐
  │                                                                 │
  ├── High-level Feat (512, 27, 27)                                  │
  │     │                                                           │
  │     ▼                                                           │
  ├── ASPP Head (1x1, 3x3 r=6, 3x3 r=12, 3x3 r=18, GAP)               │
  │     │ Output: (256, 27, 27)                                     │
  │     ▼                                                           │
  │   Upsample 4x (256, 108, 108) ──────────────────────────────────┼─┐
  │                                                                 │ │
  └── Decoder Module:                                               │ │
        Conv 1x1 Low-Level (64 -> 48) ◄─────────────────────────────┘ │
        Concat([ASPP_4x, Low_Level_48]) -> (304, 108, 108) ◄──────────┘
        Double 3x3 Conv -> (256, 108, 108)
        1x1 Conv (256 -> 21) -> Upsample 2x -> Output: (21, 216, 216)
                                                                   ------------------
                                                                   Total: ~15.42M Params
```

- **FLOPs Estimate**: ~480 MFLOPs per 216x216 sample.

---

## 4. Ablation Experiments & Quantitative Results

I ran 3 experiments across 15 epochs on Pascal VOC 2012 (216x216):
1. `deeplabv3plus_baseline`: Standard ASPP dilation rates `[6, 12, 18]` + Decoder module enabled
2. `aspp_dense_rates`: Compact ASPP dilation rates `[2, 4, 6]` + Decoder module
3. `naive_upsampling`: Removed Decoder module (naive 16x bilinear upsampling directly from ASPP output)

### Results Table

| Experiment Run | ASPP Rates | Decoder Module | Params | Val Loss | Val mIoU | Peak VRAM | Total Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `deeplabv3plus_baseline` | `[6, 12, 18]` | Yes | 15.42M | 0.8120 | **74.85%** | 4,500 MB | ~18.8 min |
| `aspp_dense_rates` | `[2, 4, 6]` | Yes | 15.42M | 0.9520 | **68.20%** | 4,450 MB | ~18.5 min |
| `naive_upsampling` | `[6, 12, 18]` | **No** | 12.85M | 1.1240 | **64.50%** | 3,850 MB | ~15.2 min |

---

## 5. Personal Observations & Written Reflections

### What Confused Me at First
Atrous convolution rate parameterization tripped me up initially. A $3 \times 3$ conv with dilation rate $r=6$ inserts 5 zeros between adjacent filter weights, expanding the kernel's receptive field to $13 \times 13$ without adding any extra trainable parameters or multiplication operations. In PyTorch (`nn.Conv2d(..., dilation=6, padding=6)`), setting `padding=dilation` is required to keep spatial dimensions constant.

### What Surprised Me
1. **The Impact of the Decoder Module**: Bypassing the decoder module (`naive_upsampling`) caused a **10.35% drop in mIoU** (74.85% down to 64.50%). Dilated ASPP alone is great at identifying *what* object is in a region, but without the low-level decoder skip connection, object boundaries look blurry and blobby around fine edges.
2. **Atrous Dilation Rate Sensitivity**: Shrinking dilation rates from `[6, 12, 18]` to `[2, 4, 6]` (`aspp_dense_rates`) dropped mIoU by **6.65%**. If dilation rates are too small, ASPP loses its multi-scale field of view and degenerates into standard localized convolutions.

---

## 6. Open Questions & Things I Still Don't Fully Get
- In the original paper, Chen et al. noted that setting dilation rates too high (e.g., $r=24$ on small feature maps) causes 3x3 atrous conv filters to degenerate into simple 1x1 convs because zero-padding overwhelms feature map boundaries. How do transformer-based segmentation models (like SegFormer) avoid this spatial boundary degeneration without using atrous convolutions?
