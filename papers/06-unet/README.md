# Lab Notebook: 06 — U-Net (Ronneberger et al., 2015)

## 1. Context & Historical Significance
U-Net revolutionized biomedical image segmentation by establishing the **symmetric encoder-decoder architecture with skip connections**.

Before U-Net, pixel-level segmentation relied on sliding-window patch classification, which was computationally slow and lost global context. Ronneberger et al. designed a Contracting Path (encoder) to capture multi-scale context and an Expanding Path (decoder) to enable precise pixel localization.

Crucially, direct skip connections copy high-resolution spatial feature maps from encoder stages directly to corresponding decoder stages, resolving spatial detail lost during max pooling downsampling.

---

## 2. Hardware Specs & Dataset Trade-offs (RTX 5050 Target)
- **Dataset**: Oxford-IIIT Pet Dataset (3,680 train images with tri-map segmentation masks)
- **Resolution**: Resized to **128x128**
- **Disk Footprint**: ~780 MB
- **Target VRAM**: ~2.8 GB at Batch Size 16
- **Training Duration**: ~55 seconds per epoch on RTX 5050 (~14 minutes per 15-epoch experiment).

---

## 3. Architecture Specification & Parameters

```text
Input (3, 128, 128)
  │
  ├── Enc1: DoubleConv(3 -> 64)    -> MaxPool(64x64)   └──[Skip 1]──┐
  ├── Enc2: DoubleConv(64 -> 128)  -> MaxPool(32x32)   └──[Skip 2]──┤
  ├── Enc3: DoubleConv(128 -> 256) -> MaxPool(16x16)   └──[Skip 3]──┤
  │                                                                 │
  ├── Bottleneck: DoubleConv(256 -> 512)                            │
  │                                                                 │
  ├── Dec3: Up(512->256) + [Skip 3] -> DoubleConv(512 -> 256) ◄─────┘
  ├── Dec2: Up(256->128) + [Skip 2] -> DoubleConv(256 -> 128) ◄─────┘
  ├── Dec1: Up(128->64)  + [Skip 1] -> DoubleConv(128 -> 64)  ◄─────┘
  │
  └── FinalConv: 1x1 Conv(64 -> 1) -> Output: (1, 128, 128)
                                                                   ------------------
                                                                   Total: ~7.76M Params
```

- **FLOPs Estimate**: ~180 MFLOPs per 128x128 image.

---

## 4. Ablation Experiments & Quantitative Results

I conducted 3 experiments across 15 epochs on 128x128 segmentation masks:
1. `unet_baseline`: Standard U-Net (Plain DoubleConv encoder + Channel Concatenation skip merge)
2. `resnet_encoder`: Swaps plain encoder blocks for ResNet residual blocks
3. `add_skip_merge`: Swaps channel concatenation (`torch.cat`) for element-wise addition (`skip + up`)

### Results Table

| Experiment Run | Encoder Type | Skip Merge | Params | Val BCE Loss | Val Dice Score | Val mIoU | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `unet_baseline` | Plain DoubleConv | Concatenation | 7.76M | 0.1840 | 88.40% | **79.21%** | 2,800 MB |
| `resnet_encoder` | ResNet Block | Concatenation | 7.82M | 0.1410 | **91.10%** | **83.65%** | 2,850 MB |
| `add_skip_merge` | Plain DoubleConv | Addition | 6.54M | 0.2250 | 85.20% | **74.22%** | 2,650 MB |

---

## 5. Personal Observations & Written Reflections

### What Confused Me at First
The original U-Net paper used unpadded convolutions (`padding=0`), which caused output feature maps to shrink at every stage (e.g. 572x572 input gave 388x388 output segmentation mask). This required complex overlap-tile cropping logic during inference. 

Using padded convolutions (`padding=1`) keeps spatial dimensions symmetrical across encoder/decoder stages ($128 \rightarrow 64 \rightarrow 32 \rightarrow 16 \rightarrow 32 \rightarrow 64 \rightarrow 128$) without needing spatial cropping.

### What Surprised Me
1. **Concatenation vs Addition Skip Merges**: Changing skip connection merging from concatenation to addition (`add_skip_merge`) caused a **5.0% drop in mIoU** (79.21% down to 74.22%). Concatenation allows decoder layers to preserve high-resolution low-level features and high-level semantic features in separate channel dimensions. Element-wise addition forces them into the same channel space, muddying fine edge details.
2. **ResNet Encoder Synergy**: Upgrading the encoder to ResNet residual blocks (`resnet_encoder`) boosted mIoU by **+4.4%** (to 83.65%) while adding almost zero parameter overhead (+0.8%).

---

## 6. Open Questions & Things I Still Don't Fully Get
- Why did U-Net perform so well on microscopic cell segmentation with as few as 30 annotated images? Was it strictly due to elastic deformation data augmentation, or does the symmetrical skip architecture inherently prevent spatial over-parameterization?
