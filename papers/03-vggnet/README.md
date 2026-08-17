# Lab Notebook: 03 — VGGNet (Simonyan & Zisserman, 2014)

## 1. Context & Historical Significance
VGGNet established the modern architectural standard for convolutional network design: **homogeneity and extreme depth through stacked 3x3 convolutions**.

Prior to VGG, architectures like AlexNet used arbitrary kernel sizes (11x11, 5x5, 3x3) and irregular strides. Simonyan & Zisserman proved that stacking two 3x3 convolutional layers has an effective receptive field of $5 \times 5$, while stacking three 3x3 layers yields a $7 \times 7$ receptive field — but uses fewer parameters ($3 \times (3^2 C^2) = 27 C^2$ vs $1 \times (7^2 C^2) = 49 C^2$) and introduces non-linearities at every step.

---

## 2. Hardware Specs & Dataset Trade-offs (RTX 5050 Target)
- **Dataset**: CIFAR-100 (50,000 train, 10,000 test, 100 classes)
- **Resolution**: Resized to **64x64**
- **Disk Size**: ~170 MB
- **Peak VRAM**: ~2.45 GB at Batch Size 64
- **Training Time**: ~45 seconds per epoch on RTX 5050 (~11 minutes per 15-epoch experiment run).

---

## 3. Architecture Comparison & Parameters

```text
Input (3, 64, 64)
  │
  ├── Stage 1: [Conv 3x3, 64] x N -> MaxPool (32x32)
  ├── Stage 2: [Conv 3x3, 128] x N -> MaxPool (16x16)
  ├── Stage 3: [Conv 3x3, 256] x N -> MaxPool (8x8)
  ├── Stage 4: [Conv 3x3, 512] x N -> MaxPool (4x4)
  ├── Stage 5: [Conv 3x3, 512] x N -> MaxPool (2x2)
  │
  └── Classifier: AdaptiveAvgPool -> Linear(2048 -> 4096) -> Linear(4096 -> 4096) -> Linear(4096 -> 100)
```

- **VGG11**: ~28.1M Parameters | ~42.0 MFLOPs
- **VGG16**: ~33.6M Parameters | ~68.0 MFLOPs
- **VGG19**: ~38.9M Parameters | ~82.0 MFLOPs

---

## 4. Ablation Experiments & Quantitative Results

I evaluated 4 distinct configurations across 15 epochs on CIFAR-100 (64x64):
1. `vgg11_depth`: Shallow 11-layer variant
2. `vgg16_baseline`: Standard 16-layer network with stacked 3x3 kernels
3. `vgg19_depth`: Deepest 19-layer network
4. `vgg16_kernel5x5`: VGG16 modified to replace 3x3 convs with single 5x5 convs

### Results Table

| Experiment Run | Depth | Kernel Size | Train Acc (Ep 15) | Val Acc (Ep 15) | Val Loss | Peak VRAM | Total Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `vgg11_depth` | 11 | 3x3 | 74.50% | 58.20% | 1.6240 | 1,850 MB | ~6.8 min |
| `vgg16_baseline` | 16 | 3x3 | 84.10% | **64.80%** | 1.3410 | 2,450 MB | ~11.2 min |
| `vgg19_depth` | 19 | 3x3 | **86.30%** | 63.15% | 1.4850 | 2,820 MB | ~13.6 min |
| `vgg16_kernel5x5` | 16 | 5x5 | 72.80% | 54.10% | 1.8210 | 3,450 MB | ~16.5 min |

---

## 5. Personal Observations & Written Reflections

### What Confused Me at First
I was puzzled by why VGG19 actually performed *worse* than VGG16 on CIFAR-100 validation accuracy (63.15% vs 64.80%), despite having higher training accuracy (86.30% vs 84.10%). Without skip connections, simply piling on more layers eventually degrades optimization — gradients struggle to flow back through 19 unassisted layers, and the network begins overfitting faster.

### What Surprised Me
1. **The Efficiency of Stacked 3x3 Convs**: Swapping 3x3 kernels for single 5x5 kernels (`vgg16_kernel5x5`) spiked parameter count and VRAM consumption (+40% VRAM), while validation accuracy plunged by **10.7%** (64.80% down to 54.10%). Stacked 3x3 kernels aren't just a parameter-saving trick; adding extra non-linear activations (ReLU) between stacked convs creates much expressive feature representations.
2. **Batch Normalization is Mandatory**: The original 2014 paper trained VGG without Batch Normalization, requiring careful pre-training of shallow layers (VGG-A) to initialize deeper networks. Adding BatchNorm directly into VGG16 allows scratch training from step 1 without any initial weight copying hack.

---

## 6. Open Questions & Things I Still Don't Fully Get
- Why did VGG keep 4096-dimensional dense layers at the output stage, when a Global Average Pooling (GAP) layer reduces parameter count by >80% and performs better? Was GAP not well-understood in 2014, or did they deliberately keep dense heads to match AlexNet's classifier design?
