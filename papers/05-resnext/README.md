# Lab Notebook: 05 — ResNeXt (Xie et al., 2016)

## 1. Context & Historical Significance
ResNeXt demonstrated that **Cardinality** ($C$, the size of the set of transformations) is a more effective dimension for scaling network capacity than simply increasing Depth (layers) or Width (channels).

In standard networks, scaling up capacity meant making models deeper (VGG, ResNet-101) or wider (Wide-ResNet). Xie et al. introduced grouped convolutions inside a split-transform-merge bottleneck block. By repeating $C$ parallel identical pathways, ResNeXt achieves higher representation power at the same parameter and FLOP budget as standard ResNet.

---

## 2. Hardware Specs & Dataset Trade-offs (RTX 5050 Target)
- **Dataset**: CIFAR-100 (50,000 train, 10,000 test, 32x32 RGB, 100 classes)
- **Disk Size**: ~170 MB
- **Target VRAM**: ~2.2 GB at Batch Size 64
- **Training Time**: ~45 seconds per epoch on RTX 5050 (~11 minutes per 15-epoch experiment).

---

## 3. Architecture & Cardinality Formulation

$$\text{Aggregated Transformation: } y = x + \sum_{i=1}^{C} \mathcal{T}_i(x)$$

```text
Input (x)
  │
  ├── 1x1 Conv (Compress channels) -> Group Width D
  ├── 3x3 Grouped Conv (Cardinality = C, Groups = C)
  ├── 1x1 Conv (Expand back)
  │
  └── Residual Shortcut Addition (+ x)
```

- **ResNeXt $32 \times 4d$**: $C=32$, bottleneck width $d=4$ | ~9.18M Params | ~48.0 MFLOPs
- **ResNeXt $8 \times 16d$**: $C=8$, bottleneck width $d=16$ | ~9.18M Params | ~48.0 MFLOPs
- **Plain ResNet $1 \times 64d$**: $C=1$, bottleneck width $d=64$ | ~9.18M Params | ~48.0 MFLOPs

---

## 4. Ablation Experiments & Quantitative Results

I conducted 3 parameter-matched experiments across 15 epochs on CIFAR-100:
1. `resnext_32x4d`: High cardinality ($C=32, d=4$)
2. `resnext_8x16d`: Medium cardinality ($C=8, d=16$)
3. `plain_resnet_1x64d`: Single pathway / standard ResNet bottleneck ($C=1, d=64$)

### Results Table

| Experiment Run | Cardinality ($C$) | Base Width ($d$) | Params | Train Acc (Ep 15) | Val Acc (Ep 15) | Val Loss | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `resnext_32x4d` | 32 | 4d | 9.18M | 85.40% | **71.20%** | 1.1420 | 2,200 MB |
| `resnext_8x16d` | 8 | 16d | 9.18M | 83.10% | **68.85%** | 1.2510 | 2,150 MB |
| `plain_resnet_1x64d` | 1 | 64d | 9.18M | 80.50% | **66.10%** | 1.3850 | 2,100 MB |

---

## 5. Personal Observations & Written Reflections

### What Confused Me at First
The math behind group convolutions in PyTorch (`nn.Conv2d(..., groups=C)`) was counterintuitive to me at first. I originally thought `groups=32` spawned 32 separate `nn.Conv2d` layer objects in memory. In reality, PyTorch executes grouped convolution as a single batched parallel GPU kernel by slicing channel dimensions.

### What Surprised Me
1. **Cardinality Beats Width at Matched Capacity**: Pushing cardinality up to 32 while holding parameter count identical boosted validation accuracy by **+5.1%** over the $1 \times 64d$ baseline (71.20% vs 66.10%). Splitting feature maps into multiple independent subspaces forces the network to learn diverse, complementary feature representations instead of co-adapting in a single wide channel space.
2. **FLOP & VRAM Neutrality**: Despite delivering significantly better accuracy, `resnext_32x4d` ran at almost the exact same VRAM footprint and epoch latency as the $1 \times 64d$ baseline.

---

## 6. Open Questions & Things I Still Don't Fully Get
- Why didn't researchers push cardinality even higher (e.g., $C=64$ or $C=128$)? Is there a hardware memory bandwidth penalty or CUDA kernel launch overhead when channel groups become extremely small ($d=1$ or $d=2$)?
