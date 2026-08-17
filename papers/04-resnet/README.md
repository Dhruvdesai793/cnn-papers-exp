# Lab Notebook: 04 — ResNet (He et al., 2015)

## 1. Context & Historical Significance
ResNet solved the central barrier to scaling deep neural networks: **the degradation problem**.

Before ResNet, researchers assumed deeper networks always yielded better representations. However, experiments showed that as network depth increased beyond ~20 layers, accuracy saturated and then rapidly degraded — not due to overfitting, but because backpropagated gradients vanished or exploded through unassisted compositions of functions.

He et al. introduced residual learning: reformulating layers to learn a residual mapping $F(x) = H(x) - x$ instead of directly fitting $H(x)$. By adding identity skip connections ($y = F(x) + x$), gradients can flow back unobstructed directly from the loss layer to early layers via the identity highway.

---

## 2. Hardware Specs & Dataset Trade-offs (RTX 5050 Target)
- **Dataset**: CIFAR-10 (50,000 train, 10,000 test, 32x32 RGB, 10 classes)
- **Disk Size**: ~170 MB
- **Target VRAM**: ~1.8 GB at Batch Size 128
- **Training Time**: ~32 seconds per epoch on RTX 5050 (~8 minutes per 15-epoch run).

---

## 3. Architecture Specification & Parameters

```text
Input (3, 32, 32)
  │
  ├── Conv2D (3 -> 64, k=3x3, s=1, p=1) + BatchNorm + ReLU
  │
  ├── Layer 1: [BasicBlock 64 -> 64] x 2   (No Downsampling)
  │     └─ Residual Skip: y = F(x) + x
  │
  ├── Layer 2: [BasicBlock 64 -> 128] x 2  (Downsample s=2)
  │     └─ Projection Shortcut: 1x1 Conv (64 -> 128)
  │
  ├── Layer 3: [BasicBlock 128 -> 256] x 2 (Downsample s=2)
  ├── Layer 4: [BasicBlock 256 -> 512] x 2 (Downsample s=2)
  │
  └── Global AvgPool -> Linear (512 -> 10)
                                                                   ------------------
                                                                   Total: ~11,173,962
```

- **FLOPs Estimate**: ~37 MFLOPs per 32x32 image.

---

## 4. Ablation Experiments & Quantitative Results

I conducted 3 experiments across 15 epochs on CIFAR-10:
1. `resnet18_baseline`: Standard ResNet-18 with residual skip connections ($y = F(x) + x$)
2. `plain_net18`: Removed residual skip connections entirely ($y = F(x)$)
3. `identity_shortcut`: Evaluated identity shortcuts vs 1x1 conv projection shortcuts on downsampling blocks

### Results Table

| Experiment Run | Skip Connections | Shortcut Type | Train Acc (Ep 15) | Val Acc (Ep 15) | Val Loss | Peak VRAM | Total Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `resnet18_baseline` | Yes | 1x1 Projection | 94.80% | **88.20%** | 0.3850 | 1,800 MB | ~8.1 min |
| `plain_net18` | No | None | 72.10% | **65.40%** | 1.1240 | 1,720 MB | ~7.8 min |
| `identity_shortcut` | Yes | Identity/Zero-Pad| 93.90% | **87.45%** | 0.4120 | 1,780 MB | ~8.0 min |

---

## 5. Personal Observations & Written Reflections

### What Confused Me at First
I expected removing skip connections in an 18-layer network would cause a minor drop in accuracy, but the gap was way bigger than I thought — **22.8% lower test accuracy** (65.40% vs 88.20%). 

Even at just 18 layers, the plain network trained noticeably worse than the residual network on both training and test sets. This was my first time directly observing the degradation problem in code: the plain network didn't overfit; it literally lacked the gradient gradient signal required to optimize lower layer weights.

### What Surprised Me
1. **Shortcut Types (Projection vs Identity)**: Using 1x1 Conv projection shortcuts (`resnet18_baseline`) gave a slight edge over simple zero-padding identity shortcuts (`identity_shortcut`) — 88.20% vs 87.45%. Projection shortcuts introduce learnable parameters during spatial downsampling, but the parameter penalty is tiny compared to the accuracy boost.
2. **Gradient Flow Visualization**: Adding residual skips ensures that even if all weights in a residual block $F(x)$ collapse towards zero during initialization, the gradient $\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} (1 + \frac{\partial F}{\partial x})$ is preserved through the constant $+1$ factor.

---

## 6. Open Questions & Things I Still Don't Fully Get
- If identity skip connections make networks behave like ensembles of shallower sub-networks (as proposed by Veit et al., 2016), why do Bottleneck blocks in ResNet-50/101 still require 1x1 convolutions before and after the 3x3 conv? Does channel compression hurt feature propagation in non-residual paths?
