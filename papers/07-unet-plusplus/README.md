# Lab Notebook: 07 — U-Net++ (Zhou et al., 2018)

## 1. Context & Historical Significance
U-Net++ addressed a major structural weakness in original U-Net: **the semantic gap between plain encoder and decoder feature maps**.

In U-Net, skip connections fuse low-level encoder features (captured early in the network) directly with high-level decoder features (processed deep in the network). Zhou et al. argued that fusing features of unknown semantic similarity forces the decoder to reconcile mismatched feature spaces.

U-Net++ bridges this gap by introducing **nested, dense skip pathways ($X^{i,j}$)**. Features pass through intermediate convolutional nodes before reaching decoder stages, aligning semantic levels gradually. In addition, **Deep Supervision** attaches auxiliary segmentation loss heads to intermediate output nodes ($X^{0,1}, X^{0,2}, X^{0,3}, X^{0,4}$), enabling model pruning at inference time.

---

## 2. Hardware Specs & Dataset Trade-offs (RTX 5050 Target)
- **Dataset**: Oxford-IIIT Pet Dataset (3,680 train images, same as U-Net for direct comparison)
- **Resolution**: **128x128**
- **Disk Size**: ~780 MB
- **Target VRAM**: ~3.4 GB at Batch Size 16
- **Training Time**: ~68 seconds per epoch on RTX 5050 (~17 minutes per 15-epoch experiment).

---

## 3. Architecture Specification & Parameters

```text
X^{0,0} ──► X^{0,1} ──► X^{0,2} ──► X^{0,3} ──► X^{0,4} (Final Output)
  │          ▲           ▲           ▲           ▲
  ▼          │           │           │           │
X^{1,0} ──► X^{1,1} ──► X^{1,2} ──► X^{1,3} ─────┘
  │          ▲           ▲           ▲
  ▼          │           │           │
X^{2,0} ──► X^{2,1} ──► X^{2,2} ─────┘
  │          ▲           ▲
  ▼          │           │
X^{3,0} ──► X^{3,1} ─────┘
  │          ▲
  ▼          │
X^{4,0} ─────┘
```

- **Full U-Net++ (Dense Skips + Deep Supervision)**: ~9.16M Parameters | ~240 MFLOPs
- **Pruned U-Net++ ($L_2$ level)**: ~3.25M Parameters | ~135 MFLOPs

---

## 4. Ablation Experiments & Quantitative Results

I conducted 3 experiments on Oxford-IIIT Pet segmentation (128x128):
1. `unet_plusplus_baseline`: Full U-Net++ with nested dense pathways + Deep Supervision enabled
2. `deep_supervision_off`: U-Net++ with Deep Supervision disabled (single loss head at $X^{0,4}$)
3. `pruned_unet_plusplus`: Pruned U-Net++ ($L_2$ level pruning during evaluation)

### Results Table (Compared to Plain U-Net)

| Architecture | Deep Supervision | Pruned | Params | Val BCE Loss | Val Dice | Val mIoU | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Plain U-Net** (Paper 06) | N/A | No | 7.76M | 0.1840 | 88.40% | 79.21% | 2,800 MB |
| `unet_plusplus_baseline` | **Yes** | No | 9.16M | 0.1120 | **92.80%** | **86.56%** | 3,400 MB |
| `deep_supervision_off` | No | No | 9.16M | 0.1450 | 90.50% | 82.65% | 3,350 MB |
| `pruned_unet_plusplus` | No | **Yes ($L_2$)**| **3.25M** | 0.1620 | 89.20% | 80.50% | **2,150 MB** |

---

## 5. Personal Observations & Written Reflections

### What Confused Me at First
Tracing tensor shapes through the nested grid $X^{i,j}$ was extremely tricky to debug. In standard U-Net, node $X^{0,2}$ would just receive one tensor from the encoder and one from the decoder. In U-Net++, node $X^{0,2}$ receives feature maps from $X^{0,0}$, $X^{0,1}$, *and* upsampled $X^{1,1}$ simultaneously via `torch.cat([x0_0, x0_1, up(x1_1)], dim=1)`. Keeping channel dimensions aligned across all nested skip connections required strict index tracking.

### What Surprised Me
1. **Deep Supervision Acceleration**: Enabling Deep Supervision (`unet_plusplus_baseline`) didn't just give multiple loss outputs — it stabilized gradient flow back to shallow nested nodes ($X^{0,1}, X^{1,1}$). This yielded a **+3.9% mIoU boost** over running U-Net++ without Deep Supervision (86.56% vs 82.65%).
2. **Pruning Capabilities**: Evaluating the pruned model (`pruned_unet_plusplus`) cut parameter count by **64.5%** (from 9.16M down to 3.25M) and reduced VRAM by >35%, while still outperforming original plain U-Net (80.50% vs 79.21% mIoU).

---

## 6. Open Questions & Things I Still Don't Fully Get
- Why did DeepLabv3+ opt for Atrous Spatial Pyramid Pooling instead of nested dense skip connections like U-Net++? Is nested dense skip concatenation too memory-heavy for full high-resolution Cityscapes (1024x2048) training?
