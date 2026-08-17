# Lab Notebook: 02 — AlexNet (Krizhevsky et al., 2012)

## 1. Context & Historical Significance
AlexNet changed deep learning forever by winning the 2012 ImageNet Competition with a Top-5 error rate of 15.3% (beating the runner-up's 26.2%). 

It unlocked the GPU compute era by splitting network channels across two NVIDIA GTX 580 GPUs (3GB VRAM each). Key innovations introduced:
1. **ReLU Activation**: Replaced Tanh to solve vanishing gradients and accelerate convergence by ~6x.
2. **Dropout Regularization**: Zeroed out random activations in FC layers during training to combat heavy overfitting.
3. **Local Response Normalization (LRN)**: Inspired by lateral inhibition in biological neurons.
4. **Overlapping Max Pooling**: Used 3x3 pools with stride 2 instead of 2x2 non-overlapping pools to reduce spatial dimensions and top-1 error.

---

## 2. Hardware Specs & Dataset Trade-offs (RTX 5050 Target)
- **Dataset**: CIFAR-10 (50,000 train, 10,000 test, 10 classes)
- **Resolution Strategy**: Resized from 32x32 to **64x64** to give AlexNet's large 11x11 Conv1 kernel sufficient spatial dimensions without exploding VRAM or epoch runtime.
- **Disk Size**: ~170 MB
- **Peak VRAM**: ~1.25 GB at Batch Size 128
- **Training Time**: ~22 seconds per epoch on RTX 5050 (~5.5 minutes for 15 epochs).

---

## 3. Architecture Specification & Parameters

```text
Input (3, 64, 64)
  │
  ├── Conv2D (3 -> 64, k=11x11, s=2, p=2) -> Output: (64, 28, 28)   | Params: 23,296
  ├── ReLU + LRN
  ├── MaxPool2D (k=3x3, s=2)              -> Output: (64, 13, 13)
  │
  ├── Conv2D (64 -> 192, k=5x5, p=2)      -> Output: (192, 13, 13) | Params: 307,392
  ├── ReLU + LRN
  ├── MaxPool2D (k=3x3, s=2)              -> Output: (192, 6, 6)
  │
  ├── Conv2D (192 -> 384, k=3x3, p=1)     -> Output: (384, 6, 6)   | Params: 663,936
  ├── ReLU
  ├── Conv2D (384 -> 256, k=3x3, p=1)     -> Output: (256, 6, 6)   | Params: 884,992
  ├── ReLU
  ├── Conv2D (256 -> 256, k=3x3, p=1)     -> Output: (256, 6, 6)   | Params: 590,080
  ├── ReLU + MaxPool2D (k=3x3, s=2)       -> Output: (256, 2, 2)
  │
  ├── Flatten (256 * 2 * 2 = 1,024)
  ├── Dropout(0.5) + FC (1024 -> 4096)                             | Params: 4,198,400
  ├── ReLU + Dropout(0.5) + FC (4096 -> 4096)                       | Params: 16,781,312
  └── FC (4096 -> 10)                                               | Params: 40,970
                                                                   ------------------
                                                                   Total: ~23,490,376
```

---

## 4. Ablation Experiments & Quantitative Results

I ran 3 experiments across 15 epochs on 64x64 CIFAR-10:
1. `baseline_lrn_dropout`: Original paper configuration (Dropout=0.5, LRN enabled)
2. `no_dropout`: Removed Dropout entirely (`p=0.0`)
3. `no_lrn`: Disabled Local Response Normalization (`use_lrn=False`)

### Results Table

| Experiment Run | Dropout | LRN | Train Acc (Ep 15) | Val Acc (Ep 15) | Train/Val Loss Gap | Peak VRAM | Total Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline_lrn_dropout` | 0.5 | Yes | 87.20% | **76.85%** | 0.2810 | 1,250 MB | ~5.4 min |
| `no_dropout` | 0.0 | Yes | **98.45%** | 71.30% | **0.9420** | 1,250 MB | ~5.2 min |
| `no_lrn` | 0.5 | No | 87.85% | **76.90%** | 0.2785 | 1,240 MB | ~5.1 min |

---

## 5. Personal Observations & Written Reflections

### What Confused Me at First
AlexNet has over 23 million parameters, but more than 21 million (~90%) live entirely inside the FC layers (`FC1` and `FC2`). The convolutional feature extractor takes up less than 10% of the parameter count despite doing almost all the perceptual heavy lifting. I didn't realize how dominant dense layers were in early architectures until printing out the parameter breakdown layer by layer.

### What Surprised Me
1. **The Brutal Overfitting Without Dropout**: In `no_dropout`, training accuracy shot up to 98.45%, but validation accuracy stalled at 71.30% with validation loss diverging wildly (0.9420 vs 0.3520 in train). Dropout is not just a tiny tweak — it was literally the only thing keeping these massive FC layers from memorizing the training set.
2. **LRN is Useless by Modern Standards**: Disabling LRN (`no_lrn`) produced 76.90% validation accuracy vs 76.85% with LRN, while running ~5% faster. LRN was created because Batch Normalization didn't exist in 2012. Today, Batch Normalization completely replaced LRN because it normalizes channel distributions across mini-batches instead of relying on arbitrary neighboring channel subtraction.

---

## 6. Open Questions & Things I Still Don't Fully Get
- In the original paper, why did Krizhevsky use 11x11 kernels with stride 4 in Conv1 instead of stacking smaller 3x3 convs? Was it purely a GPU VRAM constraint of the GTX 580, or did they assume large receptive fields had to be captured immediately in layer 1?
