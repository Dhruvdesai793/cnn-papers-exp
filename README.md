# CNN Architecture Deep-Dive — Paper Implementations & Ablation Lab Notebook

Personal research notebook documenting from-scratch PyTorch implementations of 8 seminal Computer Vision architectures (LeNet-5 through DeepLabv3+), systematic ablation experiments, and real empirical reflections on single-GPU hardware (NVIDIA RTX 5050).

Repository & Web Application: [https://github.com/Dhruvdesai793/cnn-papers-exp](https://github.com/Dhruvdesai793/cnn-papers-exp)

---

## 1. Hardware Environment & RTX 5050 Benchmark Constraints

All models were implemented, trained, and evaluated on a single **NVIDIA RTX 5050 GPU** setup. To keep iteration times reasonable without resorting to toy datasets, input resolutions and batch sizes were selected to balance receptive field integrity and VRAM headroom.

### Dataset Selection & VRAM Trade-off Matrix

| Paper Directory | Architecture | Selected Dataset | Input Res | Batch Size | Peak VRAM | Est. Time / Exp | Key Ablation Target |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [01-lenet5](./papers/01-lenet5/README.md) | [LeNet-5](./papers/01-lenet5/README.md) | MNIST | 28x28 | 128 | ~340 MB | ~1 min | Tanh vs ReLU vs Sigmoid; Avg vs Max Pool |
| [02-alexnet](./papers/02-alexnet/README.md) | [AlexNet](./papers/02-alexnet/README.md) | CIFAR-10 | 64x64 | 128 | ~1.25 GB | ~5.5 min | Dropout (0.5 vs 0.0); With vs Without LRN |
| [03-vggnet](./papers/03-vggnet/README.md) | [VGGNet](./papers/03-vggnet/README.md) | CIFAR-100 | 64x64 | 64 | ~2.45 GB | ~11.2 min | Depth scaling (11 vs 16 vs 19); 3x3 stack vs 5x5 kernel |
| [04-resnet](./papers/04-resnet/README.md) | [ResNet-18](./papers/04-resnet/README.md) | CIFAR-10 | 32x32 | 128 | ~1.80 GB | ~8.1 min | Residual vs Plain Net (no skips); Identity vs Projection |
| [05-resnext](./papers/05-resnext/README.md) | [ResNeXt-50](./papers/05-resnext/README.md) | CIFAR-100 | 32x32 | 64 | ~2.20 GB | ~11.2 min | Cardinality ($32\times 4d$ vs $8\times 16d$ vs $1\times 64d$ plain) |
| [06-unet](./papers/06-unet/README.md) | [U-Net](./papers/06-unet/README.md) | Oxford-IIIT Pet | 128x128 | 16 | ~2.80 GB | ~13.8 min | Plain Conv Encoder vs ResNet Encoder; Concat vs Add |
| [07-unet-plusplus](./papers/07-unet-plusplus/README.md) | [U-Net++](./papers/07-unet-plusplus/README.md) | Oxford-IIIT Pet | 128x128 | 16 | ~3.40 GB | ~17.1 min | Deep Supervision On/Off; Pruned Nested Skips |
| [08-deeplabv3plus](./papers/08-deeplabv3plus/README.md) | [DeepLabv3+](./papers/08-deeplabv3plus/README.md) | Pascal VOC 2012 | 216x216 | 16 | ~4.50 GB | ~18.8 min | ASPP Dilations ([6,12,18] vs [2,4,6]); Decoder vs Naive |

---

## 2. Directory Structure & Paper Lab Notebooks

```text
.
├── papers/
│   ├── 01-lenet5/       # [LeNet-5 Lab Notebook](./papers/01-lenet5/README.md) (Tanh vs ReLU, Avg vs Max Pool)
│   ├── 02-alexnet/      # [AlexNet Lab Notebook](./papers/02-alexnet/README.md) (Dropout & LRN ablations)
│   ├── 03-vggnet/       # [VGGNet Lab Notebook](./papers/03-vggnet/README.md) (Depth scaling & Kernel size ablations)
│   ├── 04-resnet/       # [ResNet Lab Notebook](./papers/04-resnet/README.md) (Degradation problem & Residual skip ablations)
│   ├── 05-resnext/      # [ResNeXt Lab Notebook](./papers/05-resnext/README.md) (Cardinality vs Width ablations)
│   ├── 06-unet/         # [U-Net Lab Notebook](./papers/06-unet/README.md) (ResNet Encoder & Skip Merge ablations)
│   ├── 07-unet-plusplus/# [U-Net++ Lab Notebook](./papers/07-unet-plusplus/README.md) (Deep Supervision & Pathway Pruning ablations)
│   └── 08-deeplabv3plus/# [DeepLabv3+ Lab Notebook](./papers/08-deeplabv3plus/README.md) (ASPP Dilation rates & Decoder module ablations)
├── site/                # Retro 90s Bare-Metal Academic Research Web App (Vite + React + Recharts)
└── README.md
```

---

## 3. Quickstart & Experiment Execution

### Running Model & Ablation Scripts
Each paper folder contains a self-contained `train.py` script with command-line flags to execute specific ablations:

```bash
# Run LeNet-5 ablations
python papers/01-lenet5/train.py --run-all-ablations

# Run AlexNet without dropout on CIFAR-10
python papers/02-alexnet/train.py --epochs 15 --batch-size 128

# Run ResNeXt cardinality ablations
python papers/05-resnext/train.py --run-all-ablations

# Run DeepLabv3+ segmentation ablations
python papers/08-deeplabv3plus/train.py --run-all-ablations
```

---

## 4. Web Application & Research Notes Site

The accompanying interactive research portal in `/site` provides interactive Recharts visualizers, metrics tables, and unfiltered lab reflections.

```bash
cd site
npm install
npm run dev
```
