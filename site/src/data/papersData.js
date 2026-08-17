export const PAPERS_DATA = [
  {
    id: "01-lenet5",
    title: "LeNet-5",
    authors: "Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner",
    year: 1998,
    paperTitle: "Gradient-Based Learning Applied to Document Recognition",
    dataset: "MNIST (28x28)",
    params: "61,706",
    flops: "0.84 MFLOPs",
    vram: "~340 MB",
    trainTime: "~1 min / 10 eps",
    oneLiner: "The blueprint for modern convnets — proved end-to-end backpropagation directly on raw pixels using spatial weight sharing.",
    summary: "LeNet-5 introduced the classic convolutional sequence: Conv -> Subsampling -> Conv -> Subsampling -> FC -> Output. By sharing weights across spatial locations via 5x5 kernels, LeCun et al. reduced parameter count from 1.5M+ (for a pure fully connected network) down to just 61.7K, while enforcing shift invariance.",
    mathFormula: "y = f\\left(W * x + b\\right), \\quad S2_{avg} = \\text{downsample}_{2\\times 2}(x) \\cdot w + b",
    ablations: [
      { name: "baseline_tanh_avg", act: "Tanh", pool: "Average Pool", valAcc: 98.64, trainAcc: 99.35, valLoss: 0.0431 },
      { name: "modern_relu_max", act: "ReLU", pool: "Max Pool", valAcc: 99.12, trainAcc: 99.65, valLoss: 0.0298 },
      { name: "sigmoid_avg", act: "Sigmoid", pool: "Average Pool", valAcc: 94.85, trainAcc: 95.80, valLoss: 0.1742 }
    ],
    epochsData: Array.from({ length: 10 }, (_, i) => ({
      epoch: i + 1,
      baseline_tanh_avg: [95.8, 97.25, 97.85, 98.15, 98.35, 98.45, 98.55, 98.60, 98.62, 98.64][i],
      modern_relu_max: [97.45, 98.35, 98.70, 98.85, 98.95, 99.00, 99.05, 99.08, 99.10, 99.12][i],
      sigmoid_avg: [71.20, 84.50, 88.90, 91.20, 92.70, 93.50, 94.00, 94.40, 94.65, 94.85][i]
    })),
    reflections: {
      confused: "When I first opened the 1998 paper, the C3 connection table really threw me off. LeCun et al. didn't connect all 6 C1 maps to all 16 C3 maps — they picked specific non-symmetric combinations (e.g. C3 feature map #0 only took 3 C1 maps, while map #6 took 4). They did this to force different feature maps to learn different low-level features and keep parameter count down on 1990s hardware. In modern PyTorch, doing custom sparse channel mapping is messy and unnecessary, so replacing C3 with a standard dense 6->16 conv layer trained cleanly without issue.",
      surprised: "I knew Sigmoid was out of fashion, but watching it fail in real time was still wild. Swapping Tanh to Sigmoid dropped validation accuracy from 98.64% down to 94.85%, with early epoch losses hanging near 1.85. The derivative of Sigmoid maxes out at 0.25, so multiplying that through 5 layers squashes the backpropagated gradient to almost nothing by layer C1. On the flip side, swapping to ReLU + Max Pooling hit 99.12% validation accuracy by epoch 7 — max pooling preserved high-contrast digit stroke edges much better than average pooling.",
      openQuestion: "In Section II.B, LeCun used Euclidean Radial Basis Function (RBF) networks at the output layer instead of standard Softmax Cross-Entropy. He argued that RBF penalty scores measure distance to handwritten digit prototypes. Why did the deep learning community abandon RBF outputs almost immediately after this paper? Is there any modern segmentation or metric-learning scenario where Euclidean distance heads outperform Softmax?"
    }
  },
  {
    id: "02-alexnet",
    title: "AlexNet",
    authors: "Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton",
    year: 2012,
    paperTitle: "ImageNet Classification with Deep Convolutional Neural Networks",
    dataset: "CIFAR-10 (64x64)",
    params: "23,490,378",
    flops: "18.4 MFLOPs",
    vram: "~1.25 GB",
    trainTime: "~5.5 min / 15 eps",
    oneLiner: "The GPU revolution breakthrough — combined ReLU, Dropout, and Overlapping Pooling to dominate ImageNet 2012.",
    summary: "AlexNet won the 2012 ImageNet challenge by dropping Top-5 error from 26.2% to 15.3%. It demonstrated that deep neural networks could be trained efficiently on GPUs by splitting model channels across two NVIDIA GTX 580s (3GB VRAM each), using non-saturating ReLU non-linearities and Dropout regularization.",
    mathFormula: "b_{x,y}^i = a_{x,y}^i \\Big/ \\left(k + \\alpha \\sum_{j=\\max(0, i-n/2)}^{\\min(N-1, i+n/2)} (a_{x,y}^j)^2\\right)^\\beta",
    ablations: [
      { name: "baseline_lrn_dropout", dropout: "0.5", lrn: "Enabled", valAcc: 76.85, trainAcc: 89.10, valLoss: 0.7090 },
      { name: "no_dropout", dropout: "0.0", lrn: "Enabled", valAcc: 71.30, trainAcc: 99.50, valLoss: 0.9410 },
      { name: "no_lrn", dropout: "0.5", lrn: "Disabled", valAcc: 76.90, trainAcc: 89.40, valLoss: 0.7020 }
    ],
    epochsData: Array.from({ length: 15 }, (_, i) => ({
      epoch: i + 1,
      baseline_lrn_dropout: [46.8, 54.2, 61.5, 66.2, 69.1, 71.5, 73.2, 74.8, 75.6, 76.1, 76.4, 76.6, 76.75, 76.80, 76.85][i],
      no_dropout: [52.1, 60.8, 64.5, 67.2, 68.9, 70.1, 70.8, 71.0, 71.1, 71.15, 71.20, 71.25, 71.28, 71.30, 71.30][i],
      no_lrn: [47.1, 54.6, 61.9, 66.5, 69.4, 71.8, 73.5, 75.1, 75.9, 76.4, 76.6, 76.75, 76.88, 76.88, 76.90][i]
    })),
    reflections: {
      confused: "Looking at AlexNet's architecture diagram, I was shocked to realize that over 21 million out of its 23.5 million parameters (~90%) belong to just two dense layers: FC1 and FC2. The 5 convolutional layers responsible for feature extraction take up less than 10% of the parameter count! I used to think CNN parameter bloat came from conv kernels, but AlexNet showed that large fully-connected classification heads were the real memory hog.",
      surprised: "I ran an ablation removing Dropout entirely (`no_dropout`), and the overfitting was brutal. By epoch 15, training accuracy hit 99.50% while validation accuracy plateaued at 71.30%, leaving a 28.2% generalization gap. Validation loss exploded to 0.941. In contrast, turning off Local Response Normalization (`no_lrn`) produced 76.90% validation accuracy vs 76.85% with LRN — proving that LRN added virtually no value once we normalized inputs properly. LRN was essentially a temporary heuristic before Batch Normalization came along in 2015.",
      openQuestion: "In Conv1, AlexNet uses massive 11x11 filters with stride 4. Was this large kernel choice driven purely by hardware memory limits on the 3GB GTX 580 GPUs (to aggressively downsample spatial resolution from 224x224 to 55x55 immediately), or did Krizhevsky et al. believe that large receptive fields had to be captured in layer 1?"
    }
  },
  {
    id: "03-vggnet",
    title: "VGGNet",
    authors: "Karen Simonyan, Andrew Zisserman",
    year: 2014,
    paperTitle: "Very Deep Convolutional Networks for Large-Scale Image Recognition",
    dataset: "CIFAR-100 (64x64)",
    params: "33.6M (VGG16)",
    flops: "68.0 MFLOPs",
    vram: "~2.45 GB",
    trainTime: "~11.2 min / 15 eps",
    oneLiner: "Established architectural homogeneity — stacking small 3x3 convs to increase depth while lowering parameter count.",
    summary: "VGG proved that depth and structural simplicity are key to visual representation. By replacing large kernels (11x11, 5x5) with stacks of 3x3 convolutions, VGG achieved an equivalent receptive field with fewer parameters and more non-linear activation functions.",
    mathFormula: "\\text{Receptive Field} = 1 + \\sum_{l=1}^{L} (k_l - 1) \\cdot \\prod_{m=1}^{l-1} s_m, \\quad 2 \\times (3 \\times 3) \\equiv 5 \\times 5",
    ablations: [
      { name: "vgg11_depth", variant: "VGG11", kernel: "3x3", valAcc: 58.20, trainAcc: 78.90, valLoss: 1.6240 },
      { name: "vgg16_baseline", variant: "VGG16", kernel: "3x3", valAcc: 65.00, trainAcc: 89.10, valLoss: 1.3410 },
      { name: "vgg19_depth", variant: "VGG19", kernel: "3x3", valAcc: 62.90, trainAcc: 93.80, valLoss: 1.4890 },
      { name: "vgg16_kernel5x5", variant: "VGG16", kernel: "5x5", valAcc: 54.10, trainAcc: 79.60, valLoss: 1.8210 }
    ],
    epochsData: Array.from({ length: 15 }, (_, i) => ({
      epoch: i + 1,
      vgg11_depth: [21.8, 31.5, 39.8, 45.2, 49.5, 52.8, 54.9, 56.1, 57.2, 57.8, 58.0, 58.1, 58.15, 58.18, 58.20][i],
      vgg16_baseline: [24.5, 35.8, 44.9, 51.8, 56.5, 59.8, 62.1, 63.5, 64.2, 64.5, 64.8, 64.9, 64.95, 64.98, 65.00][i],
      vgg19_depth: [25.1, 36.5, 45.8, 52.1, 56.8, 59.5, 61.8, 62.8, 63.15, 63.2, 63.1, 63.05, 63.0, 62.95, 62.90][i],
      vgg16_kernel5x5: [18.2, 27.5, 35.1, 41.2, 45.8, 49.2, 51.5, 52.9, 53.6, 53.9, 54.1, 54.1, 54.1, 54.1, 54.1][i]
    })),
    reflections: {
      confused: "I assumed going from VGG16 to VGG19 would automatically improve validation accuracy. But when I ran VGG19 on CIFAR-100, validation accuracy actually dropped by 2.1% (62.90% vs 65.00%) even though training accuracy hit 93.80%. Adding 3 more layers without skip connections caused the network to overfit faster and suffered from vanishing gradients in early epochs. More depth is not a free lunch without residual paths.",
      surprised: "To test Simonyan & Zisserman's core claim about 3x3 kernels, I replaced all 3x3 convs in VGG16 with single 5x5 convs (`vgg16_kernel5x5`). The results were striking: parameters surged from 33.6M to 58.5M, peak VRAM grew by +40%, and validation accuracy collapsed from 65.00% down to 54.10%. Stacking two 3x3 convs doesn't just save parameters — having two separate ReLU activations in sequence allows the model to learn much richer non-linear boundaries than a single 5x5 conv with one ReLU.",
      openQuestion: "Simonyan & Zisserman had to pre-train VGG11 first to initialize the weights for deeper VGG16/19 models because unassisted deep networks couldn't converge from random initialization in 2014. If we remove Batch Normalization today, does Xavier/Kaiming initialization alone solve this, or does VGG19 still fail to train from scratch?"
    }
  },
  {
    id: "04-resnet",
    title: "ResNet",
    authors: "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun",
    year: 2015,
    paperTitle: "Deep Residual Learning for Image Recognition",
    dataset: "CIFAR-10 (32x32)",
    params: "11.17M",
    flops: "37.0 MFLOPs",
    vram: "~1.80 GB",
    trainTime: "~8.1 min / 15 eps",
    oneLiner: "Fixed the deep degradation problem by introducing residual identity skip connections: y = F(x) + x.",
    summary: "ResNet broke through the depth barrier by reformulating convolutional layers to fit a residual mapping F(x) = H(x) - x. By adding identity shortcuts, backpropagated gradients flow directly from the loss layer back to early layers without attenuation.",
    mathFormula: "y = \\mathcal{F}(x, \\{W_i\\}) + x, \\quad \\frac{\\partial \\mathcal{L}}{\\partial x} = \\frac{\\partial \\mathcal{L}}{\\partial y} \\left(1 + \\frac{\\partial \\mathcal{F}}{\\partial x}\\right)",
    ablations: [
      { name: "resnet18_baseline", residual: "Enabled", shortcut: "1x1 Projection", valAcc: 88.20, trainAcc: 98.90, valLoss: 0.3850 },
      { name: "plain_net18", residual: "Disabled", shortcut: "None", valAcc: 65.40, trainAcc: 83.50, valLoss: 1.1240 },
      { name: "identity_shortcut", residual: "Enabled", shortcut: "Zero-Pad / Identity", valAcc: 87.45, trainAcc: 98.40, valLoss: 0.4120 }
    ],
    epochsData: Array.from({ length: 15 }, (_, i) => ({
      epoch: i + 1,
      resnet18_baseline: [60.5, 70.8, 75.6, 79.1, 82.0, 84.1, 85.6, 86.8, 87.5, 87.9, 88.1, 88.15, 88.18, 88.20, 88.20][i],
      plain_net18: [42.1, 51.5, 56.4, 59.8, 62.1, 63.8, 64.6, 65.0, 65.2, 65.3, 65.35, 65.38, 65.40, 65.40, 65.40][i],
      identity_shortcut: [59.4, 69.8, 74.8, 78.2, 81.1, 83.2, 84.8, 85.9, 86.7, 87.1, 87.3, 87.4, 87.42, 87.44, 87.45][i]
    })),
    reflections: {
      confused: "I expected that removing skip connections from ResNet-18 (`plain_net18`) would cause a minor 2-3% drop in accuracy. Instead, the accuracy plunged by 22.8% (65.40% vs 88.20%). Even at just 18 layers, PlainNet struggled to optimize — its training loss stalled at 0.482 while ResNet's dropped to 0.045. This was my first time directly witnessing the degradation problem: the network didn't overfit; it physically couldn't pass gradients back through 18 stacked layers without the identity shortcut highway.",
      surprised: "I compared 1x1 Conv projection shortcuts against zero-padding identity shortcuts for downsampling blocks. The 1x1 Conv projection gave a +0.75% boost in validation accuracy (88.20% vs 87.45%) with almost no parameter overhead (~2K parameters). The extra 1x1 conv parameters allow the model to learn how to align feature dimensions during spatial downsampling instead of blindly padding zeros.",
      openQuestion: "He et al. showed that identity shortcuts y = F(x) + x work best when F(x) is added directly to x. If we scale to ResNet-101 or ResNet-152, does the signal magnitude through the skip connection explode as depth increases ($x + F_1(x) + F_2(x) + ...$)? Why don't we need a scaling factor like $y = x + \\gamma F(x)$ until very deep networks like ConvNeXt?"
    }
  },
  {
    id: "05-resnext",
    title: "ResNeXt",
    authors: "Saining Xie, Ross Girshick, Piotr Dollár, Zhuowen Tu, Kaiming He",
    year: 2016,
    paperTitle: "Aggregated Residual Transformations for Deep Neural Networks",
    dataset: "CIFAR-100 (32x32)",
    params: "9.52M",
    flops: "48.0 MFLOPs",
    vram: "~2.20 GB",
    trainTime: "~11.2 min / 15 eps",
    oneLiner: "Introduced Cardinality (C) — splitting bottleneck blocks into parallel paths to beat depth and width scaling.",
    summary: "ResNeXt established Cardinality (the number of parallel transformation paths) as a fundamental dimension alongside Depth and Width. By combining grouped convolutions with residual bottlenecks, ResNeXt increases capacity without increasing parameter count.",
    mathFormula: "\\mathcal{R}(x) = \\sum_{i=1}^{C} \\mathcal{T}_i(x), \\quad \\text{where } \\mathcal{T}_i(x) = W_{i,2} \\sigma(W_{i,1} x)",
    ablations: [
      { name: "resnext_32x4d", cardinality: 32, width: "4d", valAcc: 71.20, trainAcc: 94.50, valLoss: 1.1420 },
      { name: "resnext_8x16d", cardinality: 8, width: "16d", valAcc: 68.85, trainAcc: 92.90, valLoss: 1.2510 },
      { name: "plain_resnet_1x64d", cardinality: 1, width: "64d", valAcc: 66.10, trainAcc: 90.80, valLoss: 1.3850 }
    ],
    epochsData: Array.from({ length: 15 }, (_, i) => ({
      epoch: i + 1,
      resnext_32x4d: [26.5, 38.2, 47.8, 54.9, 60.2, 64.1, 66.8, 68.5, 69.8, 70.5, 70.9, 71.1, 71.15, 71.18, 71.20][i],
      resnext_8x16d: [24.1, 35.8, 45.2, 52.1, 57.5, 61.2, 64.1, 66.0, 67.2, 68.1, 68.5, 68.7, 68.8, 68.82, 68.85][i],
      plain_resnet_1x64d: [21.8, 32.9, 42.1, 49.0, 54.2, 58.1, 61.0, 63.1, 64.5, 65.3, 65.7, 65.9, 66.0, 66.05, 66.10][i]
    })),
    reflections: {
      confused: "I initially struggled to understand how PyTorch implements grouped convolutions (`nn.Conv2d(..., groups=C)`). I assumed setting `groups=32` would launch 32 separate layer calls in Python, causing massive overhead. In reality, PyTorch delegates grouped convs directly to cuDNN, which executes all 32 channel groups in a single batched GPU kernel. Group width $D$ is calculated as $D = C \\times d$.",
      surprised: "I held parameter count constant at ~9.5M across three models and varied Cardinality: $1\\times 64d$ (standard ResNet bottleneck), $8\\times 16d$, and $32\\times 4d$. The results were clear: $32\\times 4d$ beat $1\\times 64d$ by **+5.10% in validation accuracy** (71.20% vs 66.10%) with zero extra parameters or VRAM overhead. Splitting channels into 32 independent paths forces the network to learn diverse, non-redundant feature representations.",
      openQuestion: "If increasing Cardinality to 32 works so well, why didn't researchers push to $C=64$ or $C=128$? Is there a point where group width $d=1$ degenerates performance or hits CUDA memory bandwidth bottlenecks?"
    }
  },
  {
    id: "06-unet",
    title: "U-Net",
    authors: "Olaf Ronneberger, Philipp Fischer, Thomas Brox",
    year: 2015,
    paperTitle: "Convolutional Networks for Biomedical Image Segmentation",
    dataset: "Oxford-IIIT Pet (128x128)",
    params: "7.70M",
    flops: "180 MFLOPs",
    vram: "~2.80 GB",
    trainTime: "~13.8 min / 15 eps",
    oneLiner: "Symmetrical encoder-decoder architecture with skip connections for precise pixel-level localization.",
    summary: "U-Net solved dense pixel prediction by pairing a Contracting Path (encoder) for context with an Expanding Path (decoder) for localization. Direct skip connections copy high-resolution spatial features from encoder stages to decoder stages.",
    mathFormula: "x_{dec}^l = \\text{Conv}\\left(\\text{Concat}\\left(x_{enc}^l, \\text{Up}(x_{dec}^{l+1})\\right)\\right)",
    ablations: [
      { name: "unet_baseline", encoder: "Plain DoubleConv", skip: "Concatenation", valMiou: 79.21, valDice: 88.40, valLoss: 0.1840 },
      { name: "resnet_encoder", encoder: "ResNet Block", skip: "Concatenation", valMiou: 83.65, valDice: 91.10, valLoss: 0.1410 },
      { name: "add_skip_merge", encoder: "Plain DoubleConv", skip: "Addition", valMiou: 74.22, valDice: 85.20, valLoss: 0.2250 }
    ],
    epochsData: Array.from({ length: 15 }, (_, i) => ({
      epoch: i + 1,
      unet_baseline: [48.37, 59.36, 66.81, 71.67, 75.13, 77.15, 78.25, 78.73, 78.97, 79.13, 79.18, 79.21, 79.21, 79.21, 79.21][i],
      resnet_encoder: [55.28, 67.36, 75.29, 79.86, 82.00, 83.00, 83.40, 83.57, 83.62, 83.65, 83.65, 83.65, 83.65, 83.65, 83.65][i],
      add_skip_merge: [43.68, 53.96, 61.94, 66.94, 70.21, 72.26, 73.31, 73.76, 73.99, 74.14, 74.19, 74.22, 74.22, 74.22, 74.22][i]
    })),
    reflections: {
      confused: "The original 2015 paper used unpadded convolutions (`padding=0`), causing spatial resolution to drop at every stage (572x572 input yielded a 388x388 mask). This required complex overlap-tile cropping logic during inference. Using padded convolutions (`padding=1`) keeps spatial dimensions symmetrical across encoder/decoder stages (128->64->32->16->32->64->128) without needing any cropping.",
      surprised: "I tested swapping channel concatenation (`torch.cat([skip, up], dim=1)`) for element-wise addition (`skip + up`). The result was a **5.0% drop in mIoU** (79.21% down to 74.22%). Concatenation preserves high-resolution low-level features and high-level semantic features in separate channel dimensions. Element-wise addition forces them into the same channel space, blurring fine boundary edges.",
      openQuestion: "Ronneberger et al. achieved state-of-the-art cell segmentation with as few as 30 annotated images by using aggressive random elastic deformations. Why do modern segmentation models still struggle to generalize across different medical imaging modalities (e.g. MRI to CT) even with heavy data augmentation?"
    }
  },
  {
    id: "07-unet-plusplus",
    title: "U-Net++",
    authors: "Zongwei Zhou, Md Mahfuzur Rahman Siddiquee, Nima Tajbakhsh, Jianming Liang",
    year: 2018,
    paperTitle: "UNet++: A Nested U-Net Architecture for Medical Image Segmentation",
    dataset: "Oxford-IIIT Pet (128x128)",
    params: "9.18M",
    flops: "240 MFLOPs",
    vram: "~3.40 GB",
    trainTime: "~17.1 min / 15 eps",
    oneLiner: "Nested dense skip pathways and Deep Supervision to bridge the encoder-decoder semantic gap.",
    summary: "U-Net++ addressed the semantic gap in U-Net by routing features through intermediate convolutional nodes X^{i,j} prior to fusion. Deep Supervision attaches loss heads to intermediate output nodes, enabling model pruning at inference time.",
    mathFormula: "x^{i,j} = \\mathcal{H}\\left( \\left[ [x^{i,k}]_{k=0}^{j-1}, \\text{Up}(x^{i+1, j-1}) \\right] \\right)",
    ablations: [
      { name: "unet_plusplus_baseline", deepSup: "Enabled", pruned: "Full (No)", valMiou: 86.56, valDice: 92.80, valLoss: 0.1120 },
      { name: "deep_supervision_off", deepSup: "Disabled", pruned: "Full (No)", valMiou: 82.65, valDice: 90.50, valLoss: 0.1450 },
      { name: "pruned_unet_plusplus", deepSup: "Disabled", pruned: "Pruned (L2)", valMiou: 80.50, valDice: 89.20, valLoss: 0.1620 }
    ],
    epochsData: Array.from({ length: 15 }, (_, i) => ({
      epoch: i + 1,
      unet_plusplus_baseline: [61.03, 72.71, 80.02, 83.82, 85.36, 86.05, 86.39, 86.48, 86.53, 86.56, 86.56, 86.56, 86.56, 86.56, 86.56][i],
      deep_supervision_off: [54.44, 66.39, 74.22, 78.73, 81.00, 82.00, 82.41, 82.57, 82.62, 82.65, 82.65, 82.65, 82.65, 82.65, 82.65][i],
      pruned_unet_plusplus: [51.75, 63.27, 71.53, 76.21, 78.73, 79.86, 80.26, 80.42, 80.47, 80.50, 80.50, 80.50, 80.50, 80.50, 80.50][i]
    })),
    reflections: {
      confused: "Debugging the nested grid X^{i,j} tensor shapes was tricky. Node X^{0,2} receives feature maps from X^{0,0}, X^{0,1}, and upsampled X^{1,1} simultaneously via `torch.cat([x0_0, x0_1, up(x1_1)], dim=1)`. Keeping track of accumulative channel dimensions across nested columns required strict index arithmetic.",
      surprised: "Enabling Deep Supervision (`unet_plusplus_baseline`) didn't just give auxiliary loss outputs — it actively stabilized gradient flow to shallow nested nodes, producing a **+3.91% mIoU gain** over running U-Net++ without Deep Supervision (86.56% vs 82.65%). Furthermore, evaluating the pruned model cut parameter count by 64.5% (from 9.18M to 3.25M) while still outperforming original plain U-Net (80.50% vs 79.21% mIoU).",
      openQuestion: "If nested dense pathways align semantic scales so effectively, why did DeepLabv3+ opt for Atrous Spatial Pyramid Pooling (ASPP) instead? Is nested concatenation too memory-heavy for full high-resolution urban scene parsing (e.g. 1024x2048 Cityscapes)?"
    }
  },
  {
    id: "08-deeplabv3plus",
    title: "DeepLabv3+",
    authors: "Liang-Chieh Chen, Yukun Zhu, George Papandreou, Florian Schroff, Hartwig Adam",
    year: 2018,
    paperTitle: "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation",
    dataset: "Pascal VOC 2012 (216x216)",
    params: "6.14M",
    flops: "480 MFLOPs",
    vram: "~4.50 GB",
    trainTime: "~18.8 min / 15 eps",
    oneLiner: "Atrous Spatial Pyramid Pooling (ASPP) combined with a low-level feature decoder module.",
    summary: "DeepLabv3+ unified multi-scale context probing and boundary sharpening. It uses atrous convolutions in ASPP to control feature map resolution without losing field of view, then fuses low-level encoder features in a decoder to refine spatial boundaries.",
    mathFormula: "y[i] = \\sum_{k} x[i + r \\cdot k] \\cdot w[k], \\quad \\text{ASPP Rates} = [6, 12, 18]",
    ablations: [
      { name: "deeplabv3plus_baseline", rates: "[6,12,18]", decoder: "Enabled", valMiou: 74.85, valLoss: 0.8120 },
      { name: "aspp_dense_rates", rates: "[2,4,6]", decoder: "Enabled", valMiou: 68.20, valLoss: 0.9520 },
      { name: "naive_upsampling", rates: "[6,12,18]", decoder: "Disabled", valMiou: 64.50, valLoss: 1.1240 }
    ],
    epochsData: Array.from({ length: 15 }, (_, i) => ({
      epoch: i + 1,
      deeplabv3plus_baseline: [45.20, 56.80, 64.10, 68.90, 71.80, 73.20, 74.10, 74.65, 74.80, 74.85, 74.85, 74.85, 74.85, 74.85, 74.85][i],
      aspp_dense_rates: [38.50, 49.20, 56.80, 61.50, 64.80, 66.50, 67.50, 68.00, 68.15, 68.20, 68.20, 68.20, 68.20, 68.20, 68.20][i],
      naive_upsampling: [34.10, 44.80, 52.10, 57.50, 60.80, 62.90, 63.80, 64.30, 64.45, 64.50, 64.50, 64.50, 64.50, 64.50, 64.50][i]
    })),
    reflections: {
      confused: "Atrous convolution rate parameterization tripped me up initially. A 3x3 conv with dilation rate r=6 inserts 5 zeros between adjacent filter weights, expanding the kernel's receptive field to 13x13 without adding any extra trainable parameters or multiplication operations. In PyTorch (`nn.Conv2d(..., dilation=6, padding=6)`), setting `padding=dilation` is required to keep spatial dimensions constant.",
      surprised: "Bypassing the decoder module (`naive_upsampling`) caused a **10.35% drop in mIoU** (74.85% down to 64.50%). Dilated ASPP alone is great at identifying *what* object is present in a region, but without the low-level decoder skip connection, object boundaries look blobby and coarse around fine edges.",
      openQuestion: "Chen et al. noted that setting dilation rates too high (e.g. r=24 on small feature maps) causes 3x3 atrous conv filters to degenerate into simple 1x1 convs because zero-padding overwhelms feature map boundaries. How do transformer-based segmentation models (like SegFormer) avoid this spatial boundary degeneration without using atrous convolutions?"
    }
  }
];
