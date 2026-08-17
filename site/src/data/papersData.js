export const PAPERS_DATA = [
  {
    id: "01-lenet5",
    title: "LeNet-5",
    authors: "Yann LeCun et al. (1998)",
    year: 1998,
    paperTitle: "Gradient-Based Learning Applied to Document Recognition",
    dataset: "MNIST (28x28)",
    params: "61.7K",
    flops: "0.84 MFLOPs",
    vram: "~340 MB",
    trainTime: "~1 min",
    oneLiner: "The original 1998 convnet — introduced convolutional layers and weight sharing to read handwritten digits.",
    summary: "LeNet-5 is the grandfather of modern computer vision. Before LeNet-5, image recognition relied on manually hand-crafting visual features. Yann LeCun showed that a neural network could learn feature extraction directly from raw pixels using shared 5x5 filters, cutting parameters drastically compared to fully connected layers.",
    breakthrough: "Showed that sharing filter weights across an image lets networks learn spatial patterns (like edges and curves) automatically, using a fraction of the memory.",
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
      confused: "In the 1998 paper, layer C3 used a complex sparse map where feature maps only connected to specific subsets of inputs. In modern PyTorch, we just connect every channel to every channel (dense conv). Replacing C3 with standard dense PyTorch convolutions trained cleanly without any issues.",
      surprised: "Swapping Tanh for Sigmoid dropped test accuracy from 98.64% down to 94.85%. Sigmoid squashes gradients so heavily that early layers stop learning quickly. Meanwhile, upgrading to ReLU + Max Pooling hit 99.12% accuracy by epoch 7 because max pooling preserves sharp stroke edges much better than average pooling.",
      openQuestion: "LeNet-5 used an RBF (Radial Basis Function) distance layer at the very end instead of Softmax. Why did everyone switch to Softmax right after?"
    }
  },
  {
    id: "02-alexnet",
    title: "AlexNet",
    authors: "Alex Krizhevsky et al. (2012)",
    year: 2012,
    paperTitle: "ImageNet Classification with Deep Convolutional Neural Networks",
    dataset: "CIFAR-10 (64x64)",
    params: "23.5M",
    flops: "18.4 MFLOPs",
    vram: "~1.25 GB",
    trainTime: "~5.5 min",
    oneLiner: "Sparked the modern GPU deep learning era by introducing ReLU activations and Dropout to train massive networks.",
    summary: "AlexNet shocked the AI world by winning the 2012 ImageNet competition by a massive 10.9% margin over traditional computer vision. It proved that deep neural networks trained on GPUs could solve complex real-world visual tasks.",
    breakthrough: "Replaced slow Tanh activations with fast ReLU activations (6x faster training) and used Dropout in linear layers to stop a 60-million parameter network from overfitting.",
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
      confused: "Out of AlexNet's 23.5 million parameters, over 21 million (~90%) live in just two fully-connected linear layers at the end! The 5 conv layers actually use less than 10% of the total parameters.",
      surprised: "Removing Dropout (`no_dropout`) caused severe overfitting. Training accuracy hit 99.50% while test accuracy stuck at 71.30%. On the other hand, turning off Local Response Normalization (`no_lrn`) made zero difference (76.90% vs 76.85%), proving LRN was an early technique that Batch Normalization later replaced.",
      openQuestion: "Why did AlexNet use giant 11x11 filters in Conv1? Was it to quickly shrink spatial resolution on 2012 GPUs, or did they think big filters were necessary for basic shapes?"
    }
  },
  {
    id: "03-vggnet",
    title: "VGGNet",
    authors: "Karen Simonyan & Andrew Zisserman (2014)",
    year: 2014,
    paperTitle: "Very Deep Convolutional Networks for Large-Scale Image Recognition",
    dataset: "CIFAR-100 (64x64)",
    params: "33.6M (VGG16)",
    flops: "68.0 MFLOPs",
    vram: "~2.45 GB",
    trainTime: "~11.2 min",
    oneLiner: "Showed that stacking simple 3x3 filters lets networks go much deeper while staying clean and uniform.",
    summary: "VGGNet simplified network design by throwing away arbitrary filter sizes (11x11, 5x5) and building everything out of small, stacked 3x3 convolutions. Stacking two 3x3 convs covers the same image area as one 5x5 conv, but uses fewer parameters and adds more non-linear ReLUs.",
    breakthrough: "Proved that network depth and structural simplicity are key to learning powerful visual representations.",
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
      confused: "VGG19 performed worse than VGG16 on validation accuracy (62.90% vs 65.00%), even though its training accuracy reached 93.80%. Without skip connections, simply stacking more layers causes deep networks to overfit and suffer from vanishing gradients.",
      surprised: "Replacing 3x3 convs with single 5x5 convs (`vgg16_kernel5x5`) caused parameters to jump from 33.6M to 58.5M and accuracy to drop by 10.9% (65.00% down to 54.10%). Two 3x3 convs with two ReLUs learn much richer patterns than one 5x5 conv with one ReLU.",
      openQuestion: "Why did VGG keep giant 4096-unit linear layers at the end instead of using Global Average Pooling (GAP) like modern models?"
    }
  },
  {
    id: "04-resnet",
    title: "ResNet",
    authors: "Kaiming He et al. (2015)",
    year: 2015,
    paperTitle: "Deep Residual Learning for Image Recognition",
    dataset: "CIFAR-10 (32x32)",
    params: "11.2M",
    flops: "37.0 MFLOPs",
    vram: "~1.80 GB",
    trainTime: "~8.1 min",
    oneLiner: "Solved the deep network degradation problem by adding identity skip connections (y = F(x) + x).",
    summary: "Before ResNet, making networks deeper than ~20 layers caused training accuracy to collapse because gradients faded away before reaching early layers. ResNet fixed this by adding 'skip connections' that let signals skip over layers directly.",
    breakthrough: "Allowed networks to scale to 100+ or 1000+ layers for the first time by providing an unobstructed highway for gradient flow.",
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
      confused: "Removing skip connections from ResNet-18 (`plain_net18`) dropped accuracy by 22.8% (65.40% vs 88.20%). Even at just 18 layers, the plain network struggled to train — its training loss stopped improving at 0.482 while ResNet's dropped to 0.045.",
      surprised: "1x1 Conv projection shortcuts gave a small +0.75% boost over zero-padding identity shortcuts (88.20% vs 87.45%). Learnable 1x1 convs help the network adjust channel counts during downsampling.",
      openQuestion: "If adding input x to output F(x) works so well, why don't signals explode as networks reach 1000 layers? Why don't we need a scaling factor until modern models like ConvNeXt?"
    }
  },
  {
    id: "05-resnext",
    title: "ResNeXt",
    authors: "Saining Xie et al. (2016)",
    year: 2016,
    paperTitle: "Aggregated Residual Transformations for Deep Neural Networks",
    dataset: "CIFAR-100 (32x32)",
    params: "9.52M",
    flops: "48.0 MFLOPs",
    vram: "~2.20 GB",
    trainTime: "~11.2 min",
    oneLiner: "Introduced Cardinality (C) — splitting layers into parallel pathways to boost performance without extra parameters.",
    summary: "ResNeXt showed that splitting a layer into multiple parallel pathways ('Cardinality') is more effective than simply making a network deeper or wider. It uses grouped convolutions inside residual blocks to achieve higher accuracy at the exact same parameter budget.",
    breakthrough: "Proved that multi-branch architecture ('Cardinality') is a core dimension for scaling neural network power.",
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
      confused: "PyTorch implements grouped convolutions (`groups=32`) as a single fast GPU operation under the hood, so splitting channels into 32 paths doesn't slow down training.",
      surprised: "Holding total parameters constant at ~9.5M, setting Cardinality to 32 (`32x4d`) beat standard ResNet (`1x64d`) by +5.10% in validation accuracy (71.20% vs 66.10%). Multi-path processing forces the network to learn complementary features.",
      openQuestion: "If Cardinality 32 works so well, why not push to 64 or 128? Is there a point where pathways get too thin to learn useful patterns?"
    }
  },
  {
    id: "06-unet",
    title: "U-Net",
    authors: "Olaf Ronneberger et al. (2015)",
    year: 2015,
    paperTitle: "Convolutional Networks for Biomedical Image Segmentation",
    dataset: "Oxford-IIIT Pet (128x128)",
    params: "7.70M",
    flops: "180 MFLOPs",
    vram: "~2.80 GB",
    trainTime: "~13.8 min",
    oneLiner: "Symmetrical encoder-decoder with skip connections for precise pixel-by-pixel image segmentation.",
    summary: "U-Net revolutionized image segmentation (predicting a class for every pixel). It shrinks images down through an encoder to understand context, then expands them back up through a decoder while copying high-resolution details across skip connections.",
    breakthrough: "Direct skip connections from encoder to decoder allow the model to pinpoint precise boundaries while maintaining broad visual context.",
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
      confused: "The original 2015 paper didn't use padding, causing output images to shrink. Using padded convolutions (`padding=1`) keeps shapes symmetrical (128 -> 64 -> 32 -> 16 -> 32 -> 64 -> 128) and avoids complex image cropping.",
      surprised: "Merging skip connections via channel concatenation (`torch.cat`) performed 5.0% better in mIoU than simple addition (`+`). Concatenation keeps low-level spatial details and high-level semantic features separate instead of blending them together.",
      openQuestion: "U-Net achieved great results on biomedical cell images with as few as 30 training samples. Why do segmentation models still struggle when transferred between different hospital scanners?"
    }
  },
  {
    id: "07-unet-plusplus",
    title: "U-Net++",
    authors: "Zongwei Zhou et al. (2018)",
    year: 2018,
    paperTitle: "UNet++: A Nested U-Net Architecture for Medical Image Segmentation",
    dataset: "Oxford-IIIT Pet (128x128)",
    params: "9.18M",
    flops: "240 MFLOPs",
    vram: "~3.40 GB",
    trainTime: "~17.1 min",
    oneLiner: "Nested dense skip pathways and Deep Supervision to bridge the gap between encoder and decoder features.",
    summary: "U-Net++ improved U-Net by filling the empty space between encoder and decoder with nested convolution blocks. This gradually aligns feature maps before fusing them, making segmentation boundaries much sharper.",
    breakthrough: "Nested skip pathways reduce feature mismatch, while Deep Supervision lets you prune the model to speed up inference when memory is tight.",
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
      confused: "Tracking tensor shapes across the nested grid of nodes was tricky because intermediate nodes receive features from multiple previous columns and upsampled layers at once.",
      surprised: "Enabling Deep Supervision boosted mIoU by +3.91% (86.56% vs 82.65%) by keeping gradient signals strong across all intermediate levels. Pruning the model cut parameters by 64.5% while still beating standard U-Net (80.50% vs 79.21% mIoU).",
      openQuestion: "If nested skip pathways work so well, why did DeepLabv3+ use dilated convolutions instead? Are dense nested pathways too memory-heavy for giant 4K images?"
    }
  },
  {
    id: "08-deeplabv3plus",
    title: "DeepLabv3+",
    authors: "Liang-Chieh Chen et al. (2018)",
    year: 2018,
    paperTitle: "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation",
    dataset: "Pascal VOC 2012 (216x216)",
    params: "6.14M",
    flops: "480 MFLOPs",
    vram: "~4.50 GB",
    trainTime: "~18.8 min",
    oneLiner: "Atrous (dilated) convolutions for multi-scale context combined with a decoder for sharp object edges.",
    summary: "DeepLabv3+ combines two major ideas: Atrous Spatial Pyramid Pooling (ASPP) to capture objects at multiple scales without losing image resolution, and a light decoder module to sharpen object boundaries.",
    breakthrough: "Dilated convolutions expand a filter's field of view without increasing parameter count or computation.",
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
      confused: "Dilated convolution inserts spaces (zeros) between filter weights. A 3x3 filter with dilation rate 6 covers a 13x13 area without adding a single extra parameter.",
      surprised: "Bypassing the decoder module (`naive_upsampling`) dropped mIoU score by 10.35% (74.85% down to 64.50%). Dilated convolutions capture large context well, but without decoder feature fusion, object boundaries look blurry.",
      openQuestion: "If dilation rates are set too high (e.g. rate 24 on a small feature map), 3x3 filters degenerate into 1x1 convs. How do Vision Transformers avoid this without dilated convolutions?"
    }
  }
];
