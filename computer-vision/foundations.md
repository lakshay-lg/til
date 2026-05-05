# CV Foundations — CNN, Architectures, BatchNorm

---

## Table of Contents
1. [NN vs CNN — The Core Difference](#1-nn-vs-cnn--the-core-difference)
2. [CNN Deep Dive](#2-cnn-deep-dive)
3. [Architecture Progression](#3-architecture-progression)
4. [Batch Normalization](#4-batch-normalization)

---

## 1. NN vs CNN — The Core Difference

### Plain Neural Network (NN / Fully Connected)
- Every neuron in layer N connects to **every** neuron in layer N+1
- Input must be a **flat vector** — a 224×224 RGB image = 150,528 numbers fed in at once
- No spatial awareness — pixel at (10,10) and (11,10) are treated as completely unrelated inputs
- The network has to rediscover spatial structure from scratch, with a massive number of parameters

### CNN — Built for Spatial Data
A CNN adds one key idea: **local connectivity via sliding filters.**

Instead of every pixel connecting to every neuron:
- A small filter (e.g. 3×3) slides across the image one patch at a time
- Does a dot product at each position → one output value
- Slide across the whole image → produces a **feature map**

**Two key properties:**
- **Weight sharing** — the same filter is reused across the entire image (a vertical edge detector works everywhere, not just in the top-left)
- **Parameter efficiency** — a 3×3 filter has only 9 weights, shared across the whole image

### Side-by-Side

| Property | NN | CNN |
|---|---|---|
| Input | Flat vector | Grid (image, video) |
| Connectivity | Every → Every | Local patches only |
| Weight sharing | No | Yes (same filter slides) |
| Good for | Tabular data, embeddings | Images, video, spatial data |

### PyTorch mental model
```python
nn.Linear(in, out)                        # Fully connected layer — NN
nn.Conv2d(in_ch, out_ch, kernel_size)     # Convolutional layer — CNN
```
A CNN is just a NN where some layers are convolutional. Most CNNs end with a few `nn.Linear` layers for final classification.

---

## 2. CNN Deep Dive

### The Convolution Operation
A filter (kernel) is a small matrix of weights (e.g. 3×3). It slides over the input image with a given **stride**, performing element-wise multiplication + sum at each position.

```
Input patch:    Filter:      Output value:
1 2 3           1 0 -1       (1×1 + 2×0 + 3×-1) +
4 5 6     ×     1 0 -1   =   (4×1 + 5×0 + 6×-1) + ... = single number
7 8 9           1 0 -1
```

This single number becomes one pixel in the **feature map**.

### Key Parameters

| Term | Meaning |
|---|---|
| **Stride** | How many pixels the filter moves each step. Stride=2 → halves the output size |
| **Padding (same)** | Zero-pad input so output has same spatial size as input |
| **Padding (valid)** | No padding — output shrinks |
| **Feature map** | The output of one filter applied to the input. Each filter detects a different pattern (edges, corners, textures) |

### Receptive Field
The region of the original input that influences one neuron's output. Deeper layers have a larger receptive field — they "see" a bigger chunk of the original image, allowing detection of complex shapes.

### Pooling
Downsamples the feature map to reduce spatial size and computation.

- **Max pooling** — takes the maximum value in each window. Retains strongest activations.
- **Average pooling** — takes the mean. Smoother.
- **Why it helps:** Translation invariance — a small shift in the object doesn't change the pooled output much.

---

## 3. Architecture Progression

### LeNet (1998) → AlexNet (2012) → VGG (2014)

| Model | Key contribution |
|---|---|
| **LeNet** | First practical CNN. Small, designed for digit recognition (MNIST) |
| **AlexNet** | Proved deep CNNs work on large-scale data (ImageNet). Introduced ReLU, dropout, GPU training |
| **VGG** | Showed depth matters. Simple stacking of 3×3 conv layers. VGG-16, VGG-19. Easy to understand but slow |

**Why ReLU matters (AlexNet's real contribution):**
- Sigmoid/tanh saturate → gradients vanish in deep nets
- ReLU = max(0, x) — doesn't saturate for positive values → gradients flow better

### ResNet (2015)
**Problem:** Beyond ~20 layers, plain deep networks actually got *worse* — not just overfitting, training error itself went up. Gradients vanish through too many layers.

**Fix — Skip Connections (Residual Connections):**
```
Input x
  │
  ├──→ Conv → BN → ReLU → Conv → BN
  │                               │
  └──────────────────────────────(+) → ReLU → Output
```

Instead of learning the full mapping H(x), the layers learn the **residual** F(x) = H(x) - x. If the optimal mapping is close to identity, the layers just learn F(x) ≈ 0, which is easy.

- Gradients flow directly through the skip connection → no vanishing gradient
- Enabled training of 50, 101, 152 layer networks
- **ResNet-50 is the default backbone** in most production CV pipelines today

### EfficientNet (2019)
**Problem:** When scaling CNNs, people arbitrarily made them deeper OR wider OR used higher resolution. Nobody asked: what's the optimal combination of all three?

**Fix — Compound Scaling:**
Scale all three dimensions simultaneously using a fixed ratio:
- **Depth** — more layers
- **Width** — more filters per layer
- **Resolution** — larger input image

The insight: doubling resolution without deepening the network wastes the extra detail — the network can't make use of it.

**Result:** EfficientNet-B0 to B7 — same architecture, scaled progressively. B0 is tiny and fast, B7 is large and accurate. Best accuracy-per-FLOP when released (2019). Common backbone when you need ResNet-level accuracy but care about inference speed.

**The short version:**
> EfficientNet introduced compound scaling — scaling depth, width, and resolution together using a fixed coefficient, giving better accuracy-per-FLOP than scaling any single dimension.

### Vision Transformers (ViT)
Traditional CNNs use local filters. Transformers use **self-attention** — every patch attends to every other patch globally.

- ViT splits the image into fixed patches (e.g. 16×16), treats each as a token, feeds through a Transformer encoder
- Outperforms CNNs at scale (needs more data), but heavier → not yet common in real-time edge pipelines
- **Modern direction:** Hybrid models — CNN for feature extraction, Transformer for global reasoning

---

## 4. Batch Normalization

### What problem does it solve?
During training, the distribution of inputs to each layer keeps shifting as the weights of the previous layer change. This is called **internal covariate shift**. It slows training because each layer has to continuously adapt to a moving target distribution.

### What it does
For each mini-batch, for each feature/channel:
1. Compute mean μ and variance σ² across the batch
2. Normalize: `x̂ = (x - μ) / √(σ² + ε)`
3. Scale and shift: `y = γ·x̂ + β` where γ and β are **learnable** parameters

The learnable γ and β allow the network to undo the normalization if it turns out to be unhelpful for that layer.

### Benefits
- Allows higher learning rates → faster training
- Acts as mild regularization (each sample is normalized relative to its batch → slight noise)
- Reduces sensitivity to weight initialization
- Often reduces the need for Dropout

### Where does it go?
Convention: **Conv → BatchNorm → ReLU**

Some papers argue for BatchNorm after ReLU, but Conv → BN → ReLU is the standard you'll see in ResNet and most production code.

### At inference time
During inference, you don't have a batch. BatchNorm uses the **running mean and variance** computed as a moving average during training. These are frozen in eval mode.

```python
model.eval()  # In PyTorch, this switches BN to use running stats
```

**The short version:**
> BatchNorm normalizes layer inputs per mini-batch to stabilize training, then applies learnable scale and shift. It reduces internal covariate shift, allows higher learning rates, and often replaces dropout.
