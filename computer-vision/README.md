# computer-vision

Concept notes on CV — how things work, what the gotchas are, and why certain design decisions exist.

## What's here

| File | What it covers |
|---|---|
| [foundations.md](foundations.md) | NN vs CNN, convolution mechanics, architecture progression (LeNet → ResNet → EfficientNet → ViT), BatchNorm |
| [object-detection.md](object-detection.md) | Two-stage vs one-stage detectors, YOLO, IoU, NMS, detection vs segmentation |
| [object-tracking.md](object-tracking.md) | Optical flow (Lucas-Kanade, Farneback), SORT, DeepSORT |
| [opencv-cpp.md](opencv-cpp.md) | Image basics, BGR gotcha, cv::Mat shallow copy behaviour, C++ memory traps |

## Review questions

Scattered throughout each file under "The short version" sections. If you want a consolidated list, grep for `> ` blocks.
