# til — Today I Learned

Personal concept notes on things I've learned — how things actually work, what the gotchas are, and why certain design decisions exist. Written for future-me who forgot.

---

## Topics

### Computer Vision

| File | What's inside |
|---|---|
| [foundations.md](computer-vision/foundations.md) | NN vs CNN, convolution mechanics, architecture progression (LeNet → ResNet → EfficientNet → ViT), BatchNorm |
| [object-detection.md](computer-vision/object-detection.md) | Two-stage vs one-stage detectors, YOLO, IoU, NMS, detection vs segmentation |
| [object-tracking.md](computer-vision/object-tracking.md) | Optical flow (Lucas-Kanade, Farneback), SORT, DeepSORT |
| [opencv-cpp.md](computer-vision/opencv-cpp.md) | Image basics, BGR gotcha, `cv::Mat` shallow copy behaviour, C++ memory traps |

---

## How these notes are structured

Each file leads with a **Table of Contents**, covers concepts with enough depth to understand the *why*, and ends with callout blocks (`> `) that work as quick review prompts.

To skim all review prompts across a topic:

```sh
grep -h "^> " computer-vision/*.md
```

---

## Adding a new note

1. Pick or create a topic folder.
2. Write the note — focus on what was non-obvious, not what a doc page already covers.
3. Update the folder's `README.md` table and this file.
