# Object Detection — YOLO, IoU, NMS, Segmentation

---

## Table of Contents
1. [Two-Stage vs One-Stage Detectors](#1-two-stage-vs-one-stage-detectors)
2. [YOLO — You Only Look Once](#2-yolo--you-only-look-once)
3. [IoU — Intersection over Union](#3-iou--intersection-over-union)
4. [NMS — Non-Maximum Suppression](#4-nms--non-maximum-suppression)
5. [Detection vs Segmentation](#5-detection-vs-segmentation)

---

## 1. Two-Stage vs One-Stage Detectors

| | Two-Stage (e.g. Faster R-CNN) | One-Stage (e.g. YOLO) |
|---|---|---|
| Step 1 | Propose regions that might contain objects (RPN) | Directly predict all boxes in one pass |
| Step 2 | Classify each proposed region | — |
| Accuracy | Higher (especially small objects) | Slightly lower |
| Speed | Slow (~5-7 FPS) | Fast (real-time, 30-60+ FPS) |
| Use case | When accuracy matters most | When speed matters (video, edge) |

---

## 2. YOLO — You Only Look Once

**Core idea:** Divide the image into an S×S grid (e.g. 7×7). Each grid cell is responsible for detecting objects whose **center falls within that cell**. All predictions happen in a **single forward pass** through the network.

### What each grid cell predicts
- `(x, y)` — center of bounding box relative to cell
- `(w, h)` — width and height relative to whole image
- `confidence` — P(object exists) × IoU(predicted, ground truth)
- `class probabilities` — P(class | object exists)

**Final score = confidence × class probability**

**The problem this creates:** A 7×7 grid with multiple box predictions per cell = hundreds of candidate boxes, most overlapping. This is where NMS comes in.

### YOLO Versions

| Version | What changed |
|---|---|
| YOLOv1 | Original grid-based idea |
| YOLOv3 | Multi-scale detection — predicts at 3 different scales to catch small AND large objects |
| YOLOv5/v8 | What people actually use today. PyTorch-native, fast, well-supported. YOLOv8 is the current standard |

Know v1 conceptually. Know that v8 is the current standard. Multi-scale (v3+) matters when you're working with objects of varying sizes.

---

## 3. IoU — Intersection over Union

Measures how much two bounding boxes overlap.

```
IoU = Area of Overlap / Area of Union
```

### Worked example
```
Box A: [x1=10, y1=10, x2=50, y2=50]
Box B: [x1=30, y1=30, x2=70, y2=70]

Overlap area = (50-30) × (50-30) = 400
Union area   = Area(A) + Area(B) - Overlap = 1600 + 1600 - 400 = 2800
IoU          = 400 / 2800 ≈ 0.14
```

| IoU value | Interpretation |
|---|---|
| = 1.0 | Perfect overlap — identical boxes |
| > 0.5 | Generally considered a good detection |
| = 0.0 | No overlap at all |

### Where IoU is used
- **During training** — match predictions to ground truth boxes
- **During NMS** — decide which boxes are duplicates

---

## 4. NMS — Non-Maximum Suppression

After YOLO runs, you have hundreds of overlapping boxes for the same object. NMS cleans them up.

### The problem
```
Box 1 — 92% confidence  ← want to KEEP
Box 2 — 87% confidence  (overlaps Box 1 heavily — should REMOVE)
Box 3 — 45% confidence  (overlaps Box 1 heavily — should REMOVE)
Box 4 — 78% confidence  (different location, different object — KEEP)
```

### The algorithm (per class)
1. Sort all boxes by confidence score (descending)
2. Pick the top box → **keep it**
3. Calculate IoU of that box with every remaining box
4. Remove any box with IoU > threshold (e.g. 0.5) — these are duplicates
5. Repeat from step 2 with remaining boxes

**One line:** NMS greedily keeps the most confident box and removes anything that overlaps too much with it.

### Threshold is a knob
- **Lower threshold** → more aggressive, removes more boxes. Risk: accidentally removing valid nearby objects.
- **Higher threshold** → more permissive, keeps more boxes. Risk: duplicate detections on the same object.

---

## 5. Detection vs Segmentation

| Task | Output | Example |
|---|---|---|
| **Classification** | Single class label for the whole image | "This image contains a cat" |
| **Object Detection** | Bounding box + class per object | "Cat at [100,200,300,400]" |
| **Semantic Segmentation** | Class label per pixel — no instance distinction | Every road pixel = "road", every car pixel = "car" |
| **Instance Segmentation** | Pixel-level mask per individual object | Car 1 mask, Car 2 mask (even if they overlap) |

**The short version:**
> Detection gives you bounding boxes; segmentation gives you pixel-level masks. Semantic segmentation labels every pixel by category but can't separate two cars of the same class. Instance segmentation does — it gives a mask per individual object.

### Common models
- Detection: YOLO, Faster R-CNN, SSD
- Semantic: FCN, DeepLab, SegNet
- Instance: Mask R-CNN (extends Faster R-CNN with a mask prediction head)
