# Object Tracking — Optical Flow, SORT, DeepSORT

---

## Table of Contents
1. [Detection vs Tracking](#1-detection-vs-tracking)
2. [Optical Flow](#2-optical-flow)
3. [SORT](#3-sort--simple-online-and-real-time-tracking)
4. [DeepSORT](#4-deepsort)
5. [SORT vs DeepSORT](#5-sort-vs-deepsort)

---

## 1. Detection vs Tracking

| | Object Detection | Object Tracking |
|---|---|---|
| Scope | Single frame | Across video frames |
| Output | Bounding boxes + classes | Bounding boxes + **consistent IDs** |
| Challenge | Is there a car here? | Is this the same car from frame 47? |

Detection tells you *what* is in a frame. Tracking tells you *which object is which* across time.

---

## 2. Optical Flow

The pattern of apparent motion of objects between two consecutive frames, caused by movement of the object or camera.

### Lucas-Kanade (sparse)
Tracks a set of feature points (corners) rather than every pixel.

1. Pick feature points in frame t (e.g. corners via Shi-Tomasi detector)
2. For each point, find where it moved to in frame t+1 using a local patch comparison
3. Output: velocity vector `(vx, vy)` per feature point

```python
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None)
# p0 = initial feature points
# p1 = where they moved to in next frame
good_new = p1[status == 1]
good_old = p0[status == 1]
```

### Farneback (dense)
Computes flow for **every pixel** in the frame, not just corners. More compute but richer motion field. Useful for background subtraction, motion segmentation.

### Where optical flow fits in tracking
Optical flow can be fed into the Kalman filter prediction step to give a better velocity estimate before the next detection arrives — this is how some enhanced versions of DeepSORT work.

---

## 3. SORT — Simple Online and Real-Time Tracking

The baseline multi-object tracking algorithm. Fast and easy to implement.

### Two components

**Kalman filter** — predicts where each tracked object will be in the next frame based on its current position and estimated velocity. Runs even when no detection comes in.

**Hungarian algorithm** — solves the assignment problem: given N detections and M existing tracks, which detection belongs to which track? Minimizes total IoU cost across all assignments.

### How a frame is processed
1. Kalman filter predicts new position for all existing tracks
2. YOLO (or any detector) produces detections for current frame
3. Hungarian algorithm matches detections to predicted track positions using IoU
4. Matched tracks get updated with the new detection
5. Unmatched detections → new tracks
6. Tracks with no match for N frames → deleted

### Limitation
SORT's association metric is purely IoU — bounding box overlap. When two objects occlude each other or one disappears for a few frames, SORT loses the track and assigns a new ID when it reappears. High identity-switch rate.

---

## 4. DeepSORT

Extends SORT by adding a **deep appearance feature extractor** — a small CNN trained to recognize object identity from its visual appearance.

### Two branches

**Motion branch** (inherited from SORT)
- Kalman filter + Hungarian algorithm on bounding box IoU
- Same as SORT

**Appearance branch** (new)
- CNN extracts a feature vector for each detection
- Stores features from the last 100 frames per tracklet (a feature bank)
- When associating detections to tracks, uses **cosine distance** on appearance features alongside IoU

### Why this helps
Even if an object is occluded for several frames, its appearance features are stored in the bank. When it reappears, the appearance match re-links it to its original track ID.

---

## 5. SORT vs DeepSORT

| | SORT | DeepSORT |
|---|---|---|
| Association metric | IoU only | IoU + appearance features |
| Occlusion handling | Poor — new ID on reappearance | Much better — re-links via appearance |
| Compute | Very fast, minimal | Slightly heavier (CNN inference per frame) |
| Identity switches | High | Lower |
| When to use | Simple scenes, tight latency budget | Crowded scenes, occlusions expected |

### Typical production pipeline
```
Video frames → YOLO detection → DeepSORT tracking → Per-ID analytics
```
