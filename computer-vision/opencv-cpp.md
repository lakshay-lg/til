# OpenCV & C++ for Computer Vision

---

## Table of Contents
1. [Why C++ for CV](#1-why-c-for-cv)
2. [C++ Memory & Pointer Traps](#2-c-memory--pointer-traps)
3. [Image Basics](#3-image-basics)
4. [BGR vs RGB — The Gotcha](#4-bgr-vs-rgb--the-gotcha)
5. [Common OpenCV Operations](#5-common-opencv-operations)
6. [cv::Mat — How it Actually Works](#6-cvmat--how-it-actually-works)
7. [Full Pipeline Sketch](#7-full-pipeline-sketch)

---

## 1. Why C++ for CV

- **Latency** — compiled, no interpreter overhead. Matters for real-time video pipelines
- **Memory control** — you decide when to allocate/free; Python's GC can introduce unpredictable pauses
- **No GIL** — Python's Global Interpreter Lock prevents true thread parallelism; C++ threads run freely
- **OpenCV is C++** — the Python bindings are wrappers. Every `cv2.whatever()` call goes through the C++ layer anyway. Cutting out the wrapper removes overhead

---

## 2. C++ Memory & Pointer Traps

### Pointer arithmetic
```cpp
int arr[5] = {1, 2, 3, 4, 5};
int* p = arr;      // p points to arr[0]
p++;               // p now points to arr[1]
*(p + 2);          // arr[3], not arr[2] — p already moved
```

### Array decay
When you pass an array to a function, it decays to a pointer. `sizeof` inside the function gives you the pointer size (8 bytes), not the array size.

```cpp
void foo(int* arr) {
    sizeof(arr);  // 8 — pointer size, NOT the array length
}
```

### Memory leaks
```cpp
int* x = new int[100];
// ... forgot delete[]
// x goes out of scope → 100 ints leaked, no way to free them
```

**Fix:** Match `new` with `delete`, `new[]` with `delete[]`. Better yet, don't use raw `new` at all:

```cpp
// Smart pointer — auto-freed when it goes out of scope
std::unique_ptr<int[]> x = std::make_unique<int[]>(100);
```

### Virtual functions & vtable
A **vtable** is a per-class lookup table of function pointers. When you call a virtual function through a base class pointer, C++ looks up the actual implementation at runtime (dynamic dispatch).

```cpp
class Base {
public:
    virtual void speak() { cout << "Base"; }
};
class Derived : public Base {
public:
    void speak() override { cout << "Derived"; }
};

Base* b = new Derived();
b->speak();  // prints "Derived" — runtime lookup through vtable
```

Without `virtual`, `b->speak()` would print "Base" — static dispatch, resolved at compile time.

### Copy vs Move Constructor (Rule of 3/5)

| | What it does |
|---|---|
| Copy constructor | Deep copies the object's data |
| Move constructor | Steals the data from a temporary — no copy, fast |
| Rule of 3 | Define destructor, copy ctor, or copy assignment → define all three |
| Rule of 5 | Add move ctor + move assignment for modern C++ |

---

## 3. Image Basics

An image is just a matrix of numbers:
- **Shape:** `(height, width, channels)`
- **`uint8`** — 0 to 255 per channel. Standard for storing images
- **`float32`** — 0.0 to 1.0. What neural networks expect as input

```python
img = cv2.imread('photo.jpg')
print(img.shape)   # (480, 640, 3)
print(img.dtype)   # uint8

# Normalize for model input
img_float = img.astype(np.float32) / 255.0
```

---

## 4. BGR vs RGB — The Gotcha

**OpenCV loads images in BGR order, not RGB.** This is a legacy decision from the early days and it still trips people up constantly.

```python
img = cv2.imread('photo.jpg')
# channels: [Blue, Green, Red] — NOT [Red, Green, Blue]

# PIL, matplotlib, and most neural network models expect RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
```

If you feed a BGR image into a model trained on RGB data, every prediction will be subtly wrong. Colors are mixed up — what the model thinks is "red channel" is actually blue. This doesn't always throw an error; it just silently produces bad results.

**The same applies in C++:**
```cpp
cv::Mat img = cv::imread("photo.jpg");  // BGR
cv::cvtColor(img, img, cv::COLOR_BGR2RGB);  // convert before inference
```

---

## 5. Common OpenCV Operations

```python
# Resize
resized = cv2.resize(img, (width, height))

# Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # shape becomes (H, W)

# Thresholding — produces a binary mask
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Edge detection
edges = cv2.Canny(gray, threshold1=100, threshold2=200)
```

### How Canny edge detection works
1. Gaussian blur to suppress noise
2. Compute gradient magnitude and direction (Sobel filters)
3. Non-maximum suppression along the gradient direction — thins edges to 1 pixel wide
4. Hysteresis thresholding — keep strong edges; keep weak edges only if they're connected to a strong one

---

## 6. cv::Mat — How it Actually Works

`cv::Mat` is OpenCV's image/matrix container in C++. It's the equivalent of `np.ndarray` in Python.

```cpp
cv::Mat img = cv::imread("photo.jpg");
img.rows        // height
img.cols        // width
img.channels()  // 3 for BGR
img.type()      // CV_8UC3
```

### Data type notation
```
CV_<bit_depth>(S|U|F)C<channels>
```
- `CV_8UC3` → 8-bit unsigned, 3 channels (standard color image)
- `CV_32FC1` → 32-bit float, 1 channel (grayscale after normalization)
- `CV_64FC3` → 64-bit float, 3 channels

### The thing that catches everyone — shallow copy by default

`cv::Mat` uses **reference counting**. The `=` operator and copy constructor only copy the **header** — they do not copy the pixel data.

```cpp
cv::Mat A = cv::imread("photo.jpg");
cv::Mat B = A;             // B and A share the SAME pixel buffer
B.at<uchar>(0,0) = 0;     // This modifies A too
```

Both `A` and `B` point to the same memory. This is intentional — passing `cv::Mat` between functions is O(1). The pixel data is only freed when all references go out of scope (reference counter hits 0).

**When you need an independent copy:**
```cpp
cv::Mat C = A.clone();   // deep copy — C has its own data
cv::Mat D;
A.copyTo(D);             // also a deep copy
```

### Element access
```cpp
// Grayscale (CV_8UC1)
uchar pixel = img.at<uchar>(row, col);

// Color (CV_8UC3)
cv::Vec3b pixel = img.at<cv::Vec3b>(row, col);
uchar blue  = pixel[0];
uchar green = pixel[1];
uchar red   = pixel[2];  // BGR order — [2] is red, not [0]
```

---

## 7. Full Pipeline Sketch

A typical YOLO inference pipeline in C++ with OpenCV:

```cpp
// 1. Load frame
cv::Mat frame = cv::imread("frame.jpg");

// 2. Preprocess — BGR → RGB, resize, normalize
cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
cv::resize(frame, frame, cv::Size(640, 640));
frame.convertTo(frame, CV_32F, 1.0 / 255.0);  // uint8 → float32 in [0,1]

// 3. Run inference (ONNX Runtime / TensorRT)
// ... model.run(frame) ...

// 4. Draw detections on original frame
cv::rectangle(original_frame,
              cv::Point(x1, y1), cv::Point(x2, y2),
              cv::Scalar(0, 255, 0), 2);
cv::putText(original_frame, label,
            cv::Point(x1, y1 - 5),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
```

Note: preprocess on a copy of the frame, not the original — otherwise you can't draw on clean pixels after inference.
