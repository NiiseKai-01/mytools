# mytools

`mytools` is a small Python library containing the Computer Vision practicals from the supplied 31-page lab manual. Each practical has three print-only functions: the complete commented Python code, beginner-friendly pseudocode, and an easy-to-follow procedure.

The functions **print** the material; they do not execute the image-processing experiments.

## Repository structure

```text
mytools/
├── mytools/
│   ├── __init__.py
│   └── functions.py
├── README.md
└── pyproject.toml
```

## Installation

Install directly from the public GitHub repository:

```bash
pip install git+https://github.com/NiiseKai-01/mytools.git
```

For local development, run this command from the repository root:

```bash
pip install -e .
```

## Import

```python
import mytools
```

## Practical functions

Every practical has three functions. The main function prints its complete code, the `_pseudo()` function prints pseudocode, and the `_steps()` function prints the procedure.

| Practical | Main function | Pseudocode | Procedure |
|---|---|---|---|
| 1. Image acquisition and sampling | `sampling()` | `sampling_pseudo()` | `sampling_steps()` |
| 2. Colour-space conversion | `colourSpace()` | `colourSpace_pseudo()` | `colourSpace_steps()` |
| 3. Gaussian, Sobel and Canny | `gaussianSobelCanny()` | `gaussianSobelCanny_pseudo()` | `gaussianSobelCanny_steps()` |
| 4. Morphological operations and Otsu | `morphOtsu()` | `morphOtsu_pseudo()` | `morphOtsu_steps()` |
| 5. Colour image processing | `colorImageProcessing()` | `colorImageProcessing_pseudo()` | `colorImageProcessing_steps()` |
| 6. Stereo feature matching | `corner()` | `corner_pseudo()` | `corner_steps()` |
| 7. Haar Cascade face detection | `objYOLO()` | `objYOLO_pseudo()` | `objYOLO_steps()` |
| 8. YOLOv8 object detection | `objCNN()` | `objCNN_pseudo()` | `objCNN_steps()` |

### Usage examples for every practical

```python
import mytools

# Practical 1
mytools.sampling()
mytools.sampling_pseudo()
mytools.sampling_steps()

# Practical 2
mytools.colourSpace()
mytools.colourSpace_pseudo()
mytools.colourSpace_steps()

# Practical 3
mytools.gaussianSobelCanny()
mytools.gaussianSobelCanny_pseudo()
mytools.gaussianSobelCanny_steps()

# Practical 4
mytools.morphOtsu()
mytools.morphOtsu_pseudo()
mytools.morphOtsu_steps()

# Practical 5
mytools.colorImageProcessing()
mytools.colorImageProcessing_pseudo()
mytools.colorImageProcessing_steps()

# Practical 6
mytools.corner()
mytools.corner_pseudo()
mytools.corner_steps()

# Practical 7
mytools.objYOLO()
mytools.objYOLO_pseudo()
mytools.objYOLO_steps()

# Practical 8
mytools.objCNN()
mytools.objCNN_pseudo()
mytools.objCNN_steps()
```

## List all available functions

`getpract()` prints all 25 public functions: the 24 practical-specific functions and the general utility function itself.

```python
mytools.getpract()
```

## Image files and running the printed code

The library prints code only. To execute a practical, copy its printed code into a Python notebook or IDE and place the expected image files in the working directory (or update the image paths to match your environment):

- Practicals 1, 2, 4 and 5: `img.jpg`
- Practical 3: `images.jpg`
- Practical 6: `/content/left.png` and `/content/right.png`
- Practical 7: `face.jpg`
- Practical 8: `input.jpg`

All practical image acquisition uses `cv2.imread()`. Practical 4 reads its image in grayscale directly; it does not use `files.upload()`.

Install the experiment dependencies separately in the environment where you run the printed code. Common packages include `opencv-python`, `matplotlib`, `numpy`, and, for Practical 8, `ultralytics`. Practical 7 uses the Google Colab `cv2_imshow` display helper. Practical 8 uses OpenCV's desktop display functions as shown in the manual.

## Source alignment notes

- Practical 7 is named `objYOLO` according to the requested mapping, but the manual's actual implementation uses a Haar Cascade face classifier, not YOLO. The supplied method is retained rather than replaced.
- Practical 8 is named `objCNN` according to the requested mapping, while the code in the manual loads `yolov8n.pt` and performs YOLOv8 detection. That implementation is retained.
- Practical 4's manual procedure describes Colab file upload, but its code acquisition has been changed as requested to `img = cv2.imread('img.jpg', cv2.IMREAD_GRAYSCALE)`. No `files.upload()` call is included.
- Comments have been added before major code sections to explain their purpose. The practicals remain print-only library functions.
