"""Printable Computer Vision lab practicals from the supplied lab manual."""


def _print_block(title, content):
    print(f"\n{title}\n")
    print(content.strip())


_PRACTICALS = {
    "sampling": {
        "code": r'''import cv2
import matplotlib.pyplot as plt

# Read the input image from the current working directory.
img = cv2.imread('img.jpg')

# Check whether OpenCV successfully loaded the image.
if img is None:
    print("Error")
else:
    print("Uploaded")

# Convert the original BGR image to RGB and grayscale formats.
RGB_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
height, width = img.shape[:2]

# Resize the original image to 50% and 25% of its dimensions.
sampled_50 = cv2.resize(img, (width // 2, height // 2))
sampled_25 = cv2.resize(img, (width // 4, height // 4))

# Convert sampled images from BGR to RGB for Matplotlib display.
sampled_50_rgb = cv2.cvtColor(sampled_50, cv2.COLOR_BGR2RGB)
sampled_25_rgb = cv2.cvtColor(sampled_25, cv2.COLOR_BGR2RGB)

# Display the original, grayscale, 50% sampled and 25% sampled images.
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(RGB_img)
plt.title(f'Original: {width} x {height}')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(gray_img, cmap='gray')
plt.title('Gray Image')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(sampled_50_rgb)
plt.title(f'Sampled 50%: {width//2} x {height//2}')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(sampled_25_rgb)
plt.title(f'Sampled 25%: {width//4} x {height//4}')
plt.axis('off')

plt.tight_layout()
plt.show()''',
        "pseudo": '''START
1. Import OpenCV and Matplotlib.
2. Read the image.
3. IF the image is not loaded, print an error; ELSE confirm that it is loaded.
4. Convert the image into RGB and grayscale formats.
5. Find the original image height and width.
6. Resize the image to 50% and 25% of its original size.
7. Convert the resized images to RGB.
8. Display the original, grayscale and both sampled images.
STOP''',
        "steps": [
            "Open Google Colab and create a new Python notebook.",
            "Import OpenCV and Matplotlib.",
            "Make the input image img.jpg available in the notebook working directory.",
            "Read the image using cv2.imread() and check whether it loaded successfully.",
            "Convert the original BGR image to RGB and grayscale using cv2.cvtColor().",
            "Get the height and width of the original image.",
            "Resize the original image to 50% and 25% using cv2.resize().",
            "Convert both resized images from BGR to RGB for display.",
            "Display the original, grayscale, 50% sampled and 25% sampled images using Matplotlib.",
            "Run the notebook cells and observe the changes in appearance and resolution."
        ]
    },
    "colourSpace": {
        "code": r'''import cv2
import matplotlib.pyplot as plt

# Read the input image using OpenCV.
img = cv2.imread('img.jpg')

# Convert the image into RGB, HSV and YCrCb colour spaces.
RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
HSV = cv2.cvtColor(RGB, cv2.COLOR_BGR2HSV)
YCrCb = cv2.cvtColor(RGB, cv2.COLOR_BGR2YCrCb)

# Convert HSV and YCrCb images to RGB so they can be visualized correctly.
HSV_rgb = cv2.cvtColor(HSV, cv2.COLOR_HSV2RGB)
YCrCb_rgb = cv2.cvtColor(YCrCb, cv2.COLOR_YCrCb2RGB)

# Split the colour-space images into their individual channels.
H, S, V = cv2.split(HSV)
Y, Cr, Cb = cv2.split(YCrCb)

# Display the RGB, HSV and YCrCb colour-space images.
plt.figure(figsize=(12, 8))
plt.subplot(1, 3, 1)
plt.imshow(RGB)
plt.title('RGB')

plt.subplot(1, 3, 2)
plt.imshow(HSV_rgb)
plt.title('HSV')

plt.subplot(1, 3, 3)
plt.imshow(YCrCb_rgb)
plt.title('YCrCb')
plt.show()
plt.tight_layout()

# Display the H, S and V channels in grayscale.
plt.figure(figsize=(12, 8))
plt.subplot(1, 3, 1)
plt.imshow(H, cmap='gray')
plt.title('H')

plt.subplot(1, 3, 2)
plt.imshow(S, cmap='gray')
plt.title('S')

plt.subplot(1, 3, 3)
plt.imshow(V, cmap='gray')
plt.title('V')

plt.tight_layout()
plt.show()

# Display the Y, Cr and Cb channels in grayscale.
plt.figure(figsize=(12, 8))
plt.subplot(1, 3, 1)
plt.imshow(Y, cmap='gray')
plt.title('Y')

plt.subplot(1, 3, 2)
plt.imshow(Cr, cmap='gray')
plt.title('Cr')

plt.subplot(1, 3, 3)
plt.imshow(Cb, cmap='gray')
plt.title('Cb')

plt.tight_layout()
plt.show()''',
        "pseudo": '''START
1. Import OpenCV and Matplotlib.
2. Read the input image.
3. Convert the image from BGR to RGB.
4. Convert the RGB image into HSV and YCrCb colour spaces.
5. Convert the HSV and YCrCb images back to RGB for display.
6. Separate HSV into H, S and V channels.
7. Separate YCrCb into Y, Cr and Cb channels.
8. Display the three colour-space images.
9. Display all six individual channels in grayscale.
STOP''',
        "steps": [
            "Open Google Colab and create a new Python notebook.",
            "Import OpenCV and Matplotlib.",
            "Keep img.jpg in the notebook working directory and load it using cv2.imread().",
            "Convert the original BGR image to RGB using cv2.cvtColor().",
            "Convert the RGB image into HSV and YCrCb colour spaces.",
            "Convert the HSV and YCrCb images back into RGB for visualization.",
            "Use cv2.split() to separate HSV into H, S and V channels.",
            "Separate YCrCb into Y, Cr and Cb channels.",
            "Display the RGB, HSV and YCrCb images using Matplotlib.",
            "Display H, S, V, Y, Cr and Cb channels in grayscale.",
            "Run the cells and observe the differences between the colour spaces and channels."
        ]
    },
    "gaussianSobelCanny": {
        "code": r'''import cv2
import matplotlib.pyplot as plt

# Read the input image and stop if it cannot be found.
img = cv2.imread("images.jpg")
if img is None:
    print("Error: Image not found!")
    exit()

# Convert the original image to grayscale.
gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Smooth the grayscale image with a 5x5 Gaussian kernel to reduce noise.
gaussian_image = cv2.GaussianBlur(
    gray_image,
    (5, 5),
    0
)

# Detect vertical edges with the Sobel operator in the X direction.
sobel_x = cv2.Sobel(
    gaussian_image,
    cv2.CV_64F,
    1,      # dx = 1
    0,      # dy = 0
    ksize=3
)

# Detect horizontal edges with the Sobel operator in the Y direction.
sobel_y = cv2.Sobel(
    gaussian_image,
    cv2.CV_64F,
    0,      # dx = 0
    1,      # dy = 1
    ksize=3
)

# Calculate the combined Sobel edge magnitude and convert it to 8-bit format.
sobel_magnitude = cv2.magnitude(
    sobel_x.astype("float32"),
    sobel_y.astype("float32")
)
sobel_magnitude = cv2.convertScaleAbs(sobel_magnitude)

# Detect edges using Canny with lower and upper thresholds of 100 and 200.
canny_edges = cv2.Canny(
    gaussian_image,
    100,
    200
)

# Save the grayscale, Gaussian, Sobel and Canny output images.
cv2.imwrite("grayscale.jpg", gray_image)
cv2.imwrite("gaussian_filtered.jpg", gaussian_image)
cv2.imwrite("sobel_edges.jpg", sobel_magnitude)
cv2.imwrite("canny_edges.jpg", canny_edges)

# Display the original image and the processed edge-detection results.
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(gaussian_image, cmap="gray")
plt.title("Gaussian Filter")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(sobel_magnitude, cmap="gray")
plt.title("Sobel Edge Detection")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(canny_edges, cmap="gray")
plt.title("Canny Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Gaussian filtering, Sobel and Canny edge detection completed!")''',
        "pseudo": '''START
1. Import OpenCV and Matplotlib.
2. Read the input image.
3. IF the image is missing, print an error and stop.
4. Convert the image to grayscale.
5. Apply a 5x5 Gaussian filter to reduce noise.
6. Apply Sobel in the X direction to find vertical edges.
7. Apply Sobel in the Y direction to find horizontal edges.
8. Combine the Sobel results to get edge magnitude.
9. Apply Canny edge detection using thresholds 100 and 200.
10. Save the grayscale, Gaussian, Sobel and Canny images.
11. Display the original and processed images.
STOP''',
        "steps": [
            "Open Google Colab and create a new Python notebook.",
            "Import OpenCV and Matplotlib.",
            "Keep images.jpg in the notebook working directory and read it using cv2.imread().",
            "Check whether the image loaded successfully; stop if it is missing.",
            "Convert the original image to grayscale using cv2.cvtColor().",
            "Apply cv2.GaussianBlur() with a (5, 5) kernel to smooth the image and reduce noise.",
            "Apply cv2.Sobel() in the X direction to detect vertical edges.",
            "Apply cv2.Sobel() in the Y direction to detect horizontal edges.",
            "Calculate the Sobel edge magnitude using cv2.magnitude() and convert it to 8-bit format.",
            "Apply cv2.Canny() with lower and upper thresholds of 100 and 200.",
            "Save the grayscale, Gaussian-filtered, Sobel-edge and Canny-edge images using cv2.imwrite().",
            "Display the original and processed images using Matplotlib.",
            "Run the cells and observe the detected edges."
        ]
    },
    "morphOtsu": {
        "code": r'''import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image directly in grayscale; keep img.jpg in the working directory.
img = cv2.imread('img.jpg', cv2.IMREAD_GRAYSCALE)

# Apply Gaussian blur with a 5x5 kernel to reduce image noise.
blur = cv2.GaussianBlur(img, (5, 5), 0)

# Apply Otsu thresholding to automatically select a binary threshold.
_, otsu = cv2.threshold(
    blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Create a 3x3 structuring element for morphological processing.
kernel = np.ones((3, 3), np.uint8)

# Apply opening to remove small noise and unwanted foreground objects.
opening = cv2.morphologyEx(
    otsu, cv2.MORPH_OPEN, kernel
)

# Apply closing to fill small holes and gaps in foreground objects.
closing = cv2.morphologyEx(
    opening, cv2.MORPH_CLOSE, kernel
)

# Display the original grayscale, Otsu, opening and closing images.
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(otsu, cmap="gray")
plt.title("OTSU")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(opening, cmap="gray")
plt.title("Opening")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(closing, cmap="gray")
plt.title("Closing")
plt.axis("off")

plt.show()''',
        "pseudo": '''START
1. Import OpenCV, NumPy and Matplotlib.
2. Read the input image in grayscale.
3. Apply Gaussian blur to reduce noise.
4. Apply Otsu thresholding to convert the image into binary form.
5. Create a 3x3 structuring element.
6. Apply morphological opening to remove small noise.
7. Apply morphological closing to fill small holes and gaps.
8. Display the original, thresholded, opening and closing images.
STOP''',
        "steps": [
            "Open Google Colab and create a new Python notebook.",
            "Import OpenCV, NumPy and Matplotlib.",
            "Keep the input image img.jpg in the notebook working directory.",
            "Read the image in grayscale using cv2.imread() with cv2.IMREAD_GRAYSCALE.",
            "Apply cv2.GaussianBlur() with a (5, 5) kernel to reduce noise.",
            "Apply Otsu thresholding using cv2.threshold() with cv2.THRESH_BINARY + cv2.THRESH_OTSU.",
            "Create a 3x3 structuring element using np.ones() and np.uint8.",
            "Apply morphological opening using cv2.morphologyEx() and cv2.MORPH_OPEN to remove small noise.",
            "Apply morphological closing using cv2.morphologyEx() and cv2.MORPH_CLOSE to fill small holes and gaps.",
            "Display the original grayscale, Otsu, opening and closing images using Matplotlib.",
            "Run the cells and observe the changes in the processed images."
        ]
    },
    "colorImageProcessing": {
        "code": r'''import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image using OpenCV.
img = cv2.imread('img.jpg')

# Convert the image to RGB and grayscale for visualization and processing.
rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply the JET colour map to create a pseudo-colour image.
pseudo_image = cv2.applyColorMap(gray_image, cv2.COLORMAP_JET)

# Convert the original image to HSV and separate its H, S and V channels.
hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(hsv_image)

# Equalize the Value channel and merge it with the original Hue and Saturation.
V_enhanced = cv2.equalizeHist(V)
hsv_image_enhanced = cv2.merge((H, S, V_enhanced))
hsv_image_enhanced_RGB = cv2.cvtColor(hsv_image_enhanced, cv2.COLOR_HSV2RGB)

# Define the green colour range and create a mask for green regions.
lower_green = np.array([35, 50, 50])
upper_green = np.array([85, 255, 255])
mask = cv2.inRange(hsv_image, lower_green, upper_green)

# Apply the mask to the original image and convert the result to RGB.
segmented_image = cv2.bitwise_and(img, img, mask=mask)
segmented_image_RGB = cv2.cvtColor(segmented_image, cv2.COLOR_BGR2RGB)

# Display the RGB, grayscale, pseudo-colour, enhanced, mask and segmented images.
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(rgb_image)
plt.title('RGB Image')

plt.subplot(2, 3, 2)
plt.imshow(gray_image, cmap='gray')
plt.title('Gray Image')

plt.subplot(2, 3, 3)
plt.imshow(pseudo_image)
plt.title('Pseudo Color Transformation')

plt.subplot(2, 3, 4)
plt.imshow(hsv_image_enhanced_RGB)
plt.title('Full Color Enhancement')

plt.subplot(2, 3, 5)
plt.imshow(mask, cmap='gray')
plt.title('Green Mask')

plt.subplot(2, 3, 6)
plt.imshow(segmented_image_RGB)
plt.title('Color Based Segmented Image')

plt.tight_layout()
plt.show()''',
        "pseudo": '''START
1. Import OpenCV, NumPy and Matplotlib.
2. Read the input colour image.
3. Convert the image into RGB and grayscale.
4. Apply the JET colour map to the grayscale image.
5. Convert the original image to HSV.
6. Separate HSV into H, S and V channels.
7. Apply histogram equalization to the V channel.
8. Merge the original H and S channels with the enhanced V channel.
9. Set the lower and upper HSV limits for green.
10. Create a green mask and apply it to the original image.
11. Display all six output images.
STOP''',
        "steps": [
            "Import OpenCV, NumPy and Matplotlib.",
            "Keep img.jpg in the working directory and load it using cv2.imread().",
            "Convert the original BGR image into RGB for display.",
            "Convert the image into grayscale using cv2.cvtColor().",
            "Apply the JET colour map to the grayscale image to create a pseudo-colour image.",
            "Convert the original BGR image into HSV colour space.",
            "Split the HSV image into Hue, Saturation and Value channels.",
            "Apply cv2.equalizeHist() to the Value channel to improve brightness and contrast.",
            "Merge the enhanced Value channel with the original Hue and Saturation channels.",
            "Set the lower and upper HSV ranges for green and create a mask using cv2.inRange().",
            "Apply the mask to the original image using cv2.bitwise_and() to segment green regions.",
            "Display the RGB, grayscale, pseudo-colour, enhanced, green-mask and segmented images using Matplotlib."
        ]
    },
    "corner": {
        "code": r'''import cv2
import matplotlib.pyplot as plt

# Read the left and right stereo images using OpenCV.
img = cv2.imread('/content/left.png')
img2 = cv2.imread('/content/right.png')

# Convert both images from BGR to grayscale.
gray1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# Create a SIFT detector and find keypoints and descriptors in both images.
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)

# Print the number of keypoints detected in each image.
print("Left keypoints: ", len(kp1))
print("Right keypoints: ", len(kp2))

# Match the image descriptors using a Brute-Force matcher and k-nearest neighbours.
bf = cv2.BFMatcher()
matches = bf.knnMatch(des1, des2, k=2)

# Keep matches that pass Lowe's ratio test with a threshold of 0.75.
good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append([m])

# Print the number of accepted matches.
print("Good matches: ", len(good))

# Draw the good matches and display the combined stereo image.
result = cv2.drawMatchesKnn(img, kp1, img2, kp2, good, None, flags=2)
plt.figure(figsize=(12, 12))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Result")
plt.axis("off")
plt.show()''',
        "pseudo": '''START
1. Import OpenCV and Matplotlib.
2. Read the left and right stereo images.
3. Convert both images to grayscale.
4. Create a SIFT feature detector.
5. Find keypoints and descriptors in both images.
6. Display the number of keypoints in each image.
7. Create a Brute-Force matcher.
8. Match descriptors using k-nearest neighbours with k = 2.
9. FOR each pair of matches, keep the first match IF its distance is less than 0.75 times the second match distance.
10. Display the number of good matches.
11. Draw and display the good matches between the two images.
STOP''',
        "steps": [
            "Import OpenCV and Matplotlib.",
            "Keep the left and right stereo images at /content/left.png and /content/right.png, then load them using cv2.imread().",
            "Convert both BGR images to grayscale using cv2.cvtColor().",
            "Create a SIFT detector using cv2.SIFT_create().",
            "Use detectAndCompute() to find keypoints and feature descriptors in both grayscale images.",
            "Print the number of keypoints detected in the left and right images.",
            "Create a Brute-Force matcher using cv2.BFMatcher().",
            "Match the descriptors using knnMatch() with k=2.",
            "Apply the ratio test with a threshold of 0.75 to select good matches.",
            "Print the number of good matches.",
            "Draw the good matches using cv2.drawMatchesKnn().",
            "Convert the result from BGR to RGB and display it using Matplotlib."
        ]
    },
    "objYOLO": {
        "code": r'''import cv2
from google.colab.patches import cv2_imshow
import urllib.request
import os

# Download the Haar Cascade XML file from the OpenCV repository if it is missing.
if not os.path.exists('haarcascade_frontalface_default.xml'):
    url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
    urllib.request.urlretrieve(url, 'haarcascade_frontalface_default.xml')

# Load the Haar Cascade face classifier.
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Read the input face image using OpenCV.
img = cv2.imread('face.jpg')

# Convert the input image to grayscale for face detection.
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect faces using the specified scale factor, neighbour count and minimum size.
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

# Draw a green rectangle around every detected face.
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Display the image with the detected faces in Google Colab.
cv2_imshow(img)''',
        "pseudo": '''START
1. Import OpenCV, cv2_imshow, urllib.request and os.
2. CHECK whether the Haar Cascade XML file exists.
3. IF it does not exist, download it from the OpenCV repository.
4. Load the Haar Cascade classifier.
5. Read the input face image.
6. Convert the image to grayscale.
7. Detect faces using the classifier with the given detection settings.
8. FOR each detected face, draw a green rectangle around it.
9. Display the final image with the detected faces.
STOP''',
        "steps": [
            "Import OpenCV, cv2_imshow, urllib.request and os.",
            "Check whether haarcascade_frontalface_default.xml already exists.",
            "If the XML file is missing, download it from the OpenCV GitHub repository using urllib.request.urlretrieve().",
            "Load the Haar Cascade classifier using cv2.CascadeClassifier().",
            "Keep face.jpg in the working directory and read it using cv2.imread().",
            "Convert the input BGR image to grayscale using cv2.cvtColor().",
            "Detect faces using detectMultiScale() with scaleFactor=1.1, minNeighbors=5 and minSize=(30, 30).",
            "For every detected face, draw a green rectangular bounding box using cv2.rectangle().",
            "Display the final image with detected faces using cv2_imshow()."
        ]
    },
    "objCNN": {
        "code": r'''# Install the required packages in a notebook cell before running the Python code:
# pip install ultralytics opencv-python

from ultralytics import YOLO
import cv2

# Load the pretrained YOLOv8 nano model.
model = YOLO("yolov8n.pt")

# Read the input image using OpenCV.
img = cv2.imread("input.jpg")

# Stop if the input image could not be loaded.
if img is None:
    print("Image not found!")
    exit()

# Run object detection with a confidence threshold of 0.5.
results = model(img, conf=0.5)

# Read each detected object's box, confidence and class label.
for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        label = model.names[class_id]

        # Print the detected object and its confidence score.
        print(f"Object: {label} | Confidence: {confidence:.2f}")

        # Draw a bounding box and its class label on the image.
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{label} {confidence:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

# Save and display the final image containing detected objects.
cv2.imwrite("output.jpg", img)
cv2.imshow("Object Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Object detection completed!")
print("Output saved as output.jpg")''',
        "pseudo": '''START
1. Install Ultralytics and OpenCV.
2. Import YOLO and OpenCV.
3. Load the pretrained yolov8n.pt model.
4. Read the input image.
5. IF the image is missing, print an error and stop.
6. Run the YOLO model on the image using confidence 0.5.
7. FOR each detected object, get its box coordinates, confidence and class name.
8. Print the object name and confidence.
9. Draw a bounding box and label around the object.
10. Save the result as output.jpg and display it.
STOP''',
        "steps": [
            "Install the required libraries using pip install ultralytics opencv-python.",
            "Import the YOLO and OpenCV libraries.",
            "Load the pretrained YOLO model using yolov8n.pt.",
            "Keep input.jpg in the working directory and read it using cv2.imread().",
            "Check whether the image loaded; stop if it is missing.",
            "Perform object detection using the YOLO model with confidence threshold 0.5.",
            "Extract object names, bounding-box coordinates and confidence scores from the results.",
            "Draw bounding boxes and object labels on the image.",
            "Save the final detected image as output.jpg.",
            "Display the detected image and print the completion messages."
        ]
    }
}


def _make_main(name):
    def practical():
        _print_block(f"{name} - Complete Practical Code", _PRACTICALS[name]["code"])
    practical.__name__ = name
    practical.__doc__ = f"Print the complete code for the {name} practical."
    return practical


def _make_pseudo(name):
    def pseudo():
        _print_block(f"{name} - Pseudocode", _PRACTICALS[name]["pseudo"])
    pseudo.__name__ = f"{name}_pseudo"
    pseudo.__doc__ = f"Print beginner-friendly pseudocode for the {name} practical."
    return pseudo


def _make_steps(name):
    def steps():
        content = "\n".join(f"{i}. {step}" for i, step in enumerate(_PRACTICALS[name]["steps"], 1))
        _print_block(f"{name} - Procedure", content)
    steps.__name__ = f"{name}_steps"
    steps.__doc__ = f"Print the procedure for the {name} practical."
    return steps


# Create the three required public functions for every practical.
for _name in _PRACTICALS:
    globals()[_name] = _make_main(_name)
    globals()[f"{_name}_pseudo"] = _make_pseudo(_name)
    globals()[f"{_name}_steps"] = _make_steps(_name)


def getpract():
    """Print every public function exported by this library."""
    for function_name in __all__:
        print(function_name)


__all__ = [
    function_name
    for practical_name in _PRACTICALS
    for function_name in (
        practical_name,
        f"{practical_name}_pseudo",
        f"{practical_name}_steps",
    )
] + ["getpract"]
