import cv2
import numpy as np


def binarize_paper_image(image_bgr: np.ndarray) -> np.ndarray:
    """
    Convert a real-world photo/scan of handwritten digits on paper into a clean
    binary image (white digits on a black background) suitable for contour detection.
    """
    # 1. Convert to Grayscale
    if len(image_bgr.shape) == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr.copy()

    # 2. Reduce paper texture and camera noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Adaptive thresholding to handle uneven lighting/shadows on paper
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=10,
    )

    # 4. Morphological opening to remove tiny noise dots
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    return cleaned


def prepare_digit_crop(binary_crop: np.ndarray, target_size: int = 28, pad_ratio: float = 0.2) -> np.ndarray:
    """
    Center a cropped binary digit (white on black) inside a square canvas with
    padding, then resize to (target_size, target_size) to match AHDBase/MNIST format.
    """
    h, w = binary_crop.shape[:2]
    max_dim = max(h, w)

    # Create square black canvas and center the digit
    square = np.zeros((max_dim, max_dim), dtype=np.uint8)
    start_y = (max_dim - h) // 2
    start_x = (max_dim - w) // 2
    square[start_y : start_y + h, start_x : start_x + w] = binary_crop

    # Add proportional border padding so the digit doesn't touch image edges
    pad = max(2, int(max_dim * pad_ratio))
    padded = cv2.copyMakeBorder(square, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    # Resize to target_size (28x28)
    resized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized