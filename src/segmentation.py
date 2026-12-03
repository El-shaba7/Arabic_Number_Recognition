from typing import List, Tuple
import cv2
import numpy as np


def segment_digits_from_image(
    image_bgr: np.ndarray,
    min_area: int = 80,
    pad_ratio: float = 0.25,
) -> Tuple[np.ndarray, List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """
    Detects and extracts individual handwritten Arabic-Indic digits from an image
    containing one or multiple digits, returning:
      1. Annotated BGR image with bounding boxes & order indices.
      2. List of 28x28 grayscale digit crops (white digit on black background).
      3. List of bounding boxes (x, y, w, h) sorted left-to-right.
    """
    annotated = image_bgr.copy()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Smooth noise & binarize (white foreground digits on black background)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # If background turned out mostly white, invert back
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)

    # Connect broken strokes slightly (e.g., dot of 0 or curves of 2/3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= min_area and h >= 4:
            boxes.append((x, y, w, h))

    # Sort left-to-right for natural multi-digit reading order
    boxes.sort(key=lambda b: b[0])

    digit_crops: List[np.ndarray] = []
    img_h, img_w = cleaned.shape

    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        # Square aspect-preserving crop with margin
        side = int(max(w, h) * (1.0 + pad_ratio))
        cx, cy = x + w // 2, y + h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(img_w, cx + side // 2)
        y2 = min(img_h, cy + side // 2)

        crop = cleaned[y1:y2, x1:x2]

        # Pad to exact square if clipped by image border
        ch, cw = crop.shape
        if ch != cw:
            diff = abs(ch - cw)
            pad1, pad2 = diff // 2, diff - (diff // 2)
            if ch < cw:
                crop = cv2.copyMakeBorder(crop, pad1, pad2, 0, 0, cv2.BORDER_CONSTANT, value=0)
            else:
                crop = cv2.copyMakeBorder(crop, 0, 0, pad1, pad2, cv2.BORDER_CONSTANT, value=0)

        digit_28 = cv2.resize(crop, (28, 28), interpolation=cv2.INTER_AREA)
        digit_crops.append(digit_28)

        # Draw bounding box & index on annotated preview
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 83), 2)
        cv2.putText(
            annotated,
            f"#{idx}",
            (x, max(15, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 83),
            2,
        )

    return annotated, digit_crops, boxes