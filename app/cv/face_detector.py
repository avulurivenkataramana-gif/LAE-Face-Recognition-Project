"""
OpenCV Face Detection and Image Preprocessing Module.

Handles:
- Decoding base64 webcam frames and uploaded image files
- Haar Cascade frontal face detection
- Grayscale conversion, ROI cropping, resizing, histogram equalization
- Numerical matrix normalization and 1D vectorization
- Encoding matrices/eigenfaces as base64 PNGs for UI visualization
"""

from __future__ import annotations

import base64
import os
import cv2
import numpy as np


_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_FACE_CASCADE = cv2.CascadeClassifier(_CASCADE_PATH)


def decode_base64_image(data_url: str) -> np.ndarray:
    """Decode a base64 image string (with or without data URL prefix) into a BGR ndarray."""
    if not data_url:
        raise ValueError("Empty image data provided.")
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    raw_bytes = base64.b64decode(encoded)
    return decode_file_bytes(raw_bytes)


def decode_file_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR image."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes. Ensure valid PNG/JPEG/BMP format.")
    return img


def encode_image_base64(img: np.ndarray) -> str:
    """Encode a BGR or grayscale uint8 image as a PNG data URL."""
    success, buffer = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError("Failed to encode image to PNG.")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def array_to_display_image(arr: np.ndarray, size: tuple[int, int] | None = None) -> str:
    """
    Normalize any 2D float matrix (such as an Eigenface or centered face)
    to [0, 255] uint8 and return a base64 PNG data URL.
    """
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1 and size is not None:
        mat = mat.reshape(size)
    min_v = float(np.min(mat))
    max_v = float(np.max(mat))
    if max_v - min_v > 1e-12:
        norm = ((mat - min_v) / (max_v - min_v) * 255.0).astype(np.uint8)
    else:
        norm = np.zeros(mat.shape, dtype=np.uint8)
    return encode_image_base64(norm)


def detect_and_preprocess_face(
    bgr_image: np.ndarray,
    target_size: int = 64,
    allow_center_fallback: bool = False,
) -> dict:
    """
    Detect the primary face in a BGR image and run the full mathematical preprocessing pipeline:
    1. Grayscale conversion
    2. Haar Cascade face detection
    3. ROI extraction & resizing to (target_size x target_size)
    4. Histogram equalization (lighting normalization)
    5. Scaling to [0.0, 1.0] numerical matrix & flattening to 1D vector
    """
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Input image is empty.")

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    # Multi-scale Haar cascade detection
    faces = _FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    # Retry with slightly more sensitive parameters if needed
    if len(faces) == 0:
        faces = _FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(24, 24),
        )

    face_detected = len(faces) > 0
    annotated = bgr_image.copy()

    if face_detected:
        # Select the largest detected face bounding box
        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        x, y, w, h = int(x), int(y), int(w), int(h)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 229, 255), 2)
        roi_gray = gray[y : y + h, x : x + w]
        bbox = {"x": x, "y": y, "w": w, "h": h}
    elif allow_center_fallback:
        # Fallback for pre-cropped face images when explicitly allowed
        h_img, w_img = gray.shape
        x, y, w, h = 0, 0, w_img, h_img
        roi_gray = gray
        bbox = {"x": 0, "y": 0, "w": w_img, "h": h_img}
    else:
        return {
            "face_detected": False,
            "face_count": 0,
            "bbox": None,
            "annotated_b64": encode_image_base64(annotated),
            "grayscale_b64": encode_image_base64(gray),
            "error": "No human face detected. Please ensure clear lighting and front-facing alignment.",
        }

    resized = cv2.resize(roi_gray, (target_size, target_size), interpolation=cv2.INTER_AREA)
    equalized = cv2.equalizeHist(resized)
    matrix = equalized.astype(np.float64) / 255.0
    vector = matrix.flatten()

    return {
        "face_detected": face_detected,
        "used_fallback": not face_detected and allow_center_fallback,
        "face_count": int(len(faces)),
        "bbox": bbox,
        "original_shape": [int(bgr_image.shape[0]), int(bgr_image.shape[1]), int(bgr_image.shape[2])],
        "matrix_shape": [target_size, target_size],
        "vector_length": int(vector.shape[0]),
        "raw_resized_matrix": resized,
        "equalized_matrix": equalized,
        "normalized_matrix": matrix,
        "vector": vector,
        "annotated_b64": encode_image_base64(annotated),
        "grayscale_b64": encode_image_base64(gray),
        "cropped_b64": encode_image_base64(resized),
        "normalized_b64": encode_image_base64(equalized),
    }
