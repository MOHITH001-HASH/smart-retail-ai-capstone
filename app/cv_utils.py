"""Reusable OpenCV preprocessing helpers requested by the project brief."""
from __future__ import annotations

import cv2
import numpy as np


def grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def product_tensor(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/grayscale image to the classifier's (1,28,28,1) input."""
    image = cv2.resize(grayscale(image), (28, 28)).astype("float32") / 255.0
    return image[None, ..., None]


def face_tensor(image: np.ndarray) -> np.ndarray:
    """Convert an image to the fixed grayscale face geometry used by LBPH."""
    return cv2.resize(grayscale(image), (94, 125))


def canny_edges(image: np.ndarray, low: int = 80, high: int = 160) -> np.ndarray:
    return cv2.Canny(cv2.GaussianBlur(grayscale(image), (5, 5), 0), low, high)
