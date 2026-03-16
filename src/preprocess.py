"""
src/preprocess.py
-----------------
Image preprocessing and feature extraction helpers.
"""

import cv2
import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)


def preprocess_pil(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL image → normalised float32 array (H,W,3)."""
    img = np.array(pil_image.convert("RGB"))
    img = cv2.resize(img, IMG_SIZE)
    return img.astype(np.float32) / 255.0


def load_and_preprocess(image_path: str) -> np.ndarray:
    """Load image from disk → normalised float32 array (H,W,3)."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load: {image_path}")
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def extract_edges(img_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 80, 200)


def check_watermark_score(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    mask = cv2.inRange(gray, 90, 175)
    return round((cv2.countNonZero(mask) / gray.size) * 100, 2)


def analyze_color_bands(img_rgb: np.ndarray):
    r = round(float(np.mean(img_rgb[:, :, 0]) * 255), 1)
    g = round(float(np.mean(img_rgb[:, :, 1]) * 255), 1)
    b = round(float(np.mean(img_rgb[:, :, 2]) * 255), 1)
    return r, g, b


def get_edge_density(img_rgb: np.ndarray) -> float:
    edges = extract_edges(img_rgb)
    return round((np.count_nonzero(edges) / edges.size) * 100, 2)
