"""
predict.py
----------
Load trained CNN and predict REAL / FAKE for a PIL image.
"""

import os
import sys
import numpy as np

try:
    from tensorflow.keras.models import load_model
except ImportError:
    sys.exit("❌ TensorFlow not installed. Run: python -m pip install tensorflow")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "currency_model.h5")

_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Model not found. Train first:\n  python -m src.train_model"
            )
        _model = load_model(MODEL_PATH)
    return _model


def predict(pil_image):
    """
    Parameters: pil_image — PIL.Image.Image
    Returns dict:
        label, confidence, raw_score,
        watermark_score, avg_color {R,G,B}, edge_density
    """
    from src.preprocess import (
        preprocess_pil, check_watermark_score,
        analyze_color_bands, get_edge_density
    )

    model = get_model()
    img   = preprocess_pil(pil_image)
    batch = np.expand_dims(img, axis=0)
    score = float(model.predict(batch, verbose=0)[0][0])

    # ImageDataGenerator alphabetical sort: fake=0, real=1
    label      = "REAL" if score >= 0.5 else "FAKE"
    confidence = score * 100 if label == "REAL" else (1.0 - score) * 100

    r, g, b = analyze_color_bands(img)

    return {
        "label"          : label,
        "confidence"     : round(confidence, 2),
        "raw_score"      : round(score, 4),
        "watermark_score": check_watermark_score(img),
        "avg_color"      : {"R": r, "G": g, "B": b},
        "edge_density"   : get_edge_density(img),
    }