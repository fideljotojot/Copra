import json
from pathlib import Path

import numpy as np

from copra.images import image_array

CLASSES = ["very dry", "semi-dry", "wet"]


def load_predictor(directory: Path):
    if not (directory / "model.keras").is_file() or not (directory / "metadata.json").is_file():
        raise FileNotFoundError("No trained model found. Prepare your dataset and run python -m copra.train.")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("classes") != CLASSES or metadata.get("image_size") != [224, 224] or metadata.get("preprocessing") != "embedded_rescaling_minus1_plus1":
        raise ValueError("Model metadata is incompatible. Train a model using this project's training command.")
    import tensorflow as tf
    model = tf.keras.models.load_model(directory / "model.keras", compile=False)
    if model.input_shape != (None, 224, 224, 3) or model.output_shape != (None, 3):
        raise ValueError("The model has an incompatible input or output shape.")
    return model


def predict_image(predictor, image):
    scores = np.asarray(predictor.predict(image_array(image)[None, ...], verbose=0))[0]
    if scores.shape != (3,) or not np.all(np.isfinite(scores)) or np.any(scores < 0) or not np.isclose(scores.sum(), 1, atol=0.001):
        raise ValueError("The model returned invalid classification scores.")
    return dict(zip(CLASSES, map(float, scores)))
