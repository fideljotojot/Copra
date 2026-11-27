"""Train MobileNetV2 without accessing test images for model selection."""
import argparse
import hashlib
import json
from pathlib import Path

import tensorflow as tf

from copra.dataset import load_split
from copra.inference import CLASSES


def train(args):
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    metadata, splits = load_split(args.data, args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "model.keras").exists():
        raise ValueError("Model already exists. Choose a new --output to preserve the previous experiment.")
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(.08),
        tf.keras.layers.RandomZoom(.1),
    ])
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input((224, 224, 3))
    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(.25)(x)
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(3, activation="softmax")(x))
    def compile_model(rate):
        model.compile(optimizer=tf.keras.optimizers.Adam(rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    def fit(epochs):
        return model.fit(*splits["train"], validation_data=splits["validation"], epochs=epochs, batch_size=32, callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.CSVLogger(str(args.output / "training.csv"), append=True),
        ]).history
    compile_model(1e-3)
    head = fit(args.head_epochs)
    head_loss = float(model.evaluate(*splits["validation"], verbose=0)[0])
    model.save(args.output / "head.keras")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(1e-5)
    fine = fit(args.fine_epochs)
    fine_loss = float(model.evaluate(*splits["validation"], verbose=0)[0])
    if fine_loss > head_loss:
        model = tf.keras.models.load_model(args.output / "head.keras")
    model.save(args.output / "model.keras")
    config = {"classes": CLASSES, "image_size": [224, 224], "preprocessing": "embedded_rescaling_minus1_plus1", "seed": 42,
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "grouping": metadata["grouping"], "label_method": "visual assessment", "tensorflow": tf.__version__,
              "head_epochs": args.head_epochs, "fine_epochs": args.fine_epochs,
              "validation_loss": min(head_loss, fine_loss)}
    (args.output / "metadata.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "history.json").write_text(json.dumps({"head": head, "fine_tuning": fine}, indent=2), encoding="utf-8")
    print("Saved model. Evaluate once using python -m copra.evaluate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--head-epochs", type=int, default=15)
    parser.add_argument("--fine-epochs", type=int, default=15)
    args = parser.parse_args()
    if min(args.head_epochs, args.fine_epochs) < 1:
        parser.error("Epoch counts must be positive.")
    train(args)
