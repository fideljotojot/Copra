"""Evaluate the frozen held-out test set and export research artifacts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score

from copra.dataset import load_split
from copra.inference import CLASSES, load_predictor


def evaluate(args):
    metadata, splits = load_split(args.data, args.manifest)
    config = json.loads((args.artifacts / "metadata.json").read_text(encoding="utf-8"))
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Evaluation manifest differs from the training manifest.")
    model = load_predictor(args.artifacts)
    x, y = splits["test"]
    scores = model.predict(x, batch_size=32, verbose=0)
    predicted = np.argmax(scores, axis=1)
    matrix = confusion_matrix(y, predicted, labels=[0, 1, 2])
    report = {"accuracy": accuracy_score(y, predicted), "macro_f1": f1_score(y, predicted, average="macro"),
              "classification_report": classification_report(y, predicted, labels=[0, 1, 2], target_names=CLASSES, output_dict=True, zero_division=0),
              "confusion_matrix": matrix.tolist(), "classes": CLASSES,
              "grouping": metadata["grouping"], "similar_pairs_needing_review": len(metadata["near_duplicate_candidates"])}
    rows = [r for r in metadata["rows"] if r["split"] == "test"]
    errors = [{"path": r["path"], "actual": CLASSES[int(actual)], "predicted": CLASSES[int(pred)], "scores": list(map(float, score))}
              for r, actual, pred, score in zip(rows, y, predicted, scores) if actual != pred]
    (args.artifacts / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.artifacts / "misclassifications.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, cmap="Greens", colorbar=False)
    fig.tight_layout()
    fig.savefig(args.artifacts / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    if metadata["grouping"] == "unresolved" or metadata["near_duplicate_candidates"]:
        print("Research limitation: review sample relationships and similar-image candidates before claiming generalization.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    evaluate(parser.parse_args())
