"""Audit images and create a frozen, group-aware dataset manifest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from copra.images import open_image
from copra.inference import CLASSES

FOLDERS = ["very_dry", "semi_dry", "wet"]


def prepare(root, output, groups_file=None, seed=42):
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise ValueError("Manifest already exists. Preserve it or choose a new output path.")
    groups = {}
    if groups_file:
        with open(groups_file, newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key = row["path"].replace("\\", "/")
                if key in groups or not row["group"].strip():
                    raise ValueError("Group CSV must have unique paths and nonempty groups.")
                groups[key] = row["group"].strip()
    rows, hashes, fingerprints, duplicates, near_duplicates = [], {}, [], [], []
    for label, folder in enumerate(FOLDERS):
        files = sorted(p for p in (root / folder).rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if len(files) < 10:
            raise ValueError(f"Need at least 10 readable images in {folder}.")
        for path in files:
            image = open_image(path.read_bytes())
            digest = hashlib.sha256(image.width.to_bytes(4, "big") + image.height.to_bytes(4, "big") + image.tobytes()).hexdigest()
            relative = path.relative_to(root).as_posix()
            if digest in hashes:
                previous = hashes[digest]
                if previous["label"] != label:
                    raise ValueError(f"Duplicate has conflicting labels: {relative}, {previous['path']}")
                if groups_file and groups.get(relative) != previous["group"]:
                    raise ValueError(f"Duplicate images have different sample groups: {relative}, {previous['path']}. Merge related groups first.")
                duplicates.append([previous["path"], relative])
                continue
            if groups_file and relative not in groups:
                raise ValueError(f"Missing group assignment for {relative}")
            gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
            fingerprint = (gray[:, 1:] > gray[:, :-1]).reshape(-1)
            for old_path, old_fingerprint in fingerprints:
                if np.count_nonzero(fingerprint != old_fingerprint) <= 4:
                    near_duplicates.append([old_path, relative])
            fingerprints.append((relative, fingerprint))
            row = {"path": relative, "label": label, "sha256": digest, "group": groups.get(relative, relative)}
            hashes[digest] = row
            rows.append(row)
    labels = np.array([r["label"] for r in rows])
    group_ids = np.array([r["group"] for r in rows])
    best = None
    # Search deterministic group splits for the closest class-balanced 70/15/15 allocation.
    for attempt in range(200):
        try:
            train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=seed + attempt).split(labels, groups=group_ids))
            val_rel, test_rel = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed + attempt).split(labels[rest], groups=group_ids[rest]))
        except ValueError:
            continue
        parts = [train, rest[val_rel], rest[test_rel]]
        counts = np.array([np.bincount(labels[p], minlength=3) for p in parts])
        if np.any(counts == 0):
            continue
        score = np.abs(counts / counts.sum(axis=0) - np.array([.7, .15, .15])[:, None]).sum()
        if best is None or score < best[0]:
            best = (score, parts)
    if best is None:
        raise ValueError("Cannot split all classes into three independent sets. Supply more independent sample groups.")
    for name, indices in zip(["train", "validation", "test"], best[1]):
        for i in indices:
            rows[i]["split"] = name
    result = {"version": 1, "seed": seed, "classes": CLASSES, "grouping": "provided" if groups_file else "unresolved", "duplicates_removed": duplicates, "near_duplicate_candidates": near_duplicates, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} images to {output}; removed {len(duplicates)} duplicates; {len(near_duplicates)} similar-image pairs need review.")
    for split in ["train", "validation", "test"]:
        print(split, {name: sum(r['split'] == split and r['label'] == i for r in rows) for i, name in enumerate(CLASSES)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--groups", type=Path, help="CSV with path,group columns; every image needs a group")
    args = parser.parse_args()
    prepare(args.data, args.output, args.groups)
