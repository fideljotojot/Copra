import hashlib
import json
from pathlib import Path

import numpy as np

from copra.images import open_image, image_array
from copra.inference import CLASSES


def load_split(root, manifest):
    root = Path(root).resolve()
    metadata = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if metadata["classes"] != CLASSES:
        raise ValueError("Unexpected manifest classes.")
    arrays = {name: ([], []) for name in ("train", "validation", "test")}
    seen_paths, seen_hashes, group_splits = set(), set(), {}
    for row in metadata["rows"]:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or path in seen_paths:
            raise ValueError("Manifest contains an invalid or repeated image path.")
        seen_paths.add(path)
        image = open_image(path.read_bytes())
        digest = hashlib.sha256(image.width.to_bytes(4, "big") + image.height.to_bytes(4, "big") + image.tobytes()).hexdigest()
        if digest != row["sha256"] or digest in seen_hashes:
            raise ValueError(f"Image changed or duplicated since preparation: {path}")
        seen_hashes.add(digest)
        split = row["split"]
        if row["group"] in group_splits and group_splits[row["group"]] != split:
            raise ValueError("Sample group overlaps dataset splits.")
        group_splits[row["group"]] = split
        if row["label"] not in range(3):
            raise ValueError("Invalid class index.")
        arrays[split][0].append(image_array(image))
        arrays[split][1].append(row["label"])
    for split, (x, y) in arrays.items():
        if set(y) != {0, 1, 2}:
            raise ValueError(f"All three classes are required in {split}.")
        arrays[split] = (np.stack(x), np.array(y))
    return metadata, arrays
