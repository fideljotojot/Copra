import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from copra.images import open_image, image_array
from copra.inference import predict_image
from copra.prepare import prepare, FOLDERS
from copra.dataset import load_split


class WorkflowTests(unittest.TestCase):
    def test_image_validation_and_orientation(self):
        with self.assertRaises(ValueError):
            open_image(b"not a photo")
        data = io.BytesIO()
        image = Image.new("RGB", (20, 10), "red")
        exif = image.getexif()
        exif[274] = 6
        image.save(data, format="JPEG", exif=exif)
        decoded = open_image(data.getvalue())
        self.assertEqual(decoded.size, (10, 20))
        self.assertEqual(image_array(decoded).shape, (224, 224, 3))

    def test_score_mapping_and_invalid_output(self):
        class Predictor:
            def predict(self, x, verbose=0):
                return np.array([[.1, .7, .2]])
        self.assertAlmostEqual(predict_image(Predictor(), Image.new("RGB", (5, 5)))["semi-dry"], .7)
        class Invalid:
            def predict(self, x, verbose=0):
                return np.array([[float("nan"), 0, 1]])
        with self.assertRaises(ValueError):
            predict_image(Invalid(), Image.new("RGB", (5, 5)))

    def test_grouped_frozen_split_and_conflicting_duplicate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rng = np.random.default_rng(42)
            entries = ["path,group"]
            for folder in FOLDERS:
                (root / folder).mkdir()
                for i in range(20):
                    Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(root / folder / f"{i}.png")
                    entries.append(f"{folder}/{i}.png,{folder}_{i // 2}")
            groups = root / "groups.csv"
            groups.write_text("\n".join(entries), encoding="utf-8")
            manifest = root / "split.json"
            prepare(root, manifest, groups)
            metadata, arrays = load_split(root, manifest)
            self.assertEqual(set(arrays), {"train", "validation", "test"})
            memberships = {}
            for row in metadata["rows"]:
                memberships.setdefault(row["group"], set()).add(row["split"])
            self.assertTrue(all(len(value) == 1 for value in memberships.values()))
            repeat = root / "repeat.json"
            prepare(root, repeat, groups)
            self.assertEqual(json.loads(repeat.read_text())["rows"], metadata["rows"])
            with self.assertRaises(ValueError):
                prepare(root, manifest, groups)
            changed = json.loads(manifest.read_text())
            changed["rows"][0]["sha256"] = "invalid"
            manifest.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                load_split(root, manifest)
            tampered = json.loads(repeat.read_text())
            first = tampered["rows"][0]
            partner = next(r for r in tampered["rows"][1:] if r["group"] == first["group"])
            partner["split"] = "test" if first["split"] != "test" else "train"
            manifest.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                load_split(root, manifest)
            (root / "wet" / "copy.png").write_bytes((root / "very_dry" / "0.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                prepare(root, root / "other.json")


if __name__ == "__main__":
    unittest.main()
