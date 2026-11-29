import tempfile
import unittest
from pathlib import Path

from copra.history import append_history, delete_history, load_history


class HistoryTests(unittest.TestCase):
    def test_persistence_order_retention_and_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data" / "history.sqlite3"
            self.assertEqual(load_history(path), [])
            for number in range(52):
                append_history(path, {"sample": f"sample {number}", "scores": {"wet": 0.7}})
            # Every call opens a fresh connection, as after a reload or restart.
            saved = load_history(path)
            self.assertEqual(len(saved), 50)
            self.assertEqual(saved[0]["sample"], "sample 51")
            self.assertEqual(saved[-1]["sample"], "sample 2")
            self.assertEqual(saved[0]["scores"], {"wet": 0.7})
            delete_history(path)
            self.assertEqual(load_history(path), [])
