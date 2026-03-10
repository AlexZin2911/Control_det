import tempfile
import unittest
from pathlib import Path

from tools.dataset_guard import compare_weights, validate_dataset, collect_with_frozen_label


class DatasetGuardTests(unittest.TestCase):
    def test_validate_dataset_ok(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()

            (images / "frame_001.jpg").write_bytes(b"img")
            (labels / "frame_001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            report = validate_dataset(images, labels, max_class_id=0)
            self.assertTrue(report.ok)
            self.assertEqual(report.matched_pairs, 1)

    def test_validate_dataset_bad_line(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()

            (images / "frame_001.jpg").write_bytes(b"img")
            (labels / "frame_001.txt").write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")

            report = validate_dataset(images, labels, max_class_id=0)
            self.assertFalse(report.ok)
            self.assertTrue(any(e.code == "INVALID_YOLO_LINE" for e in report.errors))

    def test_collect_frozen(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            oi = root / "oi"
            ol = root / "ol"
            src.mkdir()
            frozen = root / "frozen.txt"
            frozen.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

            (src / "a.jpg").write_bytes(b"A")
            (src / "b.jpg").write_bytes(b"B")

            result = collect_with_frozen_label(src, oi, ol, frozen, limit=2)
            self.assertEqual(result["collected"], 2)
            self.assertTrue((ol / "a.txt").exists())
            self.assertTrue((ol / "b.txt").exists())

    def test_compare_weights_same_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "active.pt"
            b = root / "trained.pt"
            a.write_bytes(b"model")
            b.write_bytes(b"model")

            info = compare_weights(a, b)
            self.assertTrue(info["same_hash"])


if __name__ == "__main__":
    unittest.main()
