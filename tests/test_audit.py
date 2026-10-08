import unittest

from marsfewshot.audit import summarize_splits
from marsfewshot.manifest import ManifestRow


class SplitAuditTests(unittest.TestCase):
    def test_reports_counts_and_shared_scenes(self) -> None:
        rows = [
            ManifestRow("a.jpg", "crater", "scene-a", "train"),
            ManifestRow("b.jpg", "dune", "scene-b", "train"),
            ManifestRow("c.jpg", "crater", "scene-a", "val"),
            ManifestRow("d.jpg", "dune", "scene-c", "test"),
        ]

        image_counts, scene_counts, class_counts, overlaps = summarize_splits(rows)

        self.assertEqual(image_counts, {"train": 2, "val": 1, "test": 1})
        self.assertEqual(scene_counts, {"train": 2, "val": 1, "test": 1})
        self.assertEqual(class_counts["train"], {"crater": 1, "dune": 1})
        self.assertEqual(overlaps[("train", "val")], {"scene-a"})
        self.assertEqual(overlaps[("test", "train")], set())
        self.assertEqual(overlaps[("test", "val")], set())

    def test_rejects_missing_split_values(self) -> None:
        rows = [ManifestRow("a.jpg", "crater", "scene-a")]

        with self.assertRaisesRegex(ValueError, "split value"):
            summarize_splits(rows)
