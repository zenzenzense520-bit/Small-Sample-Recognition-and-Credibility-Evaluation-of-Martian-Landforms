import csv
import tempfile
import unittest
from pathlib import Path

from marsfewshot.manifest import read_manifest, summarize_manifest


def _write_csv(path: Path, headers: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.temp_dir = Path(temp_dir.name)

    def test_reads_manifest_and_summarizes_counts(self) -> None:
        manifest = self.temp_dir / "manifest.csv"
        _write_csv(
            manifest,
            ["path", "label", "scene_id"],
            [["a.jpg", "crater", "scene-1"], ["b.jpg", "dune", "scene-2"]],
        )

        rows = read_manifest(manifest)
        summary = summarize_manifest(rows)

        self.assertEqual(summary.image_count, 2)
        self.assertEqual(summary.class_count, 2)
        self.assertEqual(summary.scene_count, 2)
        self.assertEqual(summary.images_per_class, {"crater": 1, "dune": 1})

    def test_rejects_duplicate_paths(self) -> None:
        manifest = self.temp_dir / "manifest.csv"
        _write_csv(
            manifest,
            ["path", "label", "scene_id"],
            [["a.jpg", "crater", "scene-1"], ["a.jpg", "dune", "scene-2"]],
        )

        with self.assertRaisesRegex(ValueError, "duplicate path"):
            read_manifest(manifest)

    def test_rejects_missing_required_column(self) -> None:
        manifest = self.temp_dir / "manifest.csv"
        _write_csv(manifest, ["path", "label"], [["a.jpg", "crater"]])

        with self.assertRaisesRegex(ValueError, "scene_id"):
            read_manifest(manifest)
