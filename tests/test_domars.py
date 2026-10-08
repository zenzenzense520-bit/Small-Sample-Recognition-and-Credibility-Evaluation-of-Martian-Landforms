import tempfile
import unittest
from pathlib import Path

from marsfewshot.domars import build_domars_manifest


class DoMarsIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name) / "data"
        for split in ("train", "val", "test"):
            (self.root / split / "cra").mkdir(parents=True)

    def test_recovers_scene_and_keeps_official_split(self) -> None:
        name = "P16_007373_1377_XN_42S322W_CX6960_CY45141.jpg"
        image = self.root / "train" / "cra" / name
        image.touch()

        rows = build_domars_manifest(self.root)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].scene_id, "P16_007373_1377_XN_42S322W")
        self.assertEqual(rows[0].label, "cra")
        self.assertEqual(rows[0].split, "train")

    def test_rejects_unrecognized_patch_filename(self) -> None:
        (self.root / "val" / "cra" / "patch.jpg").touch()

        with self.assertRaisesRegex(ValueError, "cannot parse CTX scene"):
            build_domars_manifest(self.root)

    def test_rejects_missing_official_split_directory(self) -> None:
        (self.root / "test" / "cra").rmdir()
        (self.root / "test").rmdir()

        with self.assertRaisesRegex(ValueError, "split directory is missing"):
            build_domars_manifest(self.root)
