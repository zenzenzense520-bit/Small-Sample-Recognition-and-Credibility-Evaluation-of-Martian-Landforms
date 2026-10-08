from collections import defaultdict
import unittest

from marsfewshot.manifest import ManifestRow
from marsfewshot.splitting import split_by_scene


def _balanced_rows(scene_count: int = 12) -> list[ManifestRow]:
    rows = []
    for scene_index in range(scene_count):
        for class_index, label in enumerate(("crater", "dune", "gully")):
            rows.append(
                ManifestRow(
                    path=f"scene-{scene_index}/{label}.jpg",
                    label=label,
                    scene_id=f"scene-{scene_index}",
                )
            )
    return rows


class SceneSplitTests(unittest.TestCase):
    def test_split_is_reproducible_scene_disjoint_and_class_complete(self) -> None:
        rows = _balanced_rows()

        first = split_by_scene(rows, seed=17)
        second = split_by_scene(rows, seed=17)

        self.assertEqual(first, second)
        scenes_by_split: dict[str, set[str]] = defaultdict(set)
        labels_by_split: dict[str, set[str]] = defaultdict(set)
        for row in first:
            scenes_by_split[row.split].add(row.scene_id)
            labels_by_split[row.split].add(row.label)
        self.assertTrue(scenes_by_split["train"].isdisjoint(scenes_by_split["val"]))
        self.assertTrue(scenes_by_split["train"].isdisjoint(scenes_by_split["test"]))
        self.assertTrue(scenes_by_split["val"].isdisjoint(scenes_by_split["test"]))
        for split in ("train", "val", "test"):
            self.assertEqual(
                labels_by_split[split], {"crater", "dune", "gully"}
            )

    def test_rejects_ratios_that_do_not_sum_to_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            split_by_scene(
                _balanced_rows(),
                train_ratio=0.7,
                val_ratio=0.2,
                test_ratio=0.2,
            )

    def test_rejects_zero_ratio(self) -> None:
        with self.assertRaisesRegex(ValueError, "must all be positive"):
            split_by_scene(
                _balanced_rows(),
                train_ratio=0.7,
                val_ratio=0.3,
                test_ratio=0.0,
            )

    def test_rejects_splits_that_drop_a_class(self) -> None:
        rows = [
            ManifestRow("a.jpg", "crater", "scene-a"),
            ManifestRow("b.jpg", "dune", "scene-b"),
            ManifestRow("c.jpg", "crater", "scene-c"),
        ]

        with self.assertRaisesRegex(ValueError, "at least three distinct scenes"):
            split_by_scene(rows)

    def test_stratifies_rare_classes_across_three_scene_splits(self) -> None:
        rows = []
        for scene_index in range(12):
            scene_id = f"scene-{scene_index}"
            rows.extend(
                ManifestRow(
                    path=f"{scene_id}/common-{image_index}.jpg",
                    label="common",
                    scene_id=scene_id,
                )
                for image_index in range(10)
            )
            if scene_index in (0, 1, 2):
                rows.append(
                    ManifestRow(f"{scene_id}/rare-a.jpg", "rare-a", scene_id)
                )
            if scene_index in (3, 4, 5):
                rows.append(
                    ManifestRow(f"{scene_id}/rare-b.jpg", "rare-b", scene_id)
                )

        split_rows = split_by_scene(rows, seed=20260913)
        labels_by_split: dict[str, set[str]] = defaultdict(set)
        scenes_by_split: dict[str, set[str]] = defaultdict(set)
        for row in split_rows:
            labels_by_split[row.split].add(row.label)
            scenes_by_split[row.split].add(row.scene_id)

        for split in ("train", "val", "test"):
            self.assertEqual(labels_by_split[split], {"common", "rare-a", "rare-b"})
        self.assertTrue(scenes_by_split["train"].isdisjoint(scenes_by_split["val"]))
        self.assertTrue(scenes_by_split["train"].isdisjoint(scenes_by_split["test"]))
        self.assertTrue(scenes_by_split["val"].isdisjoint(scenes_by_split["test"]))
