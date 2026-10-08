import unittest

from marsfewshot.manifest import ManifestRow
from marsfewshot.sampling import sample_k_shot


def _rows() -> list[ManifestRow]:
    rows = []
    for label in ("crater", "dune"):
        for index in range(4):
            rows.append(
                ManifestRow(
                    path=f"{label}-{index}.jpg",
                    label=label,
                    scene_id=f"scene-{index}",
                    split="train",
                )
            )
        rows.append(
            ManifestRow(
                path=f"{label}-test.jpg",
                label=label,
                scene_id="test-scene",
                split="test",
            )
        )
    return rows


class KShotSamplingTests(unittest.TestCase):
    def test_samples_exact_k_per_class_from_train_only(self) -> None:
        selected = sample_k_shot(_rows(), shots_per_class=2, seed=11)

        self.assertEqual(len(selected), 4)
        self.assertEqual(
            {
                label: sum(row.label == label for row in selected)
                for label in ("crater", "dune")
            },
            {"crater": 2, "dune": 2},
        )
        self.assertTrue(all(row.split == "train" for row in selected))
        self.assertNotIn("crater-test.jpg", {row.path for row in selected})

    def test_is_reproducible_and_seed_controls_selection(self) -> None:
        rows = _rows()

        self.assertEqual(
            sample_k_shot(rows, shots_per_class=2, seed=11),
            sample_k_shot(rows, shots_per_class=2, seed=11),
        )
        self.assertNotEqual(
            sample_k_shot(rows, shots_per_class=2, seed=11),
            sample_k_shot(rows, shots_per_class=2, seed=12),
        )

    def test_rejects_nonpositive_shots(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1"):
            sample_k_shot(_rows(), shots_per_class=0)

    def test_rejects_missing_train_split(self) -> None:
        rows = [ManifestRow("a.jpg", "crater", "scene-a")]

        with self.assertRaisesRegex(ValueError, "no rows in the train split"):
            sample_k_shot(rows, shots_per_class=1)

    def test_rejects_classes_with_too_few_training_images(self) -> None:
        rows = [
            ManifestRow("a.jpg", "crater", "scene-a", "train"),
            ManifestRow("b.jpg", "dune", "scene-b", "train"),
        ]

        with self.assertRaisesRegex(ValueError, "insufficient images per class"):
            sample_k_shot(rows, shots_per_class=2)
