"""Deterministic source-scene-isolated train/validation/test splitting."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence

from marsfewshot.manifest import ManifestRow


def split_by_scene(
    rows: Sequence[ManifestRow],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 20260913,
) -> list[ManifestRow]:
    """Assign complete scenes to splits, approximately matching requested ratios.

    Scene groups are never divided. A split that omits any class is rejected so
    callers cannot accidentally proceed with an incomplete evaluation set.
    """
    if not rows:
        raise ValueError("cannot split an empty manifest")
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("train, validation, and test ratios must all be positive")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("train, validation, and test ratios must sum to 1")

    grouped: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in rows:
        grouped[row.scene_id].append(row)
    if len(grouped) < 3:
        raise ValueError("at least three distinct scenes are required")

    scene_labels = {
        scene_id: {row.label for row in scene_rows}
        for scene_id, scene_rows in grouped.items()
    }
    scene_counts = Counter(
        label for labels in scene_labels.values() for label in labels
    )
    classes = {row.label for row in rows}
    unsupported = sorted(label for label in classes if scene_counts[label] < 3)
    if unsupported:
        raise ValueError(
            "each class must occur in at least three distinct scenes for a "
            f"three-way scene split; insufficient scenes for: {', '.join(unsupported)}"
        )

    rng = random.Random(seed)
    remaining = list(grouped)
    rng.shuffle(remaining)
    test_scenes, remaining = _select_scenes(
        remaining, grouped, scene_labels, round(len(rows) * test_ratio)
    )
    val_scenes, remaining = _select_scenes(
        remaining, grouped, scene_labels, round(len(rows) * val_ratio)
    )
    assignments = {
        **{scene_id: "train" for scene_id in remaining},
        **{scene_id: "val" for scene_id in val_scenes},
        **{scene_id: "test" for scene_id in test_scenes},
    }
    assignments = _balance_scene_assignment(
        grouped,
        scene_labels,
        assignments,
        ratios,
        seed=seed + 1,
    )

    class_counts = {
        split: Counter(row.label for row in rows if assignments[row.scene_id] == split)
        for split in ("train", "val", "test")
    }
    missing = {
        split: sorted(classes - set(counts))
        for split, counts in class_counts.items()
        if classes - set(counts)
    }
    if missing:
        detail = "; ".join(
            f"{split} is missing {', '.join(labels)}"
            for split, labels in missing.items()
        )
        raise ValueError(
            f"scene split does not cover every class ({detail}); "
            "review scene metadata or use a different fixed seed"
        )

    return [
        ManifestRow(row.path, row.label, row.scene_id, assignments[row.scene_id])
        for row in rows
    ]


def _balance_scene_assignment(
    grouped: dict[str, list[ManifestRow]],
    scene_labels: dict[str, set[str]],
    assignments: dict[str, str],
    ratios: tuple[float, float, float],
    *,
    seed: int,
) -> dict[str, str]:
    """Improve per-class split proportions with deterministic scene swaps/moves."""
    splits = ("train", "val", "test")
    rng = random.Random(seed)
    labels = sorted({row.label for rows in grouped.values() for row in rows})
    total_by_label = Counter(row.label for rows in grouped.values() for row in rows)
    target_by_label = {
        split: {label: total_by_label[label] * ratios[index] for label in labels}
        for index, split in enumerate(splits)
    }
    target_images = {
        split: sum(len(rows) for rows in grouped.values()) * ratios[index]
        for index, split in enumerate(splits)
    }

    counts = {split: Counter() for split in splits}
    scene_label_counts = {split: Counter() for split in splits}
    image_counts = Counter()
    for scene_id, split in assignments.items():
        image_counts[split] += len(grouped[scene_id])
        scene_label_counts[split].update(scene_labels[scene_id])
        for row in grouped[scene_id]:
            counts[split][row.label] += 1

    def score() -> float:
        result = 0.0
        for split in splits:
            for label in labels:
                target = target_by_label[split][label]
                result += (counts[split][label] - target) ** 2 / max(target, 1.0)
            target = target_images[split]
            result += 0.1 * (image_counts[split] - target) ** 2 / max(target, 1.0)
        return result

    def removable(scene_id: str, source: str) -> bool:
        return all(
            scene_label_counts[source][label] > 1
            for label in scene_labels[scene_id]
        )

    scene_ids = list(grouped)
    current_score = score()
    best_score = current_score
    best_assignments = assignments.copy()
    steps = max(20_000, len(scene_ids) * 1_000)
    start_temperature, end_temperature = 80.0, 0.02

    for step in range(steps):
        temperature = start_temperature * (
            end_temperature / start_temperature
        ) ** (step / max(steps - 1, 1))
        first_id = rng.choice(scene_ids)
        first_split = assignments[first_id]
        first_labels = scene_labels[first_id]
        first_rows = grouped[first_id]

        if rng.random() < 0.5:
            destinations = [split for split in splits if split != first_split]
            second_split = rng.choice(destinations)
            if not removable(first_id, first_split):
                continue

            assignments[first_id] = second_split
            image_counts[first_split] -= len(first_rows)
            image_counts[second_split] += len(first_rows)
            for label in first_labels:
                scene_label_counts[first_split][label] -= 1
                scene_label_counts[second_split][label] += 1
            for row in first_rows:
                counts[first_split][row.label] -= 1
                counts[second_split][row.label] += 1
            undo = ("move", first_id, first_split, second_split)
        else:
            other_ids = [
                scene_id
                for scene_id in scene_ids
                if assignments[scene_id] != first_split
            ]
            if not other_ids:
                continue
            second_id = rng.choice(other_ids)
            second_split = assignments[second_id]
            second_labels = scene_labels[second_id]
            second_rows = grouped[second_id]
            if not removable(first_id, first_split) or not removable(
                second_id, second_split
            ):
                continue

            assignments[first_id], assignments[second_id] = second_split, first_split
            image_counts[first_split] += len(second_rows) - len(first_rows)
            image_counts[second_split] += len(first_rows) - len(second_rows)
            for label in first_labels:
                scene_label_counts[first_split][label] -= 1
                scene_label_counts[second_split][label] += 1
            for label in second_labels:
                scene_label_counts[second_split][label] -= 1
                scene_label_counts[first_split][label] += 1
            for row in first_rows:
                counts[first_split][row.label] -= 1
                counts[second_split][row.label] += 1
            for row in second_rows:
                counts[second_split][row.label] -= 1
                counts[first_split][row.label] += 1
            undo = (
                "swap",
                first_id,
                first_split,
                second_id,
                second_split,
            )

        proposed_score = score()
        delta = proposed_score - current_score
        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            current_score = proposed_score
            if current_score < best_score:
                best_score = current_score
                best_assignments = assignments.copy()
            continue

        if undo[0] == "move":
            _, scene_id, source, destination = undo
            assignments[scene_id] = source
            image_counts[source] += len(grouped[scene_id])
            image_counts[destination] -= len(grouped[scene_id])
            for label in scene_labels[scene_id]:
                scene_label_counts[source][label] += 1
                scene_label_counts[destination][label] -= 1
            for row in grouped[scene_id]:
                counts[source][row.label] += 1
                counts[destination][row.label] -= 1
        else:
            _, left_id, left_split, right_id, right_split = undo
            assignments[left_id], assignments[right_id] = left_split, right_split
            left_rows, right_rows = grouped[left_id], grouped[right_id]
            image_counts[left_split] += len(left_rows) - len(right_rows)
            image_counts[right_split] += len(right_rows) - len(left_rows)
            for label in scene_labels[left_id]:
                scene_label_counts[left_split][label] += 1
                scene_label_counts[right_split][label] -= 1
            for label in scene_labels[right_id]:
                scene_label_counts[right_split][label] += 1
                scene_label_counts[left_split][label] -= 1
            for row in left_rows:
                counts[left_split][row.label] += 1
                counts[right_split][row.label] -= 1
            for row in right_rows:
                counts[right_split][row.label] += 1
                counts[left_split][row.label] -= 1

    return best_assignments


def _select_scenes(
    candidates: list[str],
    grouped: dict[str, list[ManifestRow]],
    scene_labels: dict[str, set[str]],
    target_images: int,
) -> tuple[list[str], list[str]]:
    """Choose a whole-scene subset with complete labels and retained coverage."""
    selected: list[str] = []
    remaining = list(candidates)
    selected_count = 0
    total_label_scenes = Counter(
        label for scene_id in remaining for label in scene_labels[scene_id]
    )

    while True:
        selected_labels = {
            label for scene_id in selected for label in scene_labels[scene_id]
        }
        missing_labels = set(total_label_scenes) - selected_labels
        if not missing_labels:
            break

        best_index: int | None = None
        best_score: tuple[int, int] | None = None
        for index, scene_id in enumerate(remaining):
            labels = scene_labels[scene_id]
            if any(total_label_scenes[label] <= 1 for label in labels):
                continue
            gain = len(labels & missing_labels)
            if not gain:
                continue
            error = abs(target_images - selected_count - len(grouped[scene_id]))
            score = (gain, -error)
            if best_score is None or score > best_score:
                best_score = score
                best_index = index
        if best_index is None:
            raise ValueError(
                "could not form a class-complete scene split while preserving "
                "class coverage in the remaining scenes"
            )
        scene_id = remaining.pop(best_index)
        selected.append(scene_id)
        selected_count += len(grouped[scene_id])

        for label in scene_labels[scene_id]:
            total_label_scenes[label] -= 1

    while remaining:
        current_error = abs(target_images - selected_count)
        best_index = None
        best_error = current_error
        for index, scene_id in enumerate(remaining):
            labels = scene_labels[scene_id]
            if any(total_label_scenes[label] <= 1 for label in labels):
                continue
            proposed_error = abs(
                target_images - selected_count - len(grouped[scene_id])
            )
            if proposed_error < best_error:
                best_error = proposed_error
                best_index = index
        if best_index is None:
            break
        scene_id = remaining.pop(best_index)
        selected.append(scene_id)
        selected_count += len(grouped[scene_id])
        for label in scene_labels[scene_id]:
            total_label_scenes[label] -= 1

    return selected, remaining
