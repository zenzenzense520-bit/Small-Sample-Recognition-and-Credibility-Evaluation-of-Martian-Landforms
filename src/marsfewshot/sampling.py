"""Deterministic class-balanced few-shot sampling from training manifests."""

from __future__ import annotations

import random
from collections import defaultdict

from marsfewshot.manifest import ManifestRow


def sample_k_shot(
    rows: list[ManifestRow], *, shots_per_class: int, seed: int = 20260913
) -> list[ManifestRow]:
    """Select a reproducible, class-balanced support set from the train split."""
    if shots_per_class < 1:
        raise ValueError("shots_per_class must be at least 1")

    train_rows = [row for row in rows if row.split == "train"]
    if not train_rows:
        raise ValueError("manifest contains no rows in the train split")

    rows_by_label: dict[str, list[ManifestRow]] = defaultdict(list)
    for row in train_rows:
        rows_by_label[row.label].append(row)

    insufficient = {
        label: len(class_rows)
        for label, class_rows in sorted(rows_by_label.items())
        if len(class_rows) < shots_per_class
    }
    if insufficient:
        details = ", ".join(
            f"{label}={count}" for label, count in insufficient.items()
        )
        raise ValueError(
            f"cannot sample {shots_per_class}-shot from train split; "
            f"insufficient images per class: {details}"
        )

    rng = random.Random(seed)
    selected: list[ManifestRow] = []
    for label in sorted(rows_by_label):
        class_rows = sorted(rows_by_label[label], key=lambda row: row.path)
        selected.extend(rng.sample(class_rows, shots_per_class))

    return sorted(selected, key=lambda row: (row.label, row.path))
