"""Audit class coverage and source-scene overlap across manifest splits."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

from marsfewshot.manifest import ManifestRow


def summarize_splits(rows: list[ManifestRow]) -> tuple[
    dict[str, int],
    dict[str, int],
    dict[str, dict[str, int]],
    dict[tuple[str, str], set[str]],
]:
    """Return image counts, scene counts, class counts, and scene intersections."""
    if not rows:
        raise ValueError("cannot audit an empty manifest")
    if any(not row.split for row in rows):
        raise ValueError("every row must have a split value to audit splits")

    image_counts: Counter[str] = Counter()
    classes_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    scenes_by_split: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        image_counts[row.split] += 1
        classes_by_split[row.split][row.label] += 1
        scenes_by_split[row.split].add(row.scene_id)

    split_names = sorted(image_counts)
    overlaps = {
        (left, right): scenes_by_split[left] & scenes_by_split[right]
        for left, right in combinations(split_names, 2)
    }
    return (
        dict(image_counts),
        {split: len(scenes) for split, scenes in scenes_by_split.items()},
        {
            split: dict(sorted(counts.items()))
            for split, counts in classes_by_split.items()
        },
        overlaps,
    )
