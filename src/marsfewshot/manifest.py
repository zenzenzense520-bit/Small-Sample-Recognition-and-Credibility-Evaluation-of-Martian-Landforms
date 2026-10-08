"""Read and validate the project-wide image manifest."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


REQUIRED_COLUMNS = ("path", "label", "scene_id")


@dataclass(frozen=True)
class ManifestRow:
    path: str
    label: str
    scene_id: str
    split: str = ""


@dataclass(frozen=True)
class ManifestSummary:
    image_count: int
    class_count: int
    scene_count: int
    images_per_class: dict[str, int]


def read_manifest(manifest_path: Path) -> list[ManifestRow]:
    """Load a CSV manifest and reject incomplete or duplicate records."""
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(
                f"{manifest_path}: missing required column(s): {', '.join(missing)}"
            )

        rows: list[ManifestRow] = []
        seen_paths: set[str] = set()
        for line_number, record in enumerate(reader, start=2):
            path = (record.get("path") or "").strip()
            label = (record.get("label") or "").strip()
            scene_id = (record.get("scene_id") or "").strip()
            split = (record.get("split") or "").strip()
            if not path or not label or not scene_id:
                raise ValueError(
                    f"{manifest_path}:{line_number}: path, label, and scene_id "
                    "must not be empty"
                )
            if path in seen_paths:
                raise ValueError(f"{manifest_path}:{line_number}: duplicate path {path!r}")
            seen_paths.add(path)
            rows.append(ManifestRow(path, label, scene_id, split))

    if not rows:
        raise ValueError(f"{manifest_path}: manifest contains no image rows")
    return rows


def summarize_manifest(rows: list[ManifestRow]) -> ManifestSummary:
    """Return basic counts for a non-empty manifest."""
    if not rows:
        raise ValueError("cannot summarize an empty manifest")
    class_counts = Counter(row.label for row in rows)
    return ManifestSummary(
        image_count=len(rows),
        class_count=len(class_counts),
        scene_count=len({row.scene_id for row in rows}),
        images_per_class=dict(sorted(class_counts.items())),
    )


def resolve_image_path(manifest_path: Path, image_path: str) -> Path:
    """Resolve a manifest image path relative to the manifest's directory."""
    candidate = Path(image_path)
    if candidate.is_absolute():
        return candidate
    return manifest_path.parent / candidate
