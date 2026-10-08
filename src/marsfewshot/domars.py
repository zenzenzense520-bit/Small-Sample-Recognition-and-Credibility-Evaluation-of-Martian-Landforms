"""Index the published DoMars16k image-folder layout."""

from __future__ import annotations

import re
from pathlib import Path

from marsfewshot.manifest import ManifestRow


_PATCH_NAME = re.compile(
    r"^(?P<scene>[A-Z]\d{2}_\d{6}_\d{4}_[A-Z]{2}_\d{2}[NS]\d{3}[EW])"
    r"_CX\d+_CY\d+$",
    re.ASCII,
)
_SPLITS = {"train", "val", "test"}


def build_domars_manifest(data_root: Path) -> list[ManifestRow]:
    """Build rows from data/{train,val,test}/{class}/*.jpg.

    CTX product IDs are recovered from the published patch filenames, while
    the original author-provided split is retained for baseline comparisons.
    """
    root = data_root.resolve()
    if not root.is_dir():
        raise ValueError(f"DoMars16k data directory does not exist: {data_root}")

    rows: list[ManifestRow] = []
    seen_paths: set[Path] = set()
    for split in sorted(_SPLITS):
        split_dir = root / split
        if not split_dir.is_dir():
            raise ValueError(f"DoMars16k split directory is missing: {split_dir}")
        for image_path in sorted(split_dir.glob("*/*.jpg")):
            match = _PATCH_NAME.fullmatch(image_path.stem)
            if match is None:
                raise ValueError(
                    f"cannot parse CTX scene and patch coordinates from {image_path.name}"
                )
            resolved = image_path.resolve()
            if resolved in seen_paths:
                raise ValueError(f"duplicate image path in DoMars16k: {image_path}")
            seen_paths.add(resolved)
            rows.append(
                ManifestRow(
                    path=str(resolved),
                    label=image_path.parent.name,
                    scene_id=match.group("scene"),
                    split=split,
                )
            )

    if not rows:
        raise ValueError(f"no DoMars16k .jpg patches found under {root}")
    return rows
