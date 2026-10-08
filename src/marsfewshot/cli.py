"""Command-line entry points for manifest validation and scene splitting."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from marsfewshot.audit import summarize_splits
from marsfewshot.domars import build_domars_manifest
from marsfewshot.manifest import ManifestRow, read_manifest, summarize_manifest
from marsfewshot.sampling import sample_k_shot
from marsfewshot.splitting import split_by_scene


def _write_manifest(
    output_path: Path,
    rows: list[ManifestRow],
    *,
    source_manifest_path: Path | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("path", "label", "scene_id", "split")
        )
        writer.writeheader()
        for row in rows:
            image_path = Path(row.path)
            if not image_path.is_absolute() and source_manifest_path is not None:
                image_path = source_manifest_path.parent / image_path
            resolved_image_path = image_path.resolve()
            try:
                portable_path = os.path.relpath(
                    resolved_image_path, output_path.parent.resolve()
                )
            except ValueError:
                portable_path = str(resolved_image_path)
            writer.writerow(
                {
                    "path": portable_path,
                    "label": row.label,
                    "scene_id": row.scene_id,
                    "split": row.split,
                }
            )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="marsfewshot",
        description="Prepare reproducible Mars geomorphology experiment manifests.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate-manifest", help="validate a path/label/scene_id CSV manifest"
    )
    validate.add_argument("manifest", type=Path)

    audit = subparsers.add_parser(
        "audit-manifest", help="report class counts and source-scene overlap by split"
    )
    audit.add_argument("manifest", type=Path)
    audit.add_argument(
        "--require-scene-isolation",
        action="store_true",
        help="exit with an error if any source scene appears in multiple splits",
    )

    split = subparsers.add_parser(
        "split-scenes", help="create a source-scene-isolated train/val/test manifest"
    )
    split.add_argument("manifest", type=Path)
    split.add_argument("--output", required=True, type=Path)
    split.add_argument("--seed", default=20260913, type=int)
    split.add_argument("--train-ratio", default=0.70, type=float)
    split.add_argument("--val-ratio", default=0.15, type=float)
    split.add_argument("--test-ratio", default=0.15, type=float)

    sample = subparsers.add_parser(
        "sample-kshot", help="sample a class-balanced support set from train only"
    )
    sample.add_argument("manifest", type=Path)
    sample.add_argument("--output", required=True, type=Path)
    sample.add_argument("--shots", required=True, type=int)
    sample.add_argument("--seed", default=20260913, type=int)

    index = subparsers.add_parser(
        "index-domars", help="index DoMars16k folders and recover CTX scene IDs"
    )
    index.add_argument("data_root", type=Path)
    index.add_argument("--output", required=True, type=Path)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        if args.command == "index-domars":
            rows = build_domars_manifest(args.data_root)
            summary = summarize_manifest(rows)
            _write_manifest(args.output, rows)
            print(
                f"Indexed {summary.image_count} images, {summary.class_count} classes, "
                f"{summary.scene_count} CTX scenes to {args.output}"
            )
            return

        rows = read_manifest(args.manifest)
        summary = summarize_manifest(rows)

        if args.command == "validate-manifest":
            print(
                f"Valid manifest: {summary.image_count} images, "
                f"{summary.class_count} classes, {summary.scene_count} scenes"
            )
            for label, count in summary.images_per_class.items():
                print(f"  {label}: {count}")
            return

        if args.command == "audit-manifest":
            image_counts, scene_counts, class_counts, overlaps = summarize_splits(rows)
            for split in sorted(image_counts):
                class_summary = ", ".join(
                    f"{label}={count}" for label, count in class_counts[split].items()
                )
                print(
                    f"{split}: {image_counts[split]} images, "
                    f"{scene_counts[split]} scenes, {len(class_counts[split])} classes"
                )
                print(f"  {class_summary}")
            shared = {
                pair: scenes for pair, scenes in overlaps.items() if scenes
            }
            if shared:
                for (left, right), scenes in shared.items():
                    print(
                        f"scene overlap {left}/{right}: {len(scenes)} scenes"
                    )
                if args.require_scene_isolation:
                    raise ValueError("source scenes overlap across splits")
            else:
                print("source-scene overlap: none")
            return

        if args.command == "sample-kshot":
            sampled_rows = sample_k_shot(
                rows, shots_per_class=args.shots, seed=args.seed
            )
            _write_manifest(
                args.output, sampled_rows, source_manifest_path=args.manifest
            )
            class_count = len({row.label for row in sampled_rows})
            print(
                f"Wrote {len(sampled_rows)} train images "
                f"({args.shots}-shot, {class_count} classes) to {args.output}"
            )
            return

        split_rows = split_by_scene(
            rows,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        _write_manifest(
            args.output, split_rows, source_manifest_path=args.manifest
        )
        counts: dict[str, int] = {}
        for row in split_rows:
            counts[row.split] = counts.get(row.split, 0) + 1
        print(
            f"Wrote {len(split_rows)} rows to {args.output} "
            f"(train={counts['train']}, val={counts['val']}, test={counts['test']})"
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
