from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .pipeline import (
    BUCKET_PRESETS,
    QUALITY_PROFILES,
    ImageSize,
    ProcessingConfig,
    process_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="img-resize-tool",
        description="Batch normalize images and screen risky samples for training datasets.",
    )
    parser.add_argument("--input", required=True, type=Path, help="Input directory containing images.")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for accepted and warning samples.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("fixed", "bucket"),
        help="Use a fixed canvas size or a bucket preset.",
    )
    parser.add_argument("--size", type=parse_size, help="Fixed target size in WIDTHxHEIGHT format.")
    parser.add_argument(
        "--preset",
        default="standard",
        choices=tuple(BUCKET_PRESETS.keys()),
        help="Named bucket preset used when mode=bucket.",
    )
    parser.add_argument("--recursive", action="store_true", help="Scan nested folders recursively.")
    parser.add_argument(
        "--ext",
        default="jpg,jpeg,png,webp",
        help="Comma-separated source extensions to include.",
    )
    parser.add_argument(
        "--quality-threshold",
        default="balanced",
        choices=tuple(QUALITY_PROFILES.keys()),
        help="Quality strictness for warning/reject decisions.",
    )
    parser.add_argument(
        "--min-size",
        default=256,
        type=int,
        help="Reject images whose shorter side is smaller than this threshold.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        help="Optional JSON report path for structured processing results.",
    )
    parser.add_argument(
        "--report-csv",
        type=Path,
        help="Optional CSV report path, sorted by manual review priority.",
    )
    parser.add_argument(
        "--copy-bad-to",
        type=Path,
        help="Optional reject directory. Defaults to <output>/reject.",
    )
    return parser


def parse_size(raw: str) -> ImageSize:
    parts = raw.lower().split("x", maxsplit=1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("size must be in WIDTHxHEIGHT format")
    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("size must use integers") from exc

    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("size values must be positive")

    return ImageSize(width=width, height=height)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "fixed" and args.size is None:
        parser.error("--size is required when --mode fixed")

    if args.mode == "bucket" and args.size is not None:
        parser.error("--size cannot be used when --mode bucket")

    if not args.input.exists() or not args.input.is_dir():
        parser.error("--input must point to an existing directory")

    extensions = frozenset(normalize_extensions(args.ext))
    reject_dir = args.copy_bad_to or (args.output / "reject")

    config = ProcessingConfig(
        input_dir=args.input,
        output_dir=args.output,
        mode=args.mode,
        fixed_size=args.size,
        preset=BUCKET_PRESETS[args.preset],
        quality_profile=QUALITY_PROFILES[args.quality_threshold],
        min_size=args.min_size,
        recursive=args.recursive,
        extensions=extensions,
        reject_dir=reject_dir,
        report_json=args.report_json,
        report_csv=args.report_csv,
    )

    results = process_dataset(config)
    summary = Counter(result.status for result in results)

    print(f"Scanned: {len(results)} image(s)")
    print(f"Accept: {summary.get('accept', 0)}")
    print(f"Warn:   {summary.get('warn', 0)}")
    print(f"Reject: {summary.get('reject', 0)}")
    print(f"Output: {args.output}")
    print(f"Reject: {reject_dir}")

    if args.report_json is not None:
        print(f"Report: {args.report_json}")
    if args.report_csv is not None:
        print(f"CSV:    {args.report_csv}")

    return 0


def normalize_extensions(raw_extensions: str) -> list[str]:
    extensions: list[str] = []
    for item in raw_extensions.split(","):
        cleaned = item.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        extensions.append(cleaned)
    return sorted(set(extensions))
