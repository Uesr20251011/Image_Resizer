from __future__ import annotations

import json
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from img_resize_tool.pipeline import (
    BUCKET_PRESETS,
    QUALITY_PROFILES,
    ImageSize,
    ProcessingConfig,
    process_dataset,
)


def test_fixed_mode_preserves_aspect_with_padding(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    source_dir.mkdir()

    source_path = source_dir / "landscape.jpg"
    create_patterned_image(source_path, (800, 600))

    config = build_config(
        source_dir,
        output_dir,
        mode="fixed",
        fixed_size=ImageSize(1024, 1024),
    )
    results = process_dataset(config)

    assert len(results) == 1
    result = results[0]
    assert result.status == "warn"
    assert result.target_size == [1024, 1024]
    assert result.resized_size == [1024, 768]
    assert result.padding_ratio == 0.25
    assert "aspect_mismatch_risk" in result.reasons

    rendered = Image.open(Path(result.output_path))
    assert rendered.size == (1024, 1024)


def test_bucket_mode_routes_portrait_images(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    source_dir.mkdir()

    create_patterned_image(source_dir / "portrait.png", (600, 900))

    config = build_config(source_dir, output_dir, mode="bucket")
    result = process_dataset(config)[0]

    assert result.target_size == [896, 1152]
    assert result.status == "accept"

    rendered = Image.open(Path(result.output_path))
    assert rendered.size == (896, 1152)


def test_small_images_are_rejected_and_routed_to_reject_dir(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    reject_dir = output_dir / "rejects"
    source_dir.mkdir()

    create_patterned_image(source_dir / "tiny.png", (80, 80))

    config = build_config(
        source_dir,
        output_dir,
        mode="fixed",
        fixed_size=ImageSize(256, 256),
        reject_dir=reject_dir,
        min_size=128,
    )
    result = process_dataset(config)[0]

    assert result.status == "reject"
    assert "source_too_small" in result.reasons
    assert Path(result.output_path).is_file()
    assert reject_dir in Path(result.output_path).parents


def test_corrupted_files_are_copied_to_reject_dir_and_reported(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    report_path = output_dir / "report.json"
    report_csv = output_dir / "report.csv"
    source_dir.mkdir()

    broken = source_dir / "broken.jpg"
    broken.write_bytes(b"not-a-real-image")
    create_patterned_image(source_dir / "ok.png", (700, 700))

    config = build_config(
        source_dir,
        output_dir,
        mode="bucket",
        report_json=report_path,
        report_csv=report_csv,
    )
    results = process_dataset(config)
    result = next(item for item in results if item.relative_path == "broken.jpg")

    assert result.status == "reject"
    assert result.reasons == ["decode_failed"]
    assert Path(result.output_path).read_bytes() == broken.read_bytes()
    assert result.review_priority == "high"
    assert result.review_priority_score == 100

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    broken_row = next(item for item in payload if item["relative_path"] == "broken.jpg")
    assert broken_row["status"] == "reject"
    assert broken_row["reasons"] == ["decode_failed"]
    assert broken_row["review_priority"] == "high"

    with report_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["relative_path"] == "broken.jpg"
    assert rows[0]["review_priority"] == "high"
    assert rows[0]["status"] == "reject"
    assert rows[1]["relative_path"] == "ok.png"


def test_exif_orientation_is_applied_before_bucket_selection(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    source_dir.mkdir()

    exif = Image.Exif()
    exif[274] = 6

    source_path = source_dir / "rotated.jpg"
    image = create_patterned_image(source_path, (900, 600))
    image.save(source_path, exif=exif)

    config = build_config(source_dir, output_dir, mode="bucket")
    result = process_dataset(config)[0]

    assert result.original_size == [600, 900]
    assert result.target_size == [896, 1152]


def build_config(
    input_dir: Path,
    output_dir: Path,
    *,
    mode: str,
    fixed_size: ImageSize | None = None,
    reject_dir: Path | None = None,
    report_json: Path | None = None,
    report_csv: Path | None = None,
    min_size: int = 64,
) -> ProcessingConfig:
    return ProcessingConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        mode=mode,
        fixed_size=fixed_size,
        preset=BUCKET_PRESETS["standard"],
        quality_profile=QUALITY_PROFILES["balanced"],
        min_size=min_size,
        recursive=False,
        extensions=frozenset({".jpg", ".jpeg", ".png", ".webp"}),
        reject_dir=reject_dir or (output_dir / "reject"),
        report_json=report_json,
        report_csv=report_csv,
    )


def create_patterned_image(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size, (20, 20, 20))
    draw = ImageDraw.Draw(image)
    step = max(8, min(size) // 12)

    for x in range(0, size[0], step):
        color = ((x * 5) % 255, 180, 255 - ((x * 3) % 255))
        draw.line((x, 0, x, size[1]), fill=color, width=3)

    for y in range(0, size[1], step):
        color = (255 - ((y * 2) % 255), (y * 7) % 255, 120)
        draw.line((0, y, size[0], y), fill=color, width=2)

    image.save(path)
    return image
