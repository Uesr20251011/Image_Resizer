from __future__ import annotations

import hashlib
import json
import shutil
import csv
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

Status = Literal["accept", "warn", "reject"]
Mode = Literal["fixed", "bucket"]

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FORMAT_TO_EXTENSION = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


@dataclass(frozen=True)
class ImageSize:
    width: int
    height: int


@dataclass(frozen=True)
class BucketPreset:
    name: str
    square: ImageSize
    landscape: ImageSize
    portrait: ImageSize


@dataclass(frozen=True)
class QualityProfile:
    name: str
    warn_upscale: float
    max_upscale: float
    warn_padding_ratio: float
    max_padding_ratio: float
    warn_aspect_ratio: float
    max_aspect_ratio: float
    min_edge_mean: float
    min_stddev: float
    warn_aspect_mismatch: float
    reject_aspect_mismatch: float


@dataclass(frozen=True)
class ProcessingConfig:
    input_dir: Path
    output_dir: Path
    mode: Mode
    fixed_size: ImageSize | None
    preset: BucketPreset
    quality_profile: QualityProfile
    min_size: int
    recursive: bool
    extensions: frozenset[str]
    reject_dir: Path
    report_json: Path | None
    report_csv: Path | None
    background_color: tuple[int, int, int] = (0, 0, 0)


@dataclass
class ProcessResult:
    source_path: str
    relative_path: str
    output_path: str | None
    output_format: str | None
    original_size: list[int] | None
    target_size: list[int] | None
    resized_size: list[int] | None
    mode: Mode
    preset: str | None
    status: Status
    score: int
    reasons: list[str] = field(default_factory=list)
    scale_factor: float | None = None
    padding_ratio: float | None = None
    content_ratio: float | None = None
    aspect_ratio: float | None = None
    aspect_mismatch: float | None = None
    format_preserved: bool = False
    review_priority: str = "none"
    review_priority_score: int = 0


BUCKET_PRESETS: dict[str, BucketPreset] = {
    "standard": BucketPreset(
        name="standard",
        square=ImageSize(1024, 1024),
        landscape=ImageSize(1152, 896),
        portrait=ImageSize(896, 1152),
    )
}

QUALITY_PROFILES: dict[str, QualityProfile] = {
    "strict": QualityProfile(
        name="strict",
        warn_upscale=1.4,
        max_upscale=1.8,
        warn_padding_ratio=0.25,
        max_padding_ratio=0.4,
        warn_aspect_ratio=2.2,
        max_aspect_ratio=2.8,
        min_edge_mean=8.0,
        min_stddev=15.0,
        warn_aspect_mismatch=0.18,
        reject_aspect_mismatch=0.35,
    ),
    "balanced": QualityProfile(
        name="balanced",
        warn_upscale=1.8,
        max_upscale=2.4,
        warn_padding_ratio=0.38,
        max_padding_ratio=0.55,
        warn_aspect_ratio=2.6,
        max_aspect_ratio=3.2,
        min_edge_mean=6.0,
        min_stddev=10.0,
        warn_aspect_mismatch=0.24,
        reject_aspect_mismatch=0.45,
    ),
    "loose": QualityProfile(
        name="loose",
        warn_upscale=2.2,
        max_upscale=3.0,
        warn_padding_ratio=0.48,
        max_padding_ratio=0.65,
        warn_aspect_ratio=3.0,
        max_aspect_ratio=4.0,
        min_edge_mean=4.0,
        min_stddev=7.0,
        warn_aspect_mismatch=0.32,
        reject_aspect_mismatch=0.55,
    ),
}


class ProcessingError(RuntimeError):
    """Raised when an image cannot be processed safely."""


def iter_image_paths(input_dir: Path, recursive: bool, extensions: frozenset[str]) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() in extensions
    )


def process_dataset(config: ProcessingConfig) -> list[ProcessResult]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.reject_dir.mkdir(parents=True, exist_ok=True)

    results: list[ProcessResult] = []
    source_files = iter_image_paths(config.input_dir, config.recursive, config.extensions)

    for source_path in source_files:
        relative_path = source_path.relative_to(config.input_dir)
        results.append(process_image(source_path, relative_path, config))

    if config.report_json is not None:
        config.report_json.parent.mkdir(parents=True, exist_ok=True)
        report_payload = [asdict(result) for result in results]
        config.report_json.write_text(
            json.dumps(report_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if config.report_csv is not None:
        write_csv_report(results, config.report_csv)

    return results


def process_image(source_path: Path, relative_path: Path, config: ProcessingConfig) -> ProcessResult:
    try:
        normalized, source_format = load_image(source_path)
    except ProcessingError as exc:
        reject_copy_path = copy_to_reject(source_path, relative_path, config.reject_dir)
        return ProcessResult(
            source_path=str(source_path),
            relative_path=str(relative_path),
            output_path=str(reject_copy_path),
            output_format=None,
            original_size=None,
            target_size=None,
            resized_size=None,
            mode=config.mode,
            preset=config.preset.name if config.mode == "bucket" else None,
            status="reject",
            score=0,
            reasons=[str(exc)],
            review_priority="high",
            review_priority_score=100,
        )

    normalized = flatten_to_background(normalized, config.background_color)
    original_size = ImageSize(*normalized.size)
    target_size = pick_target_size(original_size, config)
    resized_size, scale_factor, padding_ratio = compute_resize_metrics(original_size, target_size)
    content_ratio = 1.0 - padding_ratio
    aspect_ratio = max(original_size.width, original_size.height) / max(1, min(original_size.width, original_size.height))
    aspect_mismatch = abs(
        (original_size.width / original_size.height) - (target_size.width / target_size.height)
    ) / (target_size.width / target_size.height)

    reasons: list[str] = []
    penalty = 0

    if min(original_size.width, original_size.height) < config.min_size:
        reasons.append("source_too_small")
        penalty += 45

    penalty += score_detail_issues(normalized, config.quality_profile, reasons)

    if aspect_ratio >= config.quality_profile.max_aspect_ratio:
        reasons.append("extreme_aspect_ratio")
        penalty += 60
    elif aspect_ratio >= config.quality_profile.warn_aspect_ratio:
        reasons.append("high_aspect_ratio")
        penalty += 20

    if scale_factor > config.quality_profile.max_upscale:
        reasons.append("upscale_too_large")
        penalty += 55
    elif scale_factor > config.quality_profile.warn_upscale:
        reasons.append("upscale_risk")
        penalty += 18

    if padding_ratio > config.quality_profile.max_padding_ratio:
        reasons.append("padding_too_large")
        penalty += 60
    elif padding_ratio > config.quality_profile.warn_padding_ratio:
        reasons.append("padding_risk")
        penalty += 18

    if aspect_mismatch > config.quality_profile.reject_aspect_mismatch:
        reasons.append("aspect_mismatch_too_large")
        penalty += 35
    elif aspect_mismatch > config.quality_profile.warn_aspect_mismatch:
        reasons.append("aspect_mismatch_risk")
        penalty += 12

    status = classify_status(reasons)
    score = max(0, 100 - penalty)
    review_priority, review_priority_score = determine_review_priority(status, score, reasons)

    output_format = choose_output_format(source_format)
    output_path = build_output_path(relative_path, config, output_format, status)
    rendered = render_to_canvas(normalized, target_size, resized_size, config.background_color)
    save_image(rendered, output_path, output_format)

    return ProcessResult(
        source_path=str(source_path),
        relative_path=str(relative_path),
        output_path=str(output_path),
        output_format=output_format,
        original_size=[original_size.width, original_size.height],
        target_size=[target_size.width, target_size.height],
        resized_size=[resized_size.width, resized_size.height],
        mode=config.mode,
        preset=config.preset.name if config.mode == "bucket" else None,
        status=status,
        score=score,
        reasons=sorted(set(reasons)),
        scale_factor=round(scale_factor, 4),
        padding_ratio=round(padding_ratio, 4),
        content_ratio=round(content_ratio, 4),
        aspect_ratio=round(aspect_ratio, 4),
        aspect_mismatch=round(aspect_mismatch, 4),
        format_preserved=output_format == source_format,
        review_priority=review_priority,
        review_priority_score=review_priority_score,
    )


def load_image(source_path: Path) -> tuple[Image.Image, str]:
    try:
        with Image.open(source_path) as opened:
            source_format = (opened.format or "PNG").upper()
            if getattr(opened, "is_animated", False) and getattr(opened, "n_frames", 1) > 1:
                raise ProcessingError("animated_image_not_supported")
            try:
                normalized = ImageOps.exif_transpose(opened)
            except Exception as exc:  # pragma: no cover - Pillow failure is environment specific
                raise ProcessingError("exif_transpose_failed") from exc
            normalized.load()
            return normalized.copy(), source_format
    except FileNotFoundError as exc:
        raise ProcessingError("source_not_found") from exc
    except UnidentifiedImageError as exc:
        raise ProcessingError("decode_failed") from exc
    except OSError as exc:
        raise ProcessingError("decode_failed") from exc


def flatten_to_background(image: Image.Image, background_color: tuple[int, int, int]) -> Image.Image:
    if image.mode not in {"RGB", "RGBA", "LA", "P", "L"}:
        image = image.convert("RGBA")

    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, background_color + (255,))
        composited = Image.alpha_composite(background, rgba)
        return composited.convert("RGB")

    if image.mode == "L":
        return image.convert("RGB")

    if image.mode == "P":
        return image.convert("RGB")

    return image.convert("RGB")


def pick_target_size(original_size: ImageSize, config: ProcessingConfig) -> ImageSize:
    if config.mode == "fixed":
        if config.fixed_size is None:
            raise ValueError("fixed_size must be set when mode='fixed'")
        return config.fixed_size

    ratio = original_size.width / original_size.height
    if 0.9 <= ratio <= 1.1:
        return config.preset.square
    if ratio > 1.0:
        return config.preset.landscape
    return config.preset.portrait


def compute_resize_metrics(original_size: ImageSize, target_size: ImageSize) -> tuple[ImageSize, float, float]:
    scale_factor = min(
        target_size.width / original_size.width,
        target_size.height / original_size.height,
    )
    resized_width = max(1, round(original_size.width * scale_factor))
    resized_height = max(1, round(original_size.height * scale_factor))
    resized_size = ImageSize(resized_width, resized_height)
    padding_ratio = 1 - ((resized_width * resized_height) / (target_size.width * target_size.height))
    return resized_size, scale_factor, padding_ratio


def render_to_canvas(
    image: Image.Image,
    target_size: ImageSize,
    resized_size: ImageSize,
    background_color: tuple[int, int, int],
) -> Image.Image:
    resized = image.resize((resized_size.width, resized_size.height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_size.width, target_size.height), background_color)
    offset_x = (target_size.width - resized_size.width) // 2
    offset_y = (target_size.height - resized_size.height) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def score_detail_issues(image: Image.Image, profile: QualityProfile, reasons: list[str]) -> int:
    grayscale = image.convert("L")
    grayscale_stats = ImageStat.Stat(grayscale)
    brightness_stddev = grayscale_stats.stddev[0]
    edge_image = grayscale.filter(ImageFilter.FIND_EDGES)
    edge_mean = ImageStat.Stat(edge_image).mean[0]
    penalty = 0

    if edge_mean < profile.min_edge_mean and brightness_stddev < profile.min_stddev:
        reasons.append("low_detail_or_nearly_solid")
        penalty += 50
    elif edge_mean < profile.min_edge_mean or brightness_stddev < profile.min_stddev:
        reasons.append("detail_risk")
        penalty += 15

    return penalty


def classify_status(reasons: Iterable[str]) -> Status:
    reject_markers = {
        "source_too_small",
        "low_detail_or_nearly_solid",
        "extreme_aspect_ratio",
        "upscale_too_large",
        "padding_too_large",
        "aspect_mismatch_too_large",
    }
    warning_markers = {
        "detail_risk",
        "high_aspect_ratio",
        "upscale_risk",
        "padding_risk",
        "aspect_mismatch_risk",
    }

    reason_set = set(reasons)
    if reason_set & reject_markers:
        return "reject"
    if reason_set & warning_markers:
        return "warn"
    return "accept"


def choose_output_format(source_format: str) -> str:
    normalized_format = source_format.upper()
    if normalized_format in FORMAT_TO_EXTENSION:
        return normalized_format
    return "PNG"


def build_output_path(
    relative_path: Path,
    config: ProcessingConfig,
    output_format: str,
    status: Status,
) -> Path:
    root_dir = config.output_dir if status != "reject" else config.reject_dir
    extension = FORMAT_TO_EXTENSION[output_format]
    destination = root_dir / relative_path.with_suffix(extension)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        digest = hashlib.sha1(str(relative_path).encode("utf-8")).hexdigest()[:8]
        destination = destination.with_stem(f"{destination.stem}_{digest}")

    return destination


def copy_to_reject(source_path: Path, relative_path: Path, reject_dir: Path) -> Path:
    destination = reject_dir / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        digest = hashlib.sha1(str(relative_path).encode("utf-8")).hexdigest()[:8]
        destination = destination.with_stem(f"{destination.stem}_{digest}")
    shutil.copy2(source_path, destination)
    return destination


def save_image(image: Image.Image, output_path: Path, output_format: str) -> None:
    save_kwargs: dict[str, Any] = {}
    if output_format == "JPEG":
        save_kwargs = {"quality": 95, "subsampling": 0, "optimize": True}
    elif output_format == "PNG":
        save_kwargs = {"compress_level": 6}
    elif output_format == "WEBP":
        save_kwargs = {"quality": 95, "method": 6}

    image.save(output_path, format=output_format, **save_kwargs)


def determine_review_priority(status: Status, score: int, reasons: Iterable[str]) -> tuple[str, int]:
    unique_reasons = sorted(set(reasons))
    issue_count = len(unique_reasons)

    if status == "reject":
        priority_score = min(100, 80 + issue_count * 5 + max(0, 40 - score))
        return "high", priority_score

    if status == "warn":
        priority_score = min(89, 45 + issue_count * 8 + max(0, 85 - score))
        if priority_score >= 70:
            return "high", priority_score
        return "medium", priority_score

    priority_score = min(39, issue_count * 5 + max(0, 95 - score))
    if priority_score > 0:
        return "low", priority_score
    return "none", 0


def write_csv_report(results: list[ProcessResult], report_csv: Path) -> None:
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "review_priority_score",
        "review_priority",
        "status",
        "score",
        "source_path",
        "relative_path",
        "output_path",
        "output_format",
        "mode",
        "preset",
        "original_size",
        "target_size",
        "resized_size",
        "scale_factor",
        "padding_ratio",
        "content_ratio",
        "aspect_ratio",
        "aspect_mismatch",
        "format_preserved",
        "reasons",
    ]

    sorted_results = sorted(
        results,
        key=lambda item: (-item.review_priority_score, item.relative_path),
    )

    with report_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in sorted_results:
            writer.writerow(
                {
                    "review_priority_score": result.review_priority_score,
                    "review_priority": result.review_priority,
                    "status": result.status,
                    "score": result.score,
                    "source_path": result.source_path,
                    "relative_path": result.relative_path,
                    "output_path": result.output_path,
                    "output_format": result.output_format,
                    "mode": result.mode,
                    "preset": result.preset,
                    "original_size": format_size(result.original_size),
                    "target_size": format_size(result.target_size),
                    "resized_size": format_size(result.resized_size),
                    "scale_factor": result.scale_factor,
                    "padding_ratio": result.padding_ratio,
                    "content_ratio": result.content_ratio,
                    "aspect_ratio": result.aspect_ratio,
                    "aspect_mismatch": result.aspect_mismatch,
                    "format_preserved": result.format_preserved,
                    "reasons": "|".join(result.reasons),
                }
            )


def format_size(size: list[int] | None) -> str:
    if size is None:
        return ""
    return f"{size[0]}x{size[1]}"
