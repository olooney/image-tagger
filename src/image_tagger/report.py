import csv
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from .compare import _reviewed_cached_image_paths
from .constants import (
    CLIP_MODEL,
    DEDUPE_EMBEDDINGS_FILENAME,
    DEFAULT_AUTOMATIC_THRESHOLD,
    DEFAULT_LARGE_IMAGE_THRESHOLD,
    DEFAULT_LLM_THRESHOLD,
    GALLERY_NAME,
    IMAGE_EXTENSIONS,
)
from .tagging import (
    find_images,
    is_hidden_metadata_value,
    metadata_row_current_path,
    metadata_row_preference_key,
)
from .util import Pathish, quote_display_path
from .wall import (
    format_wall_layout_summary,
    image_display_dimensions,
    infer_wall_layout,
)


def _format_report_counts(title: str, counts: Counter[str]) -> list[str]:
    """Format one labeled, right-aligned report breakdown."""
    if not counts:
        return []
    longest_name = max(len(name) for name in counts)
    widest_count = len(str(max(counts.values())))
    lines = [f"{title}:"]
    lines.extend(
        f"    {name:<{longest_name}}     {count:>{widest_count}}"
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    )
    return lines


def _format_file_size(size_bytes: int) -> str:
    """Format a file size using decimal units."""
    units = ["B", "Kb", "Mb", "Gb", "Tb"]
    size = float(size_bytes)
    for unit in units:
        if size < 1000 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1000
    raise AssertionError("unreachable")


def _metadata_paths(row: Mapping[str, str]) -> set[Path]:
    """Return possible current image paths represented by one metadata row."""
    original_filepath = row.get("original_filepath", "").strip()
    if not original_filepath:
        return set()
    original_path = Path(original_filepath)
    paths = {original_path}
    clean_filename = row.get("clean_filename", "").strip()
    if clean_filename:
        paths.add(original_path.with_name(clean_filename))
    return paths


def _format_largest_images(
    directory_path: Path,
    image_paths: set[Path],
    dimensions_by_path: Mapping[Path, tuple[int, int]],
) -> list[str]:
    """Format the largest image paths as an aligned report table."""
    sorted_paths = sorted(
        image_paths,
        key=lambda path: (
            -dimensions_by_path[path][1],
            -dimensions_by_path[path][0],
            -path.stat().st_size,
            path,
        ),
    )
    items = [
        (
            quote_display_path(path.relative_to(directory_path)),
            f"{dimensions_by_path[path][0]}x{dimensions_by_path[path][1]}",
            _format_file_size(path.stat().st_size),
        )
        for path in sorted_paths
    ]
    filename_width = max(len(filename) for filename, _, _ in items)
    dimensions_width = max(len(dimensions) for _, dimensions, _ in items)
    size_width = max(len(size) for _, _, size in items)
    return [
        f"{filename:<{filename_width}}     {dimensions:>{dimensions_width}}     "
        f"{size:>{size_width}}"
        for filename, dimensions, size in items
    ]


def _format_filename_mismatches(
    directory_path: Path,
    mismatches: list[tuple[Path, str]],
) -> list[str]:
    """Format current and suggested filenames in aligned columns."""
    items = [
        (quote_display_path(path.relative_to(directory_path)), clean_filename)
        for path, clean_filename in mismatches[:5]
    ]
    filename_width = max(len(current_filename) for current_filename, _ in items)
    return [
        f"{current_filename:<{filename_width}}     {clean_filename}"
        for current_filename, clean_filename in items
    ]


def _format_report_paths(directory_path: Path, paths: list[Path]) -> list[str]:
    """Format relative image paths as indented report details."""
    return [
        f"    {quote_display_path(path.relative_to(directory_path))}"
        for path in paths
    ]


def _format_size_mismatches(
    directory_path: Path,
    mismatches: list[tuple[Path, tuple[int, int] | None, tuple[int, int]]],
) -> list[str]:
    """Format metadata and actual image dimensions for mismatched paths."""
    items = [
        (
            quote_display_path(path.relative_to(directory_path)),
            f"{saved[0]}x{saved[1]}" if saved is not None else "missing",
            f"{actual[0]}x{actual[1]}",
        )
        for path, saved, actual in mismatches
    ]
    path_width = max(len(path) for path, _, _ in items)
    saved_width = max(len(saved) for _, saved, _ in items)
    return [
        f"    {path:<{path_width}}     {saved:>{saved_width}}     {actual}"
        for path, saved, actual in items
    ]


def gallery_is_out_of_date(directory_path: Path, image_paths: list[Path]) -> bool:
    """Return whether the gallery index predates the newest image."""
    gallery_path = directory_path / GALLERY_NAME
    return (
        bool(image_paths)
        and gallery_path.is_file()
        and (
            gallery_path.stat().st_mtime_ns
            < max(path.stat().st_mtime_ns for path in image_paths)
        )
    )


def report_images(
    directory: Pathish,
    metadata_filename: Pathish,
    large_image_threshold: int = DEFAULT_LARGE_IMAGE_THRESHOLD,
    verbose: int = 1,
) -> str:
    """Build a text report for the images in one directory tree."""
    directory_path = Path(directory)
    image_paths = sorted(
        path
        for path in directory_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    metadata_candidates_by_path: dict[Path, list[tuple[int, dict[str, str]]]] = {}
    metadata_rows: list[tuple[int, dict[str, str]]] = []
    metadata_path = Path(metadata_filename)
    if metadata_path.is_file():
        with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
            for position, row in enumerate(csv.DictReader(metadata_file)):
                metadata_rows.append((position, row))
                for path in _metadata_paths(row):
                    metadata_candidates_by_path.setdefault(path.resolve(), []).append(
                        (position, row)
                    )
    metadata_by_path = {
        path: max(
            candidates,
            key=lambda candidate: metadata_row_preference_key(
                candidate[1],
                candidate[0],
            ),
        )[1]
        for path, candidates in metadata_candidates_by_path.items()
    }
    image_paths_by_resolved = {path.resolve(): path for path in image_paths}
    metadata_rows_by_current_path: dict[Path, list[dict[str, str]]] = {}
    for _, row in metadata_rows:
        current_path = metadata_row_current_path(row)
        if current_path in image_paths_by_resolved:
            metadata_rows_by_current_path.setdefault(current_path, []).append(row)
    duplicate_metadata_paths = sorted(
        image_paths_by_resolved[path]
        for path, rows in metadata_rows_by_current_path.items()
        if len(rows) > 1
    )
    duplicate_metadata_row_count = sum(
        len(rows) - 1
        for rows in metadata_rows_by_current_path.values()
        if len(rows) > 1
    )
    hidden_image_paths = {
        path
        for path in image_paths
        if is_hidden_metadata_value(
            metadata_by_path.get(path.resolve(), {}).get("hidden", "")
        )
    }
    visible_image_paths = [
        path for path in image_paths if path not in hidden_image_paths
    ]
    dimensions_by_path = image_display_dimensions(image_paths)
    size_mismatches: list[tuple[Path, tuple[int, int] | None, tuple[int, int]]] = []
    for path in image_paths:
        row = metadata_by_path.get(path.resolve())
        if row is None:
            continue
        try:
            saved_dimensions = (
                int(float(row.get("width", ""))),
                int(float(row.get("height", ""))),
            )
        except (TypeError, ValueError):
            saved_dimensions = None
        actual_dimensions = dimensions_by_path[path]
        if saved_dimensions != actual_dimensions:
            size_mismatches.append((path, saved_dimensions, actual_dimensions))
    aspect_ratios = {
        path: width / height
        for path, (width, height) in dimensions_by_path.items()
        if path in visible_image_paths and height > 0
    }
    _, double_wide_paths = infer_wall_layout(aspect_ratios)
    wall_layout_summary = format_wall_layout_summary(
        len(visible_image_paths),
        len(double_wide_paths),
    )

    extension_counts = Counter(path.suffix.lower() for path in image_paths)
    category_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    missing_metadata_paths: list[Path] = []
    clean_filename_mismatches: list[tuple[Path, str]] = []
    for path in image_paths:
        row = metadata_by_path.get(path.resolve())
        if row is None:
            missing_metadata_paths.append(path)
            continue
        category = row.get("category", "").strip()
        genre = row.get("genre", "").strip()
        if category:
            category_counts[category] += 1
        if genre:
            genre_counts[genre] += 1
        try:
            tags = json.loads(row.get("tags", "[]"))
        except json.JSONDecodeError:
            tags = []
        if isinstance(tags, list):
            tag_counts.update(tag for tag in tags if isinstance(tag, str) and tag)
        clean_name = row.get("clean_filename", "").strip()
        if clean_name and path.name != clean_name:
            clean_filename_mismatches.append((path, clean_name))

    dedupe_image_paths = find_images(directory_path)
    reviewed_paths = _reviewed_cached_image_paths(
        dedupe_image_paths,
        directory_path / DEDUPE_EMBEDDINGS_FILENAME,
        CLIP_MODEL,
        DEFAULT_AUTOMATIC_THRESHOLD,
        DEFAULT_LLM_THRESHOLD,
    )
    unreviewed_paths = sorted(set(dedupe_image_paths) - reviewed_paths)
    top_tags = Counter(dict(tag_counts.most_common(20)))
    large_image_paths = [
        path for path in image_paths if path.stat().st_size > large_image_threshold
    ]
    largest_paths = {
        *sorted(
            large_image_paths,
            key=lambda path: (-dimensions_by_path[path][0], path),
        )[:5],
        *sorted(
            large_image_paths,
            key=lambda path: (-dimensions_by_path[path][1], path),
        )[:5],
        *sorted(
            large_image_paths,
            key=lambda path: (-path.stat().st_size, path),
        )[:5],
    }

    sections = [
        [
            f"Number of images: {len(image_paths)}",
            f"Number of visible images: {len(visible_image_paths)}",
            f"Number of hidden images: {len(hidden_image_paths)}",
            wall_layout_summary,
        ],
        _format_report_counts("Extensions", extension_counts),
        _format_report_counts("Categories", category_counts),
        _format_report_counts("Genres", genre_counts),
        _format_report_counts("Tags", top_tags),
    ]
    outstanding_checks: list[str] = []
    if missing_metadata_paths:
        outstanding_checks.append(
            f"Number of images not in metadata: {len(missing_metadata_paths)}"
        )
        if verbose >= 2:
            outstanding_checks.extend(
                _format_report_paths(directory_path, missing_metadata_paths)
            )
    if duplicate_metadata_row_count:
        outstanding_checks.append(
            f"Number of duplicate metadata rows: {duplicate_metadata_row_count}"
        )
        if verbose >= 2:
            outstanding_checks.extend(
                _format_report_paths(directory_path, duplicate_metadata_paths)
            )
    if size_mismatches:
        outstanding_checks.append(
            f"Number of metadata size mismatches: {len(size_mismatches)}"
        )
        if verbose >= 2:
            outstanding_checks.extend(
                _format_size_mismatches(directory_path, size_mismatches)
            )
    if unreviewed_paths:
        outstanding_checks.append(
            f"Number of images not reviewed for dupes: {len(unreviewed_paths)}"
        )
        if verbose >= 2:
            outstanding_checks.extend(
                _format_report_paths(directory_path, unreviewed_paths)
            )
    if clean_filename_mismatches:
        outstanding_checks.append(
            "Number of images where the filename does not match the clean filename: "
            f"{len(clean_filename_mismatches)}"
        )
        outstanding_checks.extend(
            _format_filename_mismatches(
                directory_path,
                clean_filename_mismatches,
            )
        )
    if gallery_is_out_of_date(directory_path, image_paths):
        outstanding_checks.append(f"{GALLERY_NAME.name} is out of date.")
    if outstanding_checks:
        sections.append(outstanding_checks)
    if largest_paths:
        sections.append(
            [
                "Largest Images:",
                "",
                *_format_largest_images(
                    directory_path,
                    largest_paths,
                    dimensions_by_path,
                ),
            ]
        )
    return "\n\n".join("\n".join(section) for section in sections if section)
