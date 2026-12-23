import hashlib
import math
import os
import random
import re
from collections.abc import Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import Any, cast

import jinja2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .compare import _load_embedding_cache, embed_image_paths
from .constants import (
    CLIP_MODEL,
    DEFAULT_WALL_ASSUMED_COLUMNS,
    DEDUPE_EMBEDDINGS_FILENAME,
    PINNED_COLUMN,
    WALL_DIVISIBLE_ZOOM_LEVELS,
    WALL_DOUBLE_WIDE_THRESHOLD,
    WALL_LAYOUT_MAX_PASSES,
    WALL_TITLE_TEMPLATE,
)
from .grid import arrange_clip_grid
from .tagging import flagged_metadata_paths, hidden_metadata_paths
from .util import Pathish, quote_display_path


def median_image_aspect_ratio(filepaths: Iterable[Pathish]) -> float:
    """Return the median width-to-height ratio for image files."""
    aspect_ratios = image_aspect_ratios(filepaths)
    return median_aspect_ratio(aspect_ratios.values())


def median_aspect_ratio(aspect_ratios: Iterable[float]) -> float:
    """Return the median aspect ratio from ratio values."""
    sorted_aspect_ratios = sorted(aspect_ratios)

    if not sorted_aspect_ratios:
        return 1.0

    midpoint = len(sorted_aspect_ratios) // 2
    if len(sorted_aspect_ratios) % 2:
        return sorted_aspect_ratios[midpoint]
    return (sorted_aspect_ratios[midpoint - 1] + sorted_aspect_ratios[midpoint]) / 2


def image_display_dimensions(
    filepaths: Iterable[Pathish],
) -> dict[Path, tuple[int, int]]:
    """Return EXIF-oriented image dimensions keyed by path."""
    dimensions: dict[Path, tuple[int, int]] = {}
    for filepath in filepaths:
        image_path = Path(filepath)
        with Image.open(image_path) as image:
            dimensions[image_path] = ImageOps.exif_transpose(image).size
    return dimensions


def image_aspect_ratios(filepaths: Iterable[Pathish]) -> dict[Path, float]:
    """Return display width-to-height ratios keyed by image path."""
    return {
        filepath: width / height
        for filepath, (width, height) in image_display_dimensions(filepaths).items()
        if height > 0
    }


def format_wall_layout_summary(image_count: int, double_wide_count: int) -> str:
    """Format wall cell count and divisibility statistics."""
    cell_count = image_count + double_wide_count

    divisor_range = 20
    n_divisors = 1
    for width in range(2, divisor_range + 1):
        if cell_count % width == 0:
            n_divisors += 1
    divisibility_percentage = 100 * n_divisors / divisor_range

    return (
        f"{image_count} images + {double_wide_count} double-wide = "
        f"{cell_count} ({divisibility_percentage}%)"
    )


def infer_wall_layout(
    aspect_ratios: Mapping[Path, float],
    double_wide_threshold: float = WALL_DOUBLE_WIDE_THRESHOLD,
) -> tuple[float, set[Path]]:
    """Infer a one-cell aspect ratio and double-wide wall tiles."""
    cell_aspect_ratio = median_aspect_ratio(aspect_ratios.values())

    for _ in range(WALL_LAYOUT_MAX_PASSES):
        double_wide_paths = {
            filepath
            for filepath, aspect_ratio in aspect_ratios.items()
            if aspect_ratio > double_wide_threshold * cell_aspect_ratio
        }
        adjusted_aspect_ratios = [
            aspect_ratio / 2 if filepath in double_wide_paths else aspect_ratio
            for filepath, aspect_ratio in aspect_ratios.items()
        ]
        next_cell_aspect_ratio = median_aspect_ratio(adjusted_aspect_ratios)
        if next_cell_aspect_ratio == cell_aspect_ratio:
            break
        cell_aspect_ratio = next_cell_aspect_ratio

    double_wide_paths = {
        filepath
        for filepath, aspect_ratio in aspect_ratios.items()
        if aspect_ratio > double_wide_threshold * cell_aspect_ratio
    }
    return cell_aspect_ratio, double_wide_paths


def paths_with_mtime(filepaths: Iterable[Pathish]) -> list[tuple[float, Path]]:
    """Return file paths paired with their modification times."""
    return [(Path(filepath).stat().st_mtime, Path(filepath)) for filepath in filepaths]


def wall_added_time(filepath: Path) -> int:
    """Return the file creation time, falling back to modification time."""
    stat = filepath.stat()
    return getattr(stat, "st_birthtime_ns", stat.st_mtime_ns)


def select_wall_paths(
    filepaths: list[Path],
    double_wide_paths: set[Path],
    pinned_paths: set[Path],
    max_cells: int,
    keep_recent: int,
) -> list[Path]:
    """Fill a wall budget with pins, recent images, then random images."""
    selected = {filepath for filepath in filepaths if filepath.resolve() in pinned_paths}
    pinned_cells = len(selected) + len(selected & double_wide_paths)
    if pinned_cells > max_cells:
        raise ValueError(f"Pinned images need {pinned_cells} cells but --max-cells is {max_cells}.")
    remaining = max_cells - pinned_cells

    if keep_recent and remaining:
        recent = sorted(
            filepaths,
            key=lambda filepath: (wall_added_time(filepath), filepath),
            reverse=True,
        )[:keep_recent]
        for filepath in recent:
            cost = 2 if filepath in double_wide_paths else 1
            if filepath not in selected and cost <= remaining:
                selected.add(filepath)
                remaining -= cost

    candidates = [filepath for filepath in filepaths if filepath not in selected]
    random.shuffle(candidates)
    sampled_single = None
    skipped_double = None
    for filepath in candidates:
        if not remaining:
            break
        if filepath in double_wide_paths:
            if remaining == 1:
                skipped_double = filepath
                continue
            remaining -= 2
        else:
            remaining -= 1
            sampled_single = filepath
        selected.add(filepath)

    # Recover a stranded cell without replacing a pin or a recent image.
    if remaining == 1 and sampled_single is not None and skipped_double is not None:
        selected.remove(sampled_single)
        selected.add(skipped_double)
    return [filepath for filepath in filepaths if filepath in selected]


def seeded_wall_sort_key(
    directory: Path, filepath: Path, seed: int
) -> tuple[bytes, str]:
    """Return a stable pseudo-random wall sort key for a file path."""
    relative_filepath = Path(os.path.relpath(filepath, directory)).as_posix()
    key_text = f"{seed}\0{relative_filepath}".encode("utf-8", errors="surrogateescape")
    return hashlib.blake2b(key_text, digest_size=16).digest(), relative_filepath


def clip_grid_wall_order(
    filepaths: list[Path],
    double_wide_paths: set[Path],
    directory: Path,
    assume_columns: int = DEFAULT_WALL_ASSUMED_COLUMNS,
    verbose: int = 1,
) -> list[Path]:
    """Order wall paths on a fixed-width CLIP similarity grid."""
    if len(filepaths) < 2:
        return filepaths
    if assume_columns < 1:
        raise ValueError("assume_columns must be positive.")

    vectors = embed_image_paths(
        filepaths,
        verbose=verbose,
        cache_filename=directory / DEDUPE_EMBEDDINGS_FILENAME,
        cache_key=CLIP_MODEL,
    )
    vector_by_path = dict(zip(filepaths, vectors, strict=True))
    expanded_paths = [
        filepath
        for filepath in filepaths
        for _ in range(2 if filepath in double_wide_paths else 1)
    ]
    expanded_vectors = [vector_by_path[filepath] for filepath in expanded_paths]

    cols = assume_columns
    rows = math.ceil(len(expanded_paths) / cols)
    while len(expanded_paths) < rows * cols:
        expanded_paths.append(expanded_paths[0])
        expanded_vectors.append(expanded_vectors[0])

    grid = arrange_clip_grid(
        np.asarray(expanded_vectors),
        rows=rows,
        cols=cols,
        perplexity=min(30.0, len(expanded_paths) - 1),
    )
    ordered_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for index in grid.flat:
        filepath = expanded_paths[int(index)]
        if filepath not in seen_paths:
            ordered_paths.append(filepath)
            seen_paths.add(filepath)
    return ordered_paths


def singular_wall_title_word(word: str) -> str:
    """Return a simple singular display form for a wall title word."""
    if len(word) > 3 and word.endswith("ies"):
        return f"{word[:-3]}y"
    if len(word) > 1 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def wall_title_from_directory(directory: Pathish) -> str:
    """Return a display title inferred from a wall directory name."""
    directory_name = Path(directory).name.replace("_", " ").strip()
    title_words = [
        singular_wall_title_word(word)
        for word in re.split(r"\s+", directory_name.casefold())
        if word
    ]
    if not title_words:
        return "Image Wall"
    return f"{' '.join(title_words).title()} Wall"


def wall_metadata_titles(metadata_filename: Pathish | None) -> dict[str, str]:
    """Return image metadata title text keyed by possible filenames."""
    if metadata_filename is None:
        return {}

    metadata_path = Path(metadata_filename)
    if not metadata_path.is_file():
        return {}

    metadata_df = pd.read_csv(metadata_path)
    titles: dict[str, str] = {}
    for raw_item in metadata_df.to_dict("records"):
        item = cast("dict[str, Any]", raw_item)
        if item.get("status") != "ok":
            continue

        for dimension in ["width", "height"]:
            value = item.get(dimension)
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric_value) and numeric_value.is_integer():
                item[dimension] = int(numeric_value)

        tags = item.get("tags", "")
        item["tags"] = tags.replace(";", ", ") if isinstance(tags, str) else ""
        title = WALL_TITLE_TEMPLATE.format(**item)

        if not title:
            continue

        for column in ["original_filepath", "original_filename", "clean_filename"]:
            value = item.get(column, "")
            if value and isinstance(value, str):
                titles[Path(value).name] = title
                titles[os.fspath(Path(value))] = title

    return titles


def cached_wall_similarity(
    filepaths: list[Path],
    directory: Path,
) -> tuple[list[list[float]], dict[Path, int]]:
    """Return cosine similarities for fresh cached wall embeddings."""
    cache = _load_embedding_cache(
        directory / DEDUPE_EMBEDDINGS_FILENAME,
        CLIP_MODEL,
    )
    cached_paths: list[Path] = []
    cached_vectors: list[np.ndarray] = []
    vector_shape: tuple[int, ...] | None = None
    for filepath in filepaths:
        entry = cache.entries.get(str(filepath.resolve()))
        if entry is None:
            continue
        size, mtime_ns, vector = entry
        stat = filepath.stat()
        vector_array = np.asarray(vector, dtype=np.float64)
        if (
            (size, mtime_ns) != (stat.st_size, stat.st_mtime_ns)
            or vector_array.ndim != 1
            or not np.isfinite(vector_array).all()
            or np.linalg.norm(vector_array) == 0
        ):
            continue
        if vector_shape is None:
            vector_shape = vector_array.shape
        if vector_array.shape != vector_shape:
            continue
        cached_paths.append(filepath)
        cached_vectors.append(vector_array)

    if len(cached_paths) <= len(filepaths) / 2:
        return [], {}

    vectors = np.vstack(cached_vectors)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarities = np.clip(vectors @ vectors.T, -1.0, 1.0)
    similarity_indices = {
        filepath: index for index, filepath in enumerate(cached_paths)
    }
    return similarities.round(6).tolist(), similarity_indices


def generate_wall(
    directory: Pathish,
    find_images_func=None,
    output_filename: Pathish | None = None,
    metadata_filename: Pathish | None = None,
    order: str = "random",
    seed: int | None = None,
    title: str | None = None,
    double_wide_threshold: float = WALL_DOUBLE_WIDE_THRESHOLD,
    assume_columns: int = DEFAULT_WALL_ASSUMED_COLUMNS,
    divisible_zoom: bool = False,
    verbose: int = 1,
    dry_run: bool = False,
    include_hidden: bool = False,
    only_hidden: bool = False,
    max_cells: int | None = None,
    keep_recent: int = 0,
) -> Path:
    """Generate a static image wall HTML file."""
    if include_hidden and only_hidden:
        raise ValueError("include_hidden and only_hidden are mutually exclusive")
    if (max_cells is not None and max_cells < 0) or keep_recent < 0:
        raise ValueError("Wall cell and recent-image limits must be non-negative.")
    if max_cells is not None and (include_hidden or only_hidden):
        raise ValueError("--max-cells can only be used with visible images.")
    if find_images_func is None:
        from .tagging import find_images

        find_images_func = find_images

    directory_path = Path(directory)
    output_path = (
        Path(output_filename)
        if output_filename is not None
        else directory_path / "index.html"
    )
    filepaths = find_images_func(directory_path)
    hidden_paths = hidden_metadata_paths(metadata_filename)
    if only_hidden:
        filepaths = [
            filepath for filepath in filepaths if filepath.resolve() in hidden_paths
        ]
    elif not include_hidden:
        filepaths = [
            filepath for filepath in filepaths if filepath.resolve() not in hidden_paths
        ]
    aspect_ratios = image_aspect_ratios(filepaths)
    aspect_ratio, double_wide_paths = infer_wall_layout(
        aspect_ratios,
        double_wide_threshold,
    )
    if max_cells is not None:
        filepaths = select_wall_paths(
            filepaths,
            double_wide_paths,
            flagged_metadata_paths(metadata_filename, PINNED_COLUMN),
            max_cells,
            keep_recent,
        )
    if order == "name":
        filepaths.sort(key=lambda filepath: filepath.name.casefold())
    elif order == "date":
        filepaths = [
            filepath
            for _, filepath in sorted(paths_with_mtime(filepaths), reverse=True)
        ]
    elif order == "random":
        if seed is None:
            random.shuffle(filepaths)
        else:
            filepaths.sort(
                key=lambda filepath: seeded_wall_sort_key(
                    directory_path, filepath, seed
                )
            )
    elif order != "grid":
        raise ValueError(f"Unsupported wall order: {order}")
    if order == "grid":
        filepaths = clip_grid_wall_order(
            filepaths,
            double_wide_paths,
            directory_path,
            assume_columns,
            verbose,
        )
    cell_width = 200
    cell_height = round(cell_width / aspect_ratio)
    metadata_titles = wall_metadata_titles(metadata_filename)
    similarity_matrix, similarity_indices = cached_wall_similarity(
        filepaths,
        directory_path,
    )
    items = [
        {
            "src": Path(os.path.relpath(filepath, output_path.parent)).as_posix(),
            "alt": filepath.name,
            "title": metadata_titles.get(
                os.fspath(filepath),
                metadata_titles.get(filepath.name, filepath.name),
            ),
            "is_double_wide": filepath in double_wide_paths,
            "mtime_ns": filepath.stat().st_mtime_ns,
            "similarity_index": similarity_indices.get(filepath),
        }
        for filepath in filepaths
    ]

    template_text = (
        resources.files("image_tagger.data")
        .joinpath("wall_template.html")
        .read_text(encoding="utf-8")
    )
    template = jinja2.Environment(autoescape=True).from_string(template_text)
    output = template.render(
        items=items,
        cell_width=cell_width,
        cell_height=cell_height,
        wall_title=title or wall_title_from_directory(directory_path),
        similarity_matrix=similarity_matrix,
        show_grid_control=bool(similarity_matrix),
        zoom_levels=WALL_DIVISIBLE_ZOOM_LEVELS if divisible_zoom else (),
    )
    if not dry_run:
        output_path.write_text(output, encoding="utf-8")
    if verbose >= 1:
        double_wide_count = sum(1 for item in items if item["is_double_wide"])
        if not dry_run:
            print(f"wrote {quote_display_path(output_path)}")
        print(format_wall_layout_summary(len(items), double_wide_count))
    return output_path
