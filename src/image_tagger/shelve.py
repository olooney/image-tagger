import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
from PIL import Image, ImageOps

from .constants import HIDDEN_COLUMN, PINNED_COLUMN, REVIEW_ID_COLUMN
from .stackmap import StackMap
from .tagging import (
    ensure_metadata_columns,
    ensure_metadata_review_ids,
    flagged_metadata_paths,
    metadata_flag_is_set,
    metadata_row_current_path,
    metadata_row_preference_key,
    new_metadata_review_id,
)
from .util import Pathish, display_file_operation, make_unique, quote_display_path

CALCULATED_METADATA_COLUMNS: tuple[str, ...] = (
    "category",
    "genre",
    "clean_filename",
    "tags",
    "description",
    "quad",
    "nsfw_score",
)


def metadata_row_is_entirely_uncomputed(row: dict[str, Any]) -> bool:
    """Return whether a metadata row has no calculated image values."""
    return all(
        not str(row.get(column, "")).strip()
        for column in CALCULATED_METADATA_COLUMNS
    )


def prune_metadata_rows(
    csv_filename: Pathish,
    *,
    verbose: int = 1,
    dry_run: bool = False,
    fix_sizes: bool = False,
) -> int:
    """Remove invalid/duplicate rows and optionally repair image dimensions."""
    csv_path = Path(csv_filename)
    ensure_metadata_review_ids(csv_path)
    if not csv_path.is_file():
        if verbose >= 1:
            print(f"no metadata file: {csv_path.name}")
        return 0

    if fix_sizes:
        ensure_metadata_columns(csv_path, ["width", "height"])
    try:
        metadata_df = pd.read_csv(csv_path, keep_default_na=False)
    except pd.errors.EmptyDataError:
        if not dry_run:
            csv_path.unlink(missing_ok=True)
        if verbose >= 1:
            print(f"removed 0 row(s) from {csv_path.name}")
        return 0

    rows_to_keep: list[dict[str, Any]] = []
    removed_count = 0
    metadata_rows = [
        cast("dict[str, Any]", dict(raw_item))
        for raw_item in metadata_df.to_dict("records")
    ]
    preferred_by_path: dict[Path, tuple[int, dict[str, Any]]] = {}
    duplicate_positions: set[int] = set()
    flags_by_path: dict[Path, set[str]] = {}
    for position, item in enumerate(metadata_rows):
        current_path = metadata_row_current_path(item)
        if current_path is None:
            continue
        for column in (HIDDEN_COLUMN, PINNED_COLUMN):
            if metadata_flag_is_set(item.get(column)):
                flags_by_path.setdefault(current_path, set()).add(column)
        previous = preferred_by_path.get(current_path)
        if previous is None:
            preferred_by_path[current_path] = (position, item)
            continue
        if metadata_row_preference_key(item, position) > metadata_row_preference_key(
            previous[1],
            previous[0],
        ):
            duplicate_positions.add(previous[0])
            preferred_by_path[current_path] = (position, item)
        else:
            duplicate_positions.add(position)

    for filepath, flags in flags_by_path.items():
        for column in flags:
            preferred_by_path[filepath][1][column] = "True"

    for position, item in enumerate(metadata_rows):
        if position in duplicate_positions:
            if verbose >= 2:
                print(
                    "removing duplicate row: "
                    f"{str(item.get('original_filepath', '')).strip()}"
                )
            removed_count += 1
            continue
        if (
            not any(metadata_flag_is_set(item.get(column)) for column in (HIDDEN_COLUMN, PINNED_COLUMN))
            and metadata_row_is_entirely_uncomputed(item)
        ):
            if verbose >= 2:
                print(
                    "removing uncomputed row: "
                    f"{str(item.get('original_filepath', '')).strip()}"
                )
            removed_count += 1
            continue
        original_path = str(item.get("original_filepath", "")).strip()
        clean_filename = str(item.get("clean_filename", "")).strip()
        candidate_paths = [Path(original_path)] if original_path else []
        if original_path and clean_filename:
            candidate_paths.append(Path(original_path).with_name(clean_filename))
        image_path = next((path for path in candidate_paths if path.is_file()), None)
        if image_path is not None:
            if fix_sizes:
                with Image.open(image_path) as image:
                    width, height = ImageOps.exif_transpose(image).size
                item["width"] = width
                item["height"] = height
            rows_to_keep.append(item)
            continue
        if verbose >= 2:
            print(f"removing row: {original_path}")
        removed_count += 1

    if not dry_run:
        if rows_to_keep:
            pd.DataFrame(rows_to_keep, columns=metadata_df.columns).to_csv(
                csv_path,
                index=False,
            )
        else:
            csv_path.unlink(missing_ok=True)

    if verbose >= 1:
        print(f"removed {removed_count} row(s) from {csv_path.name}")
    return removed_count


def rename_images(
    csv_filename: Pathish,
    verbose: int = 1,
    dry_run: bool = False,
) -> None:
    """Rename images from metadata suggestions."""
    csv_path = Path(csv_filename)
    ensure_metadata_review_ids(csv_path)
    metadata_df = pd.read_csv(csv_path, keep_default_na=False)
    metadata_updated = False
    display_directory = csv_path.parent
    if verbose == 1:
        print(f"working in {quote_display_path(display_directory)}")
    for index, row in metadata_df.iterrows():
        source = Path(row["original_filepath"])

        if row["status"] != "ok" or not row["clean_filename"]:
            if verbose >= 2:
                print(f"skipping errored row {index} {source!r}")
            continue

        new_filename = row["clean_filename"]
        target = source.with_name(new_filename)

        if not source.is_file():
            if verbose >= 2:
                print(f"source file {os.fspath(source)!r} is missing!")
            if verbose >= 1 and not target.is_file():
                print(
                    f"both source file {os.fspath(source)!r} and {os.fspath(target)!r} are missing!"
                )
            continue

        if target == source:
            if verbose >= 2:
                print(f"no rename necessary for {source!r}")
            continue

        if source.suffix.lower() != target.suffix.lower():
            if verbose >= 1:
                print(
                    f"Mismatched file extensions between {os.fspath(source)!r} and {os.fspath(target)!r}; skipping rename!"
                )
            continue

        if target.is_file():
            if verbose >= 1:
                print(f"target {os.fspath(target)!r} already exists!")
            target = Path(make_unique(target))
            if verbose >= 1:
                print(f"proceeding with target {os.fspath(target)!r}.")

        if verbose >= 1:
            print(
                display_file_operation(
                    "renaming",
                    source,
                    target,
                    verbose=verbose,
                    relative_to=display_directory,
                ),
                end="",
            )
        try:
            if not dry_run:
                source.rename(target)
                target_filename = target.name
                if row["clean_filename"] != target_filename:
                    metadata_df.at[index, "clean_filename"] = target_filename
                    metadata_updated = True
            if verbose >= 1:
                print("success!")
        except Exception:
            if verbose >= 1:
                print("error!")
            else:
                print(f"error renaming {os.fspath(source)!r} to {os.fspath(target)!r}!")

    if metadata_updated:
        metadata_df.to_csv(csv_path, index=False)


def append_shelved_metadata(
    row: pd.Series[Any],
    target: Path,
    source_metadata_path: Path,
) -> None:
    """Append shelved image metadata to the target directory metadata file."""
    target_metadata_path = target.parent / source_metadata_path.name
    target_exists = target_metadata_path.is_file()
    pinned = metadata_flag_is_set(row.get(PINNED_COLUMN))
    if not target_exists and not pinned:
        return

    target_row = row.copy()
    target_row["original_filepath"] = os.fspath(target)
    target_row["original_filename"] = target.name
    target_row["clean_filename"] = target.name
    target_row[REVIEW_ID_COLUMN] = new_metadata_review_id()
    if target_exists:
        ensure_metadata_review_ids(target_metadata_path)
        ensure_metadata_columns(target_metadata_path, [HIDDEN_COLUMN, PINNED_COLUMN])
        target_metadata_df = pd.read_csv(target_metadata_path, keep_default_na=False)
        target_filenames = set()
        for column in ["original_filename", "clean_filename"]:
            if column in target_metadata_df:
                target_filenames.update(
                    Path(value).name
                    for value in target_metadata_df[column].dropna()
                    if value
                )
        if target.name in target_filenames:
            if not pinned:
                return
            target_resolved = target.resolve()
            matching_rows = [
                position
                for position, item in enumerate(target_metadata_df.to_dict("records"))
                if metadata_row_current_path(item) == target_resolved
            ]
            if matching_rows:
                target_metadata_df[PINNED_COLUMN] = target_metadata_df[PINNED_COLUMN].astype(object)
                target_metadata_df.loc[matching_rows, PINNED_COLUMN] = "True"
                target_metadata_df.to_csv(target_metadata_path, index=False)
                return
        target_row = target_row.reindex(target_metadata_df.columns)
    target_row.to_frame().T.to_csv(
        target_metadata_path,
        mode="a",
        header=not target_exists,
        index=False,
    )


def _stackmap_alias_for_directory(stackmap: StackMap, directory: Path) -> str | None:
    """Return the configured shelf alias for a directory, if any."""
    resolved_directory = directory.resolve()
    for alias, shelf_directory in stackmap.shelves.items():
        if shelf_directory == resolved_directory:
            return alias
    return None


def shelve_images(
    csv_filename: Pathish,
    stackmap: StackMap,
    verbose: int = 1,
    dry_run: bool = False,
    review_ids: set[str] | None = None,
    prune_verbose: int | None = None,
) -> None:
    """Move images into category folders, while keeping the current shelf scoped."""
    csv_path = Path(csv_filename)
    ensure_metadata_review_ids(csv_path)
    if not csv_path.is_file():
        return

    metadata_df = pd.read_csv(csv_path)
    pinned_paths = flagged_metadata_paths(csv_path, PINNED_COLUMN)
    display_directory = stackmap.filename.parent
    current_alias = _stackmap_alias_for_directory(stackmap, csv_path.parent)
    if verbose == 1:
        print(f"working in {quote_display_path(display_directory)}")
    for position, (index, row) in enumerate(metadata_df.iterrows(), start=1):
        review_id = str(row.get(REVIEW_ID_COLUMN, position))
        if review_ids is not None and review_id not in review_ids:
            continue
        original_source = Path(row["original_filepath"])

        if row["status"] != "ok" or not row["category"]:
            if verbose >= 2:
                print(f"skipping row {index} {original_source!r}")
            continue

        source_filename = row["clean_filename"] or row["original_filename"]
        source = original_source.with_name(source_filename)
        if not source.is_file():
            source = original_source

        if not source.is_file():
            if verbose >= 1:
                print(f"source file {os.fspath(source)!r} is missing!")
            continue

        category = str(row["category"]).strip()
        if category == "default" or category not in stackmap.shelves:
            if verbose >= 1:
                print(
                    f"category {category!r} is not a configured shelf; skipping {source!r}"
                )
            continue
        if current_alias is not None and category == current_alias:
            if verbose >= 2:
                print(f"already in correct shelf {category!r}; skipping {source!r}")
            continue

        target_directory = stackmap.directory_for(category)
        if target_directory is None:
            if verbose >= 1:
                print(
                    f"category {category!r} is not a configured shelf; skipping {source!r}"
                )
            continue
        if not target_directory.is_dir():
            if verbose >= 1:
                print(
                    f"target directory {os.fspath(target_directory)!r} is missing; skipping {os.fspath(source)!r}"
                )
            continue

        target = target_directory / source.name

        if target == source:
            if verbose >= 2:
                print(f"no move necessary for {source!r}")
            continue

        if target.is_file():
            if verbose >= 1:
                print(f"target {os.fspath(target)!r} already exists!")
            target = Path(make_unique(target))
            if verbose >= 1:
                print(f"proceeding with target {os.fspath(target)!r}.")

        if verbose >= 1:
            print(
                display_file_operation(
                    "moving",
                    source,
                    target,
                    verbose=verbose,
                    relative_to=display_directory,
                ),
                end="",
            )
        try:
            if not dry_run:
                if source.resolve() in pinned_paths:
                    row = row.copy()
                    row[PINNED_COLUMN] = "True"
                source.rename(target)
                append_shelved_metadata(row, target, csv_path)
            if verbose >= 1:
                print("success!")
        except Exception:
            if verbose >= 1:
                print("error!")
            else:
                print(f"error moving {os.fspath(source)!r} to {os.fspath(target)!r}!")

    if not dry_run:
        prune_metadata_rows(
            csv_path,
            verbose=verbose if prune_verbose is None else prune_verbose,
        )
