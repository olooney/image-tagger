import base64
import csv
import json
import os
import re
import shutil
import sys
import uuid
from collections.abc import Callable
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import BaseModel
from send2trash.exceptions import TrashPermissionError

from image_tagger import cli, compare, dedupe, review_app, tagging, transform, wall
from image_tagger.compare import (
    ClipImageComparisonMethod,
    EmbeddingCache,
    ImageDuplicateMatch,
    ImageSimilarity,
    _load_embedding_cache,
    _mark_images_deduped,
    _reviewed_cached_image_paths,
    _save_embedding_cache,
    dedupe_image_matches,
    dedupe_new_image_matches,
    embed_image_paths,
)
from image_tagger.constants import (
    CLIP_MODEL,
    DEDUPE_EMBEDDINGS_FILENAME,
    DEDUPE_REVIEW_FILENAME,
    DEFAULT_AUTOMATIC_THRESHOLD,
    DEFAULT_LLM_THRESHOLD,
    EMBEDDING_CACHE_VERSION,
    REVIEW_ID_COLUMN,
    WELCOME_EXTENSIONS,
)
from image_tagger.dedupe import (
    DedupeReviewEntry,
    _dedupe_review_entry,
    dedupe_images,
    generate_dedupe_review,
)
from image_tagger.gallery import generate_gallery
from image_tagger.report import _format_filename_mismatches, report_images
from image_tagger.shelve import prune_metadata_rows, shelve_images
from image_tagger.stackmap import StackMap, find_stackmap
from image_tagger.tagging import (
    csv_columns,
    ensure_metadata_review_ids,
    find_images,
    image_tag_response_model,
    tag_image,
)
from image_tagger.util import display_path, make_unique, quote_display_path
from image_tagger.vision import (
    VisionModelClientAdapter,
    VisionModelProvider,
    VisionTaskResult,
)
from image_tagger.wall import clip_grid_wall_order, infer_wall_layout, paths_with_mtime

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
TEST_STACKMAP_TEMPLATE: Path = REPO_ROOT / "tests" / ".stackmap"


CATEGORIES: list[str] = [
    "ai",
    "art",
    "books",
    "comics",
    "diagrams",
    "horror",
    "hygge",
    "memes",
    "photography",
    "speculative",
    "vintage",
]


TEST_CLEAN_FILENAMES: dict[str, str] = {
    "a.b.jpg": "dotted_photo.jpg",
    "ai.jpg": "robot_portrait.jpg",
    "art.png": "picasso.png",
    "books.jpg": "library_book.jpg",
    "books_cover.jpg": "library_book.jpg",
    "comics.png": "garfield.png",
    "comics2.png": "garfield2.png",
    "diagrams.png": "flowchart.png",
    "horror.jpg": "haunted_house.jpg",
    "hygge.png": "cozy_room.png",
    "memes.jpg": "office_meme.jpg",
    "photography.jpg": "city_street.jpg",
    "speculative.jpg": "space_station.jpg",
    "vintage.tiff": "antique_camera.tiff",
}


TEST_CATEGORIES: dict[str, str] = {
    "a.b.jpg": "photography",
    "ai.jpg": "ai",
    "art.png": "art",
    "books.jpg": "books",
    "books_cover.jpg": "books",
    "comics.png": "comics",
    "comics2.png": "comics",
    "diagrams.png": "diagrams",
    "horror.jpg": "horror",
    "hygge.png": "hygge",
    "memes.jpg": "memes",
    "photography.jpg": "photography",
    "speculative.jpg": "speculative",
    "vintage.tiff": "vintage",
}


def wall_image_srcs(html: str) -> list[str]:
    """Return rendered wall image sources in order."""
    return re.findall(r'<img src="([^"]+)"', html)


PROMPTS: list[str] = []


class MockVisionModelClientAdapter(VisionModelClientAdapter):
    """Vision adapter with deterministic test metadata."""

    provider_name = "Mock"
    model = "mock-vision"

    def vision_task(
        self,
        image_base64: str | list[str],
        prompt: str,
        response_format: type[BaseModel],
    ) -> VisionTaskResult:
        """Return canned metadata for a prompt filename."""
        PROMPTS.append(prompt)
        filename = prompt.rsplit('Current filename: "', maxsplit=1)[1].split(
            '"', maxsplit=1
        )[0]
        category = TEST_CATEGORIES[filename]
        clean_filename = TEST_CLEAN_FILENAMES[filename]
        filename_already_makes_sense = clean_filename == filename
        content = json.dumps(
            {
                "description": f"Mock description for {filename}.",
                "category": category,
                "genre": "mock",
                "tags": [category, "mock"],
                "filename_already_makes_sense": filename_already_makes_sense,
                "filename": clean_filename,
            }
        )
        return VisionTaskResult(
            data=response_format.model_validate_json(content),
            model=self.model,
            total_tokens=0,
        )

    def cleanup(self) -> None:
        """No-op cleanup for tests."""
        pass


class MockSameImageClientAdapter(VisionModelClientAdapter):
    """Vision adapter with deterministic same-image judgements."""

    provider_name = "Mock"
    model = "mock-vision"

    def __init__(self, keep: str) -> None:
        """Store the judgement to return."""
        self.keep = keep
        self.calls: list[list[str] | str] = []
        self.prompts: list[str] = []

    def vision_task(
        self,
        image_base64: str | list[str],
        prompt: str,
        response_format: type[BaseModel],
    ) -> VisionTaskResult:
        """Return a canned same-image judgement."""
        self.calls.append(image_base64)
        self.prompts.append(prompt)
        content = json.dumps(
            {
                "thinking": f"keep {self.keep}",
                "keep": self.keep,
            }
        )
        return VisionTaskResult(
            data=response_format.model_validate_json(content),
            model=self.model,
            total_tokens=0,
        )

    def cleanup(self) -> None:
        """No-op cleanup for tests."""
        pass


class MockTransformClientAdapter(VisionModelClientAdapter):
    """Vision adapter returning one normalized crop decision."""

    provider_name = "Mock"
    model = "mock-transform"

    def __init__(self, points: list[list[float]] | None = None) -> None:
        """Start with no recorded transform requests."""
        self.calls: list[list[str] | str] = []
        self.points = points or [
            [0.05, 0.05],
            [0.95, 0.05],
            [0.95, 0.95],
            [0.05, 0.95],
        ]

    def vision_task(
        self,
        image_base64: str | list[str],
        prompt: str,
        response_format: type[BaseModel],
    ) -> VisionTaskResult:
        """Return one refined crop from the supplied CV guesses."""
        self.calls.append(image_base64)
        content = {
            "which": "contour",
            "adjustments": "Inset the cover edges.",
            "points": self.points,
        }
        return VisionTaskResult(
            data=response_format.model_validate(content),
            model=self.model,
            total_tokens=0,
        )

    def cleanup(self) -> None:
        """No-op cleanup for tests."""
        pass


class FakeImageComparisonMethod:
    """Comparison method returning prebuilt similarities."""

    def __init__(self, scores: dict[tuple[str, str], float]) -> None:
        """Store scores by path name pair."""
        self.scores = scores
        self.calls: list[tuple[list[Path], list[Path] | None, int, int]] = []

    def compare(
        self,
        left_images: list[Path],
        right_images: list[Path] | None = None,
        *,
        batch_size: int = 32,
        verbose: int = 1,
    ) -> list[ImageSimilarity]:
        """Return configured scores for self or rectangular comparison."""
        self.calls.append((left_images, right_images, batch_size, verbose))
        pairs: list[tuple[Path, Path]] = []
        if right_images is None:
            for left_index, left_path in enumerate(left_images):
                for right_path in left_images[left_index + 1 :]:
                    pairs.append((left_path, right_path))
        else:
            for left_path in left_images:
                for right_path in right_images:
                    if left_path != right_path:
                        pairs.append((left_path, right_path))
        return [
            ImageSimilarity(
                score=score,
                left_path=left_path,
                right_path=right_path,
            )
            for left_path, right_path in pairs
            if (score := self.scores.get((left_path.name, right_path.name))) is not None
        ]


class FakeClipEmbedder:
    """Embed batches predictably while recording work performed."""

    def __init__(self) -> None:
        """Start with no embedded batches."""
        self.batch_sizes: list[int] = []

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return one constant vector per image."""
        self.batch_sizes.append(len(images))
        return np.ones((len(images), 3), dtype=np.float64)


def test_clip_comparison_defers_model_loading() -> None:
    """Avoid loading CLIP until an uncached batch needs embedding."""
    comparison_method = ClipImageComparisonMethod()

    assert comparison_method.client is None


def test_transform_images_overwrites_source_and_writes_debug_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply one shared VLM crop and report all three guesses plus the result."""
    source_path = tmp_path / "book.png"
    Image.new("RGB", (100, 100), "white").save(source_path)
    client = MockTransformClientAdapter()
    trashed_paths: list[Path] = []

    def fake_send2trash(path: Path) -> None:
        trashed_paths.append(path)
        path.unlink()

    monkeypatch.setattr(transform, "send2trash", fake_send2trash)

    entries = transform.transform_images(
        tmp_path,
        client_adapter=client,
        verbose=0,
    )

    assert len(entries) == 1
    assert entries[0].status == "Transformed"
    assert len(client.calls) == 1
    assert isinstance(client.calls[0], list) and len(client.calls[0]) == 3
    assert trashed_paths == [source_path]
    with Image.open(source_path) as transformed:
        assert transformed.size == (89, 89)
    review_html = (tmp_path / transform.TRANSFORM_REVIEW_FILENAME).read_text()
    assert "Perspective Transform Review" in review_html
    assert "book.png" in review_html
    assert "Hough guess" in review_html
    assert "Contour guess" in review_html
    assert "VLM guess" in review_html
    assert "Final crop" in review_html
    assert "Inset the cover edges." in review_html
    assert "attempt" not in review_html


def test_transform_images_dry_run_only_writes_debug_report(tmp_path: Path) -> None:
    """Run crop inference and reporting without replacing source images."""
    source_path = tmp_path / "book.png"
    Image.new("RGB", (100, 100), "white").save(source_path)
    original_bytes = source_path.read_bytes()

    entries = transform.transform_images(
        tmp_path,
        client_adapter=MockTransformClientAdapter(),
        verbose=0,
        dry_run=True,
    )

    assert source_path.read_bytes() == original_bytes
    assert entries[0].status == "Would transform"
    assert (tmp_path / transform.TRANSFORM_REVIEW_FILENAME).is_file()


def test_transform_images_downsamples_large_vlm_inputs(tmp_path: Path) -> None:
    """Send large source images and overlays to the VLM at a bounded size."""
    source_path = tmp_path / "book.png"
    Image.new("RGB", (2400, 1200), "white").save(source_path)
    client = MockTransformClientAdapter()

    transform.transform_images(
        tmp_path,
        client_adapter=client,
        verbose=0,
        dry_run=True,
    )

    assert len(client.calls) == 1
    payloads = client.calls[0]
    assert isinstance(payloads, list)
    sizes = [
        Image.open(BytesIO(base64.b64decode(payload))).size for payload in payloads
    ]
    assert sizes == [(1000, 500)] * 3


def test_transform_images_skips_full_image_crop(tmp_path: Path) -> None:
    """Avoid resampling an image when the VLM returns its full frame."""
    source_path = tmp_path / "book.png"
    Image.new("RGB", (100, 100), "white").save(source_path)
    original_bytes = source_path.read_bytes()
    client = MockTransformClientAdapter(
        [[0, 0], [1, 0], [1, 1], [0, 1]],
    )

    entries = transform.transform_images(
        tmp_path,
        client_adapter=client,
        verbose=0,
    )

    assert source_path.read_bytes() == original_bytes
    assert entries[0].status == "No transform needed"


def test_transform_images_preserves_source_when_trash_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the original and remove the staged crop when trash is unavailable."""
    source_path = tmp_path / "book.png"
    Image.new("RGB", (100, 100), "white").save(source_path)
    original_bytes = source_path.read_bytes()

    def unavailable_trash(path: Path) -> None:
        raise TrashPermissionError(path)

    monkeypatch.setattr(transform, "send2trash", unavailable_trash)

    entries = transform.transform_images(
        tmp_path,
        client_adapter=MockTransformClientAdapter(),
        verbose=0,
    )

    assert source_path.read_bytes() == original_bytes
    assert entries[0].status == "Write failed"
    assert list(tmp_path.glob(".*.crop-*")) == []


def test_crop_cli_previews_dry_run_report_unless_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
) -> None:
    """Open the dry-run debug report unless --no-preview is set."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    calls: list[dict[str, object]] = []
    previewed: list[Path] = []

    def fake_transform_images(directory: Path, **kwargs: object) -> list[object]:
        calls.append({"directory": directory, **kwargs})
        (directory / transform.TRANSFORM_REVIEW_FILENAME).write_text("report")
        return []

    monkeypatch.setattr(transform, "transform_images", fake_transform_images)
    monkeypatch.setattr(cli, "preview", previewed.append)

    run_cli("crop", str(uploads_dir), "--provider", "qwen", "--dry-run", "-v")
    run_cli("crop", str(uploads_dir), "--dry-run", "--no-preview")

    assert calls[0] == {
        "directory": uploads_dir,
        "provider": VisionModelProvider.QWEN,
        "verbose": 2,
        "dry_run": True,
    }
    assert previewed == [uploads_dir / transform.TRANSFORM_REVIEW_FILENAME]


def test_perspective_crop_uses_background_hint_outside_source() -> None:
    """Fill extrapolated perspective pixels with the assessed background color."""
    source = Image.new("RGB", (100, 100), "white")
    corners = np.asarray(
        [[-20, -20], [80, -20], [80, 80], [-20, 80]],
        dtype=np.float32,
    )
    background = transform.BackgroundHint(
        color_rgb=[12, 34, 56],
        confidence=1,
        uniformity="uniform",
    )

    crop = transform._perspective_crop(source, corners, background=background)

    assert crop is not None
    assert crop.getpixel((0, 0)) == (12, 34, 56)


def test_hough_corner_detection_accepts_flat_line_array(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accept OpenCV builds that return Hough lines with shape N by 4."""
    lines = np.asarray(
        [
            [10, 10, 90, 10],
            [10, 90, 90, 90],
            [10, 10, 10, 90],
            [90, 10, 90, 90],
        ],
        dtype=np.int32,
    )
    monkeypatch.setattr(transform.cv2, "HoughLinesP", lambda *args, **kwargs: lines)

    corners = transform._detect_line_corners(np.zeros((100, 100, 3), dtype=np.uint8))

    assert corners is not None
    np.testing.assert_array_equal(
        corners,
        np.asarray([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float32),
    )


def test_contour_detection_uses_color_when_grayscale_contrast_is_absent() -> None:
    """Detect a colored boundary whose foreground and background have equal luminance."""
    image = np.full((200, 200, 3), (0, 0, 255), dtype=np.uint8)
    image[40:160, 50:150] = (0, 130, 0)
    background = transform.BackgroundHint(
        color_rgb=[255, 0, 0],
        confidence=1,
        uniformity="uniform",
    )

    corners = transform._detect_contour_corners(image, background)

    assert corners is not None
    np.testing.assert_allclose(
        corners,
        np.asarray([[50, 40], [149, 40], [149, 159], [50, 159]], dtype=np.float32),
        atol=2,
    )


def test_interactive_contour_detection_uses_inferred_background(tmp_path: Path) -> None:
    """Pass the measured border background to interactive contour detection."""
    image = np.full((200, 200, 3), (255, 0, 0), dtype=np.uint8)
    image[40:160, 50:150] = (0, 130, 0)
    image_filename = tmp_path / "colored-background.png"
    Image.fromarray(image).save(image_filename)

    _, points, background = review_app.detect_clip_corners(image_filename, "contour")

    assert background == "#ff0000"
    np.testing.assert_allclose(
        points,
        np.asarray([[50, 40], [149, 40], [149, 159], [50, 159]], dtype=np.float32),
        atol=2,
    )


def test_detectors_suppress_fine_textured_background() -> None:
    """Keep dense background texture from obscuring a broad closed boundary."""
    rows, columns = np.indices((240, 240))
    texture = (((rows // 2 + columns // 2) % 2) * 70 + 40).astype(np.uint8)
    image = np.stack(
        [texture, np.roll(texture, 1, axis=0), np.roll(texture, 1, axis=1)],
        axis=2,
    )
    image[50:190, 60:180] = (220, 220, 220)
    background = transform.BackgroundHint(
        color_rgb=[75, 75, 75],
        confidence=0.2,
        uniformity="varied",
    )
    expected = np.asarray(
        [[60, 50], [179, 50], [179, 189], [60, 189]], dtype=np.float32
    )

    for corners in (
        transform._detect_contour_corners(image, background),
        transform._detect_line_corners(image, background),
    ):
        assert corners is not None
        np.testing.assert_allclose(corners, expected, atol=2)


def test_interactive_vlm_adjudicates_cv_guesses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ask the configured VLM to refine normalized contour and Hough guesses."""
    image_filename = tmp_path / "sample.png"
    Image.new("RGB", (100, 100), "red").save(image_filename)
    calls: list[tuple[str | list[str], str, type[BaseModel]]] = []
    providers: list[VisionModelProvider] = []

    class SinglePassClient(MockVisionModelClientAdapter):
        def vision_task(
            self,
            image_base64: str | list[str],
            prompt: str,
            response_format: type[BaseModel],
        ) -> VisionTaskResult:
            calls.append((image_base64, prompt, response_format))
            return VisionTaskResult(
                data=transform.CropVlmDecision(
                    which="contour",
                    adjustments="Inset each edge slightly.",
                    points=[
                        [-0.2, 0.3],
                        [0.95, 0.05],
                        [0.95, 0.95],
                        [0.05, 0.95],
                    ],
                ),
                model=self.model,
                total_tokens=1,
            )

    client = SinglePassClient()
    monkeypatch.setattr(
        review_app,
        "get_vision_model_client_adapter",
        lambda provider: providers.append(provider) or client,
    )

    size, points, background = review_app.detect_clip_corners(
        image_filename,
        "llm",
        provider=VisionModelProvider.QWEN,
        verbose=2,
    )

    assert size == (100, 100)
    np.testing.assert_allclose(
        points,
        [[-19.8, 29.7], [94.05, 4.95], [94.05, 94.05], [4.95, 94.05]],
    )
    assert background == "#ff0000"
    assert providers == [VisionModelProvider.QWEN]
    assert len(calls) == 1
    images, prompt, response_format = calls[0]
    assert isinstance(images, list) and len(images) == 3
    assert "Image 1: original" in prompt
    assert "Image 2: contour guess overlay" in prompt
    assert "Image 3: Hough guess overlay" in prompt
    assert '"contour"' in prompt
    assert '"hough"' in prompt
    assert "0 to 1 is the range" in prompt
    assert "(-0.2, 0.3) is perfectly valid" in prompt
    assert "coordinates [[0, 0], [1, 0], [1, 1], [0, 1]]" in prompt
    assert response_format is transform.CropVlmDecision
    assert capsys.readouterr().out == (
        "VLM selected contour.\nVLM adjustments: Inset each edge slightly.\n"
    )


def test_interactive_rectangle_crop_resizes_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crop axis-aligned bounds and resize through the review tool."""
    image_filename = tmp_path / "sample.png"
    Image.new("RGB", (100, 80), "red").save(image_filename)
    trashed_paths: list[Path] = []

    def fake_send2trash(path: Path) -> None:
        trashed_paths.append(path)
        path.unlink()

    monkeypatch.setattr(review_app, "send2trash", fake_send2trash)

    review_app.apply_clip(
        image_filename,
        review_app.ClipRequest(
            points=[(10, 20), (60, 20), (60, 70), (10, 70)],
            background="#ffffff",
            mode="rectangle",
            output_width=25,
            output_height=30,
            resampling="lanczos",
        ),
    )

    assert trashed_paths == [image_filename]
    with Image.open(image_filename) as cropped:
        assert cropped.size == (25, 30)


def test_embed_image_paths_reuses_cached_vectors_for_unchanged_images(
    tmp_path: Path,
) -> None:
    """Reuse persisted vectors and invalidate only changed image files."""
    first_path = tmp_path / "first.jpg"
    second_path = tmp_path / "second.jpg"
    for path in [first_path, second_path]:
        Image.new("RGB", (4, 4)).save(path)
    cache_filename = tmp_path / "embeddings.npz"
    clip_adapter = FakeClipEmbedder()

    first_vectors = embed_image_paths(
        [first_path, second_path],
        clip_adapter=clip_adapter,
        cache_filename=cache_filename,
        cache_key="test-model",
        verbose=0,
    )
    second_vectors = embed_image_paths(
        [first_path, second_path],
        clip_adapter=clip_adapter,
        cache_filename=cache_filename,
        cache_key="test-model",
        verbose=0,
    )
    first_stat = first_path.stat()
    os.utime(
        first_path,
        ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns + 1_000_000_000),
    )
    embed_image_paths(
        [first_path, second_path],
        clip_adapter=clip_adapter,
        cache_filename=cache_filename,
        cache_key="test-model",
        verbose=0,
    )

    assert cache_filename.is_file()
    assert clip_adapter.batch_sizes == [2, 1]
    assert np.array_equal(first_vectors, second_vectors)


def test_reviewed_cached_images_require_compatible_thresholds(
    tmp_path: Path,
) -> None:
    """Reprocess images when either requested dedupe threshold is lower."""
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (4, 4)).save(image_path)
    path_key = str(image_path.resolve())
    cache_filename = tmp_path / "vectors.npz"
    _save_embedding_cache(
        cache_filename,
        CLIP_MODEL,
        EmbeddingCache(
            entries={
                path_key: (
                    image_path.stat().st_size,
                    image_path.stat().st_mtime_ns,
                    np.ones(3, dtype=np.float64),
                )
            },
            reviewed_thresholds={path_key: (0.99, 0.9)},
        ),
    )

    assert _reviewed_cached_image_paths(
        [image_path],
        cache_filename,
        CLIP_MODEL,
        0.99,
        0.9,
    ) == {image_path}
    assert (
        _reviewed_cached_image_paths(
            [image_path],
            cache_filename,
            CLIP_MODEL,
            0.98,
            0.9,
        )
        == set()
    )
    assert (
        _reviewed_cached_image_paths(
            [image_path],
            cache_filename,
            CLIP_MODEL,
            0.99,
            0.85,
        )
        == set()
    )
    assert _reviewed_cached_image_paths(
        [image_path],
        cache_filename,
        CLIP_MODEL,
        0.995,
        0.95,
    ) == {image_path}


def test_legacy_embedding_cache_uses_default_review_thresholds(
    tmp_path: Path,
) -> None:
    """Treat version-one vector caches as reviewed with default thresholds."""
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (4, 4)).save(image_path)
    path_key = str(image_path.resolve())
    cache_filename = tmp_path / "vectors.npz"
    np.savez_compressed(
        cache_filename,
        version=np.array([1]),
        cache_key=np.array([CLIP_MODEL]),
        paths=np.array([path_key]),
        sizes=np.array([image_path.stat().st_size], dtype=np.int64),
        mtimes_ns=np.array([image_path.stat().st_mtime_ns], dtype=np.int64),
        vectors=np.ones((1, 3), dtype=np.float64),
    )

    cache = _load_embedding_cache(cache_filename, CLIP_MODEL)

    assert cache.reviewed_thresholds == {
        path_key: (
            DEFAULT_AUTOMATIC_THRESHOLD,
            DEFAULT_LLM_THRESHOLD,
        )
    }
    assert cache.needs_upgrade

    _mark_images_deduped(
        [image_path],
        cache_filename,
        CLIP_MODEL,
        DEFAULT_AUTOMATIC_THRESHOLD,
        DEFAULT_LLM_THRESHOLD,
    )

    with np.load(cache_filename, allow_pickle=False) as upgraded_cache:
        assert upgraded_cache["version"][0] == EMBEDDING_CACHE_VERSION


def test_dedupe_new_image_matches_skips_processed_image_pairs(
    tmp_path: Path,
) -> None:
    """Compare new images against each other and processed images only."""
    old_path = tmp_path / "old.jpg"
    first_new_path = tmp_path / "first-new.jpg"
    second_new_path = tmp_path / "second-new.jpg"
    comparison_method = FakeImageComparisonMethod({})

    matches = dedupe_new_image_matches(
        [second_new_path, first_new_path],
        [old_path],
        comparison_method=comparison_method,
        verbose=0,
    )

    assert matches == []
    assert comparison_method.calls == [
        ([first_new_path, second_new_path], None, 32, 0),
        ([first_new_path, second_new_path], [old_path], 32, 0),
    ]


def test_dedupe_images_skips_model_when_all_images_are_processed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid constructing CLIP when every current image was already deduped."""
    image_paths = [tmp_path / "first.jpg", tmp_path / "second.jpg"]
    for path in image_paths:
        Image.new("RGB", (4, 4)).save(path)
    cache_entries = {
        str(path.resolve()): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            np.ones(3, dtype=np.float64),
        )
        for path in image_paths
    }
    _save_embedding_cache(
        tmp_path / DEDUPE_EMBEDDINGS_FILENAME,
        CLIP_MODEL,
        EmbeddingCache(
            entries=cache_entries,
            reviewed_thresholds={
                path: (
                    DEFAULT_AUTOMATIC_THRESHOLD,
                    DEFAULT_LLM_THRESHOLD,
                )
                for path in cache_entries
            },
        ),
    )

    def unexpected_clip_model(**kwargs: object) -> None:
        """Fail if the all-processed path constructs CLIP."""
        raise AssertionError("CLIP should not load for processed images")

    monkeypatch.setattr(dedupe, "ClipImageComparisonMethod", unexpected_clip_model)

    assert dedupe_images(tmp_path, verbose=0) == []


def test_dedupe_filename_glob_limits_pairs_without_marking_reviews(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare only pairs touching a glob match without changing review records."""
    selected_paths = [
        tmp_path / "selected-first.jpg",
        tmp_path / "selected-second.jpg",
    ]
    other_path = tmp_path / "other.jpg"
    image_paths = [*selected_paths, other_path]
    for path in image_paths:
        Image.new("RGB", (4, 4)).save(path)
    cache_entries = {
        str(path.resolve()): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            np.ones(3, dtype=np.float64),
        )
        for path in image_paths
    }
    original_reviews = {path_key: (0.99, 0.9) for path_key in cache_entries}
    cache_filename = tmp_path / DEDUPE_EMBEDDINGS_FILENAME
    _save_embedding_cache(
        cache_filename,
        CLIP_MODEL,
        EmbeddingCache(
            entries=cache_entries,
            reviewed_thresholds=original_reviews,
        ),
    )
    comparison_method = FakeImageComparisonMethod({})
    monkeypatch.setattr(
        dedupe,
        "ClipImageComparisonMethod",
        lambda **kwargs: comparison_method,
    )

    assert (
        dedupe_images(
            tmp_path,
            automatic_threshold=0.98,
            llm_threshold=0.85,
            filename_glob="selected-*.jpg",
            verbose=0,
        )
        == []
    )

    assert comparison_method.calls == [
        (selected_paths, None, 32, 0),
        (selected_paths, [other_path], 32, 0),
    ]
    cache = _load_embedding_cache(cache_filename, CLIP_MODEL)
    assert cache.reviewed_thresholds == original_reviews


def test_dedupe_new_image_matches_creates_one_llm_client_lazily(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create and reuse one vision client only for borderline candidates."""
    image_paths = [tmp_path / f"image-{index}.jpg" for index in range(3)]
    for path in image_paths:
        Image.new("RGB", (4, 4)).save(path)
    comparison_method = FakeImageComparisonMethod(
        {
            ("image-0.jpg", "image-1.jpg"): 0.95,
            ("image-0.jpg", "image-2.jpg"): 0.95,
        }
    )
    created_clients: list[MockSameImageClientAdapter] = []

    def create_client(provider: VisionModelProvider) -> MockSameImageClientAdapter:
        """Create a recorded LLM client."""
        client = MockSameImageClientAdapter("both")
        created_clients.append(client)
        return client

    monkeypatch.setattr(compare, "get_vision_model_client_adapter", create_client)

    matches = dedupe_new_image_matches(
        image_paths,
        [],
        comparison_method=comparison_method,
        verbose=0,
    )

    assert matches == []
    assert len(created_clients) == 1
    assert len(created_clients[0].calls) == 2


@pytest.fixture(autouse=True)
def disable_browser_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent CLI workflow tests from opening browser windows."""
    monkeypatch.setattr(cli, "preview", lambda _: None)


@pytest.fixture
def workflow_workspace(tmp_path: Path) -> dict[str, Path]:
    """Create a full upload workflow workspace."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    for category in CATEGORIES:
        (tmp_path / category).mkdir()
    (tmp_path / "art" / "picasso.png").touch()

    for image_path in (REPO_ROOT / "tests" / "images").iterdir():
        shutil.copy2(image_path, uploads_dir / image_path.name)

    return {
        "root": tmp_path,
        "uploads": uploads_dir,
        "metadata": uploads_dir / "image_metadata.csv",
        "gallery": uploads_dir / "index.html",
    }


def write_test_stackmap(directory: Path) -> StackMap:
    """Install the default test stack map unless a workspace-specific one already exists."""
    stackmap_filename = directory.parent / ".stackmap"
    if not stackmap_filename.exists():
        shutil.copy2(TEST_STACKMAP_TEMPLATE, stackmap_filename)
    return StackMap.load(stackmap_filename)


@pytest.fixture
def run_cli(monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    """Run the CLI and capture stdout."""

    def runner(*args: str) -> str:
        """Run one CLI command."""
        directory = Path(args[1])
        stackmap = write_test_stackmap(directory)
        stdout = StringIO()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "cli.py",
                args[0],
                str(directory),
                "--stackmap",
                str(stackmap.filename),
                *args[2:],
            ],
        )
        with redirect_stdout(stdout):
            cli.main()
        return stdout.getvalue()

    return runner


@pytest.fixture
def run_tag(
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
) -> Callable[..., str]:
    """Run tag with the mock vision adapter."""

    def runner(uploads_dir: Path, *args: str) -> str:
        """Run one tag command."""
        monkeypatch.setattr(
            tagging,
            "get_vision_model_client_adapter",
            lambda provider: MockVisionModelClientAdapter(),
        )
        return run_cli("tag", str(uploads_dir), *args)

    return runner


def test_stackmap_resolves_relative_shelves_and_discovers_parent(
    tmp_path: Path,
) -> None:
    """Resolve shelf paths from the map and find parent configurations."""
    workspace = tmp_path / "library"
    nested_directory = workspace / "work" / "images"
    nested_directory.mkdir(parents=True)
    stackmap_filename = workspace / ".stackmap"
    stackmap_filename.write_text(
        "default: shelves/inbox\n"
        "art: shelves/art # paintings and drawings\n"
        "rejects: shelves/rejects #    MANUAL reserved for manual use\n"
        "thumbs: shelves/thumbs # HIDDEN generated thumbnails\n"
        "lowercase: shelves/lowercase # manual remains ordinary guidance\n",
        encoding="utf-8",
    )

    stackmap = StackMap.load(stackmap_filename)

    assert stackmap.default_directory == workspace / "shelves" / "inbox"
    assert stackmap.categories == ["art", "lowercase"]
    assert stackmap.review_categories == ["art", "rejects", "lowercase"]
    assert stackmap.shelf_flags == {"rejects": "manual", "thumbs": "hidden"}
    assert stackmap.category_descriptions == {
        "art": "paintings and drawings",
        "lowercase": "manual remains ordinary guidance",
    }
    assert stackmap.directory_for("art") == workspace / "shelves" / "art"
    assert stackmap.directory_for("thumbs") == workspace / "shelves" / "thumbs"
    assert find_stackmap(nested_directory) == stackmap_filename


def test_image_tag_response_schema_allows_only_configured_categories() -> None:
    """Constrain vision task categories to the configured shelves."""
    schema = image_tag_response_model(["art", "books"]).model_json_schema()

    assert schema["properties"]["category"]["enum"] == ["art", "books"]


def test_tag_prompt_includes_category_descriptions(
    workflow_workspace: dict[str, Path],
) -> None:
    """Include StackMap category guidance in the model prompt."""
    PROMPTS.clear()
    image_path = workflow_workspace["uploads"] / "ai.jpg"
    Image.new("RGB", (4, 4)).save(image_path)

    tag_image(
        image_path,
        MockVisionModelClientAdapter(),
        categories=["ai", "art"],
        category_descriptions={"ai": "artificial intelligence and machine learning"},
    )

    assert '"ai": artificial intelligence and machine learning' in PROMPTS[-1]
    assert '"art"' in PROMPTS[-1]


def test_cli_directory_alias_uses_stackmap_before_local_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve a configured shelf alias before a same-named local directory."""
    local_directory = tmp_path / "books"
    shelf_directory = tmp_path / "shelves" / "books"
    local_directory.mkdir()
    shelf_directory.mkdir(parents=True)
    stackmap_filename = tmp_path / ".stackmap"
    stackmap_filename.write_text(
        f"default: {local_directory}\n"
        f"books: {shelf_directory} # HIDDEN available only by alias\n",
        encoding="utf-8",
    )
    calls: list[Path] = []

    def fake_dedupe(directory: Path, **kwargs: object) -> list[ImageDuplicateMatch]:
        calls.append(directory)
        return []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "dedupe_images", fake_dedupe)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli.py", "dedupe", "books", "--stackmap", str(stackmap_filename), "-q"],
    )

    cli.main()

    local_fallback_directory = tmp_path / "ghosts"
    local_fallback_directory.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli.py", "dedupe", "ghosts", "--stackmap", str(stackmap_filename), "-q"],
    )

    cli.main()

    assert calls == [shelf_directory, Path("ghosts")]


def test_report_cli_summarizes_images_metadata_and_dedupe_status(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Report image counts, metadata breakdowns, review gaps, and large images."""
    image_paths = [
        tmp_path / "wide.jpg",
        tmp_path / "tall.png",
        tmp_path / "small.jpg",
        tmp_path / "missing.jpg",
    ]
    for path, size in zip(image_paths, [(50, 20), (20, 60), (10, 10), (8, 8)]):
        Image.new("RGB", size).save(path)
    metadata_filename = tmp_path / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "status": "ok",
                    "original_filepath": str(image_paths[0]),
                    "original_filename": "wide.jpg",
                    "width": 50,
                    "height": 20,
                    "category": "art",
                    "genre": "painting",
                    "clean_filename": "wide.jpg",
                    "tags": '["bright", "abstract"]',
                },
                {
                    "status": "ok",
                    "original_filepath": str(image_paths[1]),
                    "original_filename": "tall.png",
                    "width": 20,
                    "height": 60,
                    "category": "art",
                    "genre": "painting",
                    "clean_filename": "clean_tall.png",
                    "tags": '["bright", "portrait"]',
                },
                {
                    "status": "ok",
                    "original_filepath": str(image_paths[2]),
                    "original_filename": "small.jpg",
                    "width": 10,
                    "height": 10,
                    "category": "photo",
                    "genre": "portrait",
                    "clean_filename": "small.jpg",
                    "tags": '["portrait"]',
                },
            ]
        )
    cache_filename = tmp_path / DEDUPE_EMBEDDINGS_FILENAME
    _save_embedding_cache(
        cache_filename,
        CLIP_MODEL,
        EmbeddingCache(
            entries={
                str(path.resolve()): (
                    path.stat().st_size,
                    path.stat().st_mtime_ns,
                    np.ones(3, dtype=np.float64),
                )
                for path in image_paths[:3]
            },
            reviewed_thresholds={
                str(path.resolve()): (
                    DEFAULT_AUTOMATIC_THRESHOLD,
                    DEFAULT_LLM_THRESHOLD,
                )
                for path in image_paths[:3]
            },
        ),
    )

    output = run_cli("report", str(tmp_path), "--large-image-threshold", "1B")

    assert "Number of images: 4" in output
    assert "4 images + 1 double-wide = 5 (10.0%)" in output
    assert (
        "Number of images: 4\n"
        "Number of visible images: 4\n"
        "Number of hidden images: 0\n"
        "4 images + 1 double-wide = 5 (10.0%)\n\n"
        "Extensions:\n    .jpg     3\n    .png     1" in output
    )
    assert "\n\nCategories:\n    art       2\n    photo     1" in output
    assert "\n\nGenres:\n    painting     2\n    portrait     1" in output
    assert "\n\nTags:\n    bright       2\n    portrait     2" in output
    assert (
        "\n\nNumber of images not in metadata: 1\n"
        "Number of images not reviewed for dupes: 1\n"
        "Number of images where the filename does not match the clean filename: 1"
        in output
    )
    assert "Number of images not in metadata: 1\n    missing.jpg" not in output
    assert "tall.png     clean_tall.png" in output
    assert "\n\nLargest Images:\n\n" in output
    assert "Biggest images:" not in output
    for path in image_paths:
        assert path.name in output
    assert [
        output.index("tall.png"),
        output.index("wide.jpg"),
        output.index("small.jpg"),
        output.index("missing.jpg"),
    ] == sorted(
        [
            output.index("tall.png"),
            output.index("wide.jpg"),
            output.index("small.jpg"),
            output.index("missing.jpg"),
        ]
    )

    verbose_output = run_cli(
        "report",
        str(tmp_path),
        "--large-image-threshold",
        "1B",
        "-v",
    )
    assert (
        "Number of images not in metadata: 1\n"
        "    missing.jpg\n"
        "Number of images not reviewed for dupes: 1\n"
        "    missing.jpg"
        in verbose_output
    )


def test_report_opens_each_image_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse one dimension scan for wall and largest-image reporting."""
    image_paths = [tmp_path / "wide.png", tmp_path / "square.png"]
    Image.new("RGB", (20, 10)).save(image_paths[0])
    Image.new("RGB", (10, 10)).save(image_paths[1])
    open_counts = {path: 0 for path in image_paths}
    original_open = wall.Image.open

    def counting_open(path: Path):
        open_counts[path] += 1
        return original_open(path)

    monkeypatch.setattr(wall.Image, "open", counting_open)

    report_images(tmp_path, tmp_path / "image_metadata.csv")

    assert open_counts == {path: 1 for path in image_paths}


def test_report_counts_hidden_images_and_visible_wall_cells(tmp_path: Path) -> None:
    """Report hidden totals while excluding them from wall layout counts."""
    visible_path = tmp_path / "visible.jpg"
    hidden_path = tmp_path / "hidden.jpg"
    Image.new("RGB", (10, 10)).save(visible_path)
    Image.new("RGB", (30, 10)).save(hidden_path)
    metadata_filename = tmp_path / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "status": "ok",
                    "original_filepath": str(visible_path),
                    "original_filename": visible_path.name,
                },
                {
                    "status": "ok",
                    "original_filepath": str(hidden_path),
                    "original_filename": hidden_path.name,
                    "hidden": "True",
                },
            ]
        )

    output = report_images(tmp_path, metadata_filename)

    assert "Number of images: 2" in output
    assert "Number of visible images: 1" in output
    assert "Number of hidden images: 1" in output
    assert "1 images + 0 double-wide = 1 (5.0%)" in output


def test_report_flags_duplicate_metadata_rows_and_size_mismatches(
    tmp_path: Path,
) -> None:
    """Report duplicate rows and metadata dimensions that differ from images."""
    first_path = tmp_path / "first.jpg"
    second_path = tmp_path / "second.jpg"
    Image.new("RGB", (20, 10)).save(first_path)
    Image.new("RGB", (10, 30)).save(second_path)
    metadata_filename = tmp_path / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "timestamp": "2026-01-01T00:00:00",
                    "status": "ok",
                    "original_filepath": first_path,
                    "original_filename": first_path.name,
                    "width": "20",
                    "height": "10",
                    "category": "books",
                    "description": "More complete row.",
                },
                {
                    "timestamp": "2026-02-01T00:00:00",
                    "status": "ok",
                    "original_filepath": first_path,
                    "original_filename": first_path.name,
                    "width": "999",
                    "height": "999",
                    "category": "books",
                },
                {
                    "timestamp": "2026-01-01T00:00:00",
                    "status": "ok",
                    "original_filepath": second_path,
                    "original_filename": second_path.name,
                    "width": "10",
                    "height": "10",
                    "category": "books",
                },
            ]
        )

    output = report_images(tmp_path, metadata_filename, verbose=2)

    assert "Number of duplicate metadata rows: 1" in output
    assert "Number of metadata size mismatches: 1" in output
    assert "first.jpg" in output
    assert "second.jpg     10x10     10x30" in output


def test_report_omits_empty_outstanding_checks_section(tmp_path: Path) -> None:
    """Avoid adding a blank report section when all optional checks are clear."""
    image_path = tmp_path / "complete.jpg"
    Image.new("RGB", (10, 10)).save(image_path)
    ignored_dedupe_path = tmp_path / "complete.gif"
    Image.new("RGB", (10, 10)).save(ignored_dedupe_path)
    metadata_filename = tmp_path / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            {
                "status": "ok",
                "original_filepath": str(path),
                "original_filename": path.name,
                "width": 10,
                "height": 10,
                "category": "art",
                "genre": "painting",
                "clean_filename": path.name,
                "tags": '["bright"]',
            }
            for path in [image_path, ignored_dedupe_path]
        )
    _save_embedding_cache(
        tmp_path / DEDUPE_EMBEDDINGS_FILENAME,
        CLIP_MODEL,
        EmbeddingCache(
            entries={
                str(image_path.resolve()): (
                    image_path.stat().st_size,
                    image_path.stat().st_mtime_ns,
                    np.ones(3, dtype=np.float64),
                )
            },
            reviewed_thresholds={
                str(image_path.resolve()): (
                    DEFAULT_AUTOMATIC_THRESHOLD,
                    DEFAULT_LLM_THRESHOLD,
                )
            },
        ),
    )

    output = report_images(
        tmp_path,
        metadata_filename,
        large_image_threshold=1,
    )

    assert "not in metadata" not in output
    assert "not reviewed for dupes" not in output
    assert "does not match the clean filename" not in output
    assert "\n\n\n" not in output
    assert "Largest Images:\n\n" in output


def test_report_limits_filename_mismatch_examples_to_five(tmp_path: Path) -> None:
    """Keep filename cleanup examples short and consistently aligned."""
    mismatches = [
        (tmp_path / f"current_{index}.jpg", f"clean_{index}.jpg") for index in range(6)
    ]

    lines = _format_filename_mismatches(tmp_path, mismatches)

    assert len(lines) == 5
    assert lines[0] == "current_0.jpg     clean_0.jpg"
    assert "current_5.jpg" not in "\n".join(lines)


def test_report_identifies_an_out_of_date_gallery(tmp_path: Path) -> None:
    """Warn only when the gallery index predates an image."""
    image_path = tmp_path / "new.jpg"
    Image.new("RGB", (10, 10)).save(image_path)
    gallery_path = tmp_path / "index.html"
    gallery_path.write_text("gallery", encoding="utf-8")
    gallery_stat = gallery_path.stat()
    image_mtime_ns = image_path.stat().st_mtime_ns
    os.utime(
        gallery_path,
        ns=(gallery_stat.st_atime_ns, image_mtime_ns - 1),
    )

    stale_output = report_images(tmp_path, tmp_path / "image_metadata.csv")

    assert "index.html is out of date." in stale_output

    os.utime(
        gallery_path,
        ns=(gallery_stat.st_atime_ns, image_mtime_ns + 1),
    )
    current_output = report_images(tmp_path, tmp_path / "image_metadata.csv")

    assert "index.html is out of date." not in current_output


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1 MB", 1_000_000),
        ("1mb", 1_000_000),
        ("1m", 1_000_000),
        ("500k", 500_000),
        ("1,024", 1024),
    ],
)
def test_file_size_arg_accepts_friendly_file_sizes(value: str, expected: int) -> None:
    """Accept common spellings for a report image-size threshold."""
    assert cli.file_size_arg(value) == expected


def test_report_omits_largest_images_below_the_threshold(tmp_path: Path) -> None:
    """Hide the largest-image section when nothing exceeds the threshold."""
    image_path = tmp_path / "small.jpg"
    Image.new("RGB", (10, 10)).save(image_path)

    output = report_images(tmp_path, tmp_path / "image_metadata.csv")

    assert "Largest Images:" not in output


def test_full_cli_workflow_converts_tags_renames_galleries_and_shelves(
    workflow_workspace: dict[str, Path],
    run_cli: Callable[..., str],
    run_tag: Callable[..., str],
) -> None:
    """Exercise the full upload workflow."""
    uploads_dir = workflow_workspace["uploads"]
    metadata_filename = workflow_workspace["metadata"]
    gallery_filename = workflow_workspace["gallery"]
    metadata_backup_filename = metadata_filename.with_suffix(
        f"{metadata_filename.suffix}.bak"
    )

    convert_stdout = run_cli("convert", str(uploads_dir))
    assert (
        convert_stdout.splitlines()[0]
        == f"working in {quote_display_path(uploads_dir)}"
    )
    assert "converting" in convert_stdout
    assert "ai.jpeg" in convert_stdout
    assert "ai.jpg" in convert_stdout
    assert "comics.bmp" in convert_stdout
    assert "comics2.png" in convert_stdout
    assert "converting a.b.webp to a.b.jpg ...success!" in convert_stdout
    assert "removing duplicate a.b.webp to a.b.jpg ...success!" in convert_stdout
    assert "renaming hygge.webp to hygge.bmp ...success!" in convert_stdout
    assert "converting hygge.bmp to hygge.png ...success!" in convert_stdout
    assert "renaming speculative.bmp to speculative.webp ...success!" in convert_stdout
    assert (
        "converting speculative.webp to speculative.jpg ...success!" in convert_stdout
    )
    assert convert_stdout.endswith(".jpg: 8\n.png: 5\n.tiff: 1\n")
    assert sorted(
        path.suffix.lower() for path in uploads_dir.iterdir() if path.is_file()
    ) == [
        ".jpg",
        ".jpg",
        ".jpg",
        ".jpg",
        ".jpg",
        ".jpg",
        ".jpg",
        ".jpg",
        ".png",
        ".png",
        ".png",
        ".png",
        ".png",
        ".tiff",
    ]
    assert (uploads_dir / "a.b.jpg").exists()
    assert not (uploads_dir / "a.b.webp").exists()
    assert (uploads_dir / "ai.jpg").exists()
    assert not (uploads_dir / "ai.jpeg").exists()
    assert (uploads_dir / "comics.png").exists()
    assert (uploads_dir / "comics2.png").exists()
    assert (uploads_dir / "diagrams.png").exists()
    assert (uploads_dir / "hygge.png").exists()
    assert (uploads_dir / "speculative.jpg").exists()
    assert (uploads_dir / "vintage.tiff").exists()
    assert all(
        path.suffix.lower() in WELCOME_EXTENSIONS
        for path in uploads_dir.iterdir()
        if path.is_file()
    )

    tag_stdout = run_tag(uploads_dir, "-q")
    assert tag_stdout == "number of image files to tag: 14\n.............."

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert len(rows) == 14
    assert {row["status"] for row in rows} == {"ok"}
    clean_filenames = {row["original_filename"]: row["clean_filename"] for row in rows}
    assert clean_filenames == TEST_CLEAN_FILENAMES
    metadata_backup_filename.touch()

    rename_stdout = run_cli("rename", str(uploads_dir))
    assert "renaming" in rename_stdout
    assert "success!" in rename_stdout
    assert (uploads_dir / "dotted_photo.jpg").exists()
    assert (uploads_dir / "picasso.png").exists()
    assert (uploads_dir / "robot_portrait.jpg").exists()
    assert (uploads_dir / "library_book.jpg").exists()
    assert (uploads_dir / "library_book2.jpg").exists()
    assert (uploads_dir / "garfield.png").exists()
    assert (uploads_dir / "garfield2.png").exists()
    assert (uploads_dir / "cozy_room.png").exists()
    assert (uploads_dir / "space_station.jpg").exists()
    assert (uploads_dir / "antique_camera.tiff").exists()

    gallery_stdout = run_cli(
        "gallery",
        str(uploads_dir),
        "--output-filename",
        str(gallery_filename),
        "--no-preview",
    )
    assert gallery_stdout == ""
    assert gallery_filename.exists()
    assert "Mock description for books.jpg." in gallery_filename.read_text(
        encoding="utf-8"
    )

    shelve_stdout = run_cli("shelve", str(uploads_dir))
    assert "moving" in shelve_stdout
    assert "success!" in shelve_stdout
    assert (workflow_workspace["root"] / "ai" / "robot_portrait.jpg").exists()
    assert (workflow_workspace["root"] / "art" / "picasso.png").exists()
    assert (workflow_workspace["root"] / "art" / "picasso2.png").exists()
    assert (workflow_workspace["root"] / "books" / "library_book.jpg").exists()
    assert (workflow_workspace["root"] / "books" / "library_book2.jpg").exists()
    assert (workflow_workspace["root"] / "comics" / "garfield.png").exists()
    assert (workflow_workspace["root"] / "comics" / "garfield2.png").exists()
    assert (workflow_workspace["root"] / "hygge" / "cozy_room.png").exists()
    assert (workflow_workspace["root"] / "photography" / "dotted_photo.jpg").exists()
    assert (workflow_workspace["root"] / "speculative" / "space_station.jpg").exists()
    assert (workflow_workspace["root"] / "vintage" / "antique_camera.tiff").exists()
    assert not (uploads_dir / "picasso.png").exists()

    dedupe_review_filename = uploads_dir / DEDUPE_REVIEW_FILENAME
    dedupe_review_filename.write_text("review", encoding="utf-8")
    clean_stdout = run_cli("clean", str(uploads_dir))
    assert f"Removed {metadata_filename}" in clean_stdout
    assert f"Removed {metadata_backup_filename}" in clean_stdout
    assert f"Removed {gallery_filename}" in clean_stdout
    assert f"Removed {dedupe_review_filename}" in clean_stdout
    assert not metadata_filename.exists()
    assert not metadata_backup_filename.exists()
    assert not gallery_filename.exists()
    assert not dedupe_review_filename.exists()


def test_generate_gallery_creates_expected_html(tmp_path: Path) -> None:
    """Render expected gallery HTML from metadata."""
    metadata_filename = tmp_path / "image_metadata.csv"
    gallery_filename = tmp_path / "index.html"
    (tmp_path / "books_books.jpg").touch()
    (tmp_path / "fallback_original.jpg").touch()
    (tmp_path / "hidden.jpg").touch()
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=[*csv_columns, "notes"])
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(tmp_path / "books.jpg"),
                "original_filename": "books.jpg",
                "width": "20",
                "height": "20",
                "category": "books",
                "genre": "mock",
                "filename": "books_books.jpg",
                "clean_filename": "books_books.jpg",
                "filename_already_makes_sense": "False",
                "tags": "books;mock;library",
                "description": "Mock description for books.jpg.",
                "notes": "Keep this one.",
            }
        )
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:22:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(tmp_path / "fallback_original.jpg"),
                "original_filename": "fallback_original.jpg",
                "width": "20",
                "height": "20",
                "category": "books",
                "genre": "mock",
                "filename": "missing_clean.jpg",
                "clean_filename": "missing_clean.jpg",
                "filename_already_makes_sense": "False",
                "tags": "books;mock;fallback",
                "description": "Mock description for fallback_original.jpg.",
                "notes": "",
            }
        )
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:23:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(tmp_path / "missing_original.jpg"),
                "original_filename": "missing_original.jpg",
                "width": "20",
                "height": "20",
                "category": "books",
                "genre": "mock",
                "filename": "missing_clean.jpg",
                "clean_filename": "missing_clean.jpg",
                "filename_already_makes_sense": "False",
                "tags": "books;mock;missing",
                "description": "This missing file should not render.",
                "notes": "",
            }
        )
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:24:57.966360",
                "status": "ok",
                "original_filepath": str(tmp_path / "hidden.jpg"),
                "original_filename": "hidden.jpg",
                "clean_filename": "hidden.jpg",
                "tags": "hidden",
                "description": "This hidden file should not render.",
                "hidden": "True",
            }
        )
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:21:57.966360",
                "status": "error",
                "original_filename": "error.jpg",
                "clean_filename": "error.jpg",
                "description": "This row should not render.",
            }
        )

    generate_gallery(metadata_filename, gallery_filename)

    html = gallery_filename.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert "<title>Image Gallery</title>" in html
    assert "Mock (mock-vision) Image Annotation" in html
    assert 'id="searchInput"' in html
    assert html.count('class="gallery-image row mb-4"') == 2
    assert '<img src="books_books.jpg" alt="Image" class="img-fluid">' in html
    assert '<img src="fallback_original.jpg" alt="Image" class="img-fluid">' in html
    assert "06/15/26 05:20 PM" in html
    assert "<strong>Category:</strong> books" in html
    assert "<strong>Genre:</strong> mock" in html
    assert '<li class="tag-pill">library</li>' in html
    assert '<li class="tag-pill">fallback</li>' in html
    assert "Mock description for books.jpg." in html
    assert "Mock description for fallback_original.jpg." in html
    assert "Keep this one." in html
    assert "This missing file should not render." not in html
    assert "This hidden file should not render." not in html
    assert "This row should not render." not in html

    generate_gallery(
        metadata_filename,
        gallery_filename,
        include_hidden=True,
    )
    html = gallery_filename.read_text(encoding="utf-8")
    assert "This hidden file should not render." in html
    assert html.count('class="gallery-image row mb-4"') == 3

    generate_gallery(
        metadata_filename,
        gallery_filename,
        only_hidden=True,
    )
    html = gallery_filename.read_text(encoding="utf-8")
    assert "This hidden file should not render." in html
    assert "Mock description for books.jpg." not in html
    assert html.count('class="gallery-image row mb-4"') == 1


def test_review_crop_uses_stored_quad_in_perspective_mode(
    tmp_path: Path,
) -> None:
    """Expose a non-full stored quad for crop-editor initialization."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_filename = uploads_dir / "sample.jpg"
    Image.new("RGB", (10, 20), "red").save(image_filename)
    metadata_filename = uploads_dir / "image_metadata.csv"
    quad = [[0.1, 0.2], [0.9, 0.2], [0.8, 0.9], [0.2, 0.9]]
    row = dict.fromkeys([*csv_columns, "quad"], "")
    row.update(
        {
            "status": "ok",
            "original_filepath": str(image_filename),
            "original_filename": image_filename.name,
            "clean_filename": image_filename.name,
            "quad": json.dumps(quad),
        }
    )
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)

    review_app.set_review_metadata(
        metadata_filename,
        write_test_stackmap(uploads_dir),
    )
    response = TestClient(review_app.app).get("/")

    assert response.status_code == 200
    assert f'data-image-quad="{json.dumps(quad)}"' in response.text
    assert "const normalizedQuad = card.dataset.imageQuad;" in response.text
    assert "selectMode(isFullQuad ? 'rectangle' : 'perspective');" in response.text


def test_review_template_inlines_separate_javascript_file() -> None:
    """Keep review JavaScript editable while rendering a self-contained page."""
    review_template = (
        REPO_ROOT / "src" / "image_tagger" / "data" / "review.html"
    ).read_text(encoding="utf-8")
    review_script = REPO_ROOT / "src" / "image_tagger" / "data" / "review.js"

    assert '{% include "review.js" %}' in review_template
    assert review_script.is_file()
    assert "const cropEditor" in review_script.read_text(encoding="utf-8")
    rendered_template = review_app.page_template.render()
    assert "const cropEditor" in rendered_template
    assert 'src="review.js"' not in rendered_template


def test_review_crop_has_one_shot_background_eyedropper() -> None:
    """Provide an eyedropper that samples source-image pixels once."""
    review_template = (
        REPO_ROOT / "src" / "image_tagger" / "data" / "review.html"
    ).read_text(encoding="utf-8")
    review_script = (
        REPO_ROOT / "src" / "image_tagger" / "data" / "review.js"
    ).read_text(encoding="utf-8")

    assert 'id="crop-eyedropper"' in review_template
    assert ".eyedrop-active" in review_template
    assert "eyedropperActive: false" in review_script
    assert "const sampleEyedropperColor" in review_script
    assert "sourceCanvas().classList.toggle('eyedrop-active', active);" in review_script
    assert "if (state.eyedropperActive)" in review_script
    assert "document.addEventListener('pointerdown'" in review_script


def test_review_crop_updates_card_quad_after_apply() -> None:
    """Keep the open review card in sync with persisted crop metadata."""
    review_script = (
        REPO_ROOT / "src" / "image_tagger" / "data" / "review.js"
    ).read_text(encoding="utf-8")

    assert (
        "card.dataset.imageQuad = JSON.stringify([[0, 0], [1, 0], [1, 1], [0, 1]]);"
        in review_script
    )


def test_review_app_updates_one_based_metadata_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Edit one metadata row through the review app."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    (tmp_path / "art").mkdir()
    (tmp_path / "memes").mkdir()
    image_filename = uploads_dir / "sample.jpg"
    Image.new("RGB", (8, 8), "red").save(image_filename)
    Image.new("RGB", (8, 8), "blue").save(uploads_dir / "better_name.jpg")
    metadata_filename = uploads_dir / "image_metadata.csv"

    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(image_filename),
                "original_filename": image_filename.name,
                "width": "8",
                "height": "8",
                "category": "art",
                "genre": "mock",
                "filename": image_filename.name,
                "clean_filename": image_filename.name,
                "filename_already_makes_sense": "True",
                "tags": "art;mock",
                "description": "Original description.",
                REVIEW_ID_COLUMN: "1",
            }
        )

    review_app.set_review_metadata(
        metadata_filename,
        write_test_stackmap(uploads_dir),
    )
    client = TestClient(review_app.app)

    def fail_image_open(*args: object, **kwargs: object) -> None:
        """Reject image reads when review metadata already has dimensions."""
        raise AssertionError("review unexpectedly opened an image")

    with monkeypatch.context() as metadata_only:
        metadata_only.setattr(review_app.Image, "open", fail_image_open)
        response = client.get("/")
    assert response.status_code == 200
    assert "Image Metadata Review" in response.text
    assert image_filename.name in response.text
    assert "Metadata:" not in response.text
    assert "Rows:" not in response.text
    assert "Delete" in response.text
    assert "Crop" in response.text
    assert 'data-crop-row="1"' in response.text
    assert (
        'class="img-fluid crop-trigger" data-crop-row="1" loading="lazy"'
        in response.text
    )
    assert (
        'class="review-actions" role="group" aria-label="Review actions"'
        in response.text
    )
    assert 'hx-post="/row/1/shelve"' in response.text
    assert 'id="crop-modal"' in response.text
    assert 'id="crop-source-canvas"' in response.text
    assert 'id="crop-preview-canvas"' in response.text
    assert 'data-crop-mode="rectangle" aria-pressed="true"' in response.text
    assert 'data-crop-mode="perspective" aria-pressed="false"' in response.text
    assert 'id="rectangle-tools"' in response.text
    assert 'id="crop-output-width"' in response.text
    assert 'id="crop-output-height"' in response.text
    assert 'id="crop-downsampling"' in response.text
    assert 'value="0.8" data-ratio data-label="80%"' in response.text
    assert 'value="0.33333333333" data-ratio data-label="33%"' in response.text
    assert (
        "option.textContent = `${option.dataset.label} - (${width}x${height})`;"
        in response.text
    )
    assert 'id="crop-result-size"' in response.text
    assert "arrowup: [0, -1]" in response.text
    assert "arrowright: [1, 0]" in response.text
    assert 'id="crop-canvas-background"' in response.text
    assert 'aria-label="Canvas background: gray"' in response.text
    assert "const canvasBackgrounds = [" in response.text
    assert "state.canvasBackgroundIndex = 2;" in response.text
    assert "state.mode === 'perspective'" in response.text
    assert 'id="crop-aspect-lock"' not in response.text
    assert 'id="crop-resampling"' not in response.text
    assert 'id="crop-cancel"' in response.text
    assert 'type="color" value="#ffffff"' in response.text
    assert 'data-crop-detector="hough"' in response.text
    assert 'data-crop-detector="contour"' in response.text
    assert 'data-crop-detector="llm" aria-pressed="false">VLM</button>' in response.text
    assert "algorithm === 'contour' || algorithm === 'llm'" in response.text
    assert "'Asking the VLM...'" in response.text
    assert "'Asking the LLM...'" not in response.text
    assert response.text.count('data-crop-detector="full"') == 2
    assert 'data-crop-detector="hough" aria-pressed="false"' in response.text
    assert "clip?algorithm=full" not in response.text
    assert "Rename" not in response.text
    assert '<span class="filename-mismatch">' not in response.text
    assert "Original Filename" in response.text
    assert "art\nmock" in response.text
    assert "One tag per line." in response.text
    assert response.text.count('class="form-control" data-auto-save') == 2
    assert "readonly" in response.text
    assert "No images to review." in response.text
    assert (
        '<p id="empty-review-message" class="alert alert-info" role="status" hidden>'
        in response.text
    )
    assert (
        '<div id="shelve-controls" class="mb-4 d-flex align-items-start" hidden>'
        in response.text
    )
    assert 'data-image-width="8" data-image-height="8"' in response.text
    assert 'data-metadata-width="8" data-metadata-height="8"' in response.text
    assert 'id="review-layout-summary"' in response.text
    assert 'class="review-layout-summary"' in response.text
    assert "Wall layout" not in response.text
    assert "data-layout-total-count" in response.text
    assert "data-layout-hidden-count" in response.text
    assert "data-layout-visible-count" in response.text
    assert "data-layout-double-wide-count" in response.text
    assert "data-layout-cell-count" in response.text
    assert "data-layout-divisibility" in response.text
    assert "const inferReviewWallLayout" in response.text
    assert "updateReviewLayoutSummary();" in response.text
    assert "document.addEventListener('htmx:afterSettle', updateReviewState);" in response.text
    assert "document.addEventListener('htmx:afterSwap', updateReviewState);" not in response.text
    assert (
        '<span class="image-dimensions"><span>8</span>x<span>8</span></span>'
        in response.text
    )
    first_image_src = re.search(r'src="(/images/sample\.jpg\?v=\d+)"', response.text)
    assert first_image_src is not None
    refreshed_response = client.get("/")
    refreshed_image_src = re.search(
        r'src="(/images/sample\.jpg\?v=\d+)"',
        refreshed_response.text,
    )
    assert refreshed_image_src is not None
    assert refreshed_image_src.group(1) != first_image_src.group(1)

    response = client.get("/images/sample.jpg")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store, max-age=0"
    assert response.headers["pragma"] == "no-cache"

    response = client.get("/row/1/clip")
    assert response.status_code == 200
    clip_details = response.json()
    assert clip_details["background"].startswith("#")
    assert {
        key: value for key, value in clip_details.items() if key != "background"
    } == {
        "width": 8,
        "height": 8,
        "points": [[0.0, 0.0], [7.0, 0.0], [7.0, 7.0], [0.0, 7.0]],
    }

    original_image_bytes = image_filename.read_bytes()
    detected_algorithms: list[str] = []
    original_detect_clip_corners = review_app.detect_clip_corners

    def fake_detect_clip_corners(
        image_path: Path,
        algorithm: str = "hough",
        **kwargs: object,
    ) -> tuple[tuple[int, int], list[list[float]], str | None]:
        assert image_path == image_filename
        assert kwargs == {
            "provider": VisionModelProvider.OPENAI,
            "verbose": 1,
        }
        detected_algorithms.append(algorithm)
        return (8, 8), [[1, 1], [6, 1], [6, 6], [1, 6]], None

    monkeypatch.setattr(review_app, "detect_clip_corners", fake_detect_clip_corners)
    response = client.get("/row/1/clip?algorithm=contour")
    assert response.status_code == 200
    assert response.json()["points"] == [[1, 1], [6, 1], [6, 6], [1, 6]]
    assert detected_algorithms == ["contour"]
    assert image_filename.read_bytes() == original_image_bytes
    monkeypatch.setattr(review_app, "detect_clip_corners", original_detect_clip_corners)

    def fail_detection(
        image_path: Path,
        algorithm: str = "hough",
        **kwargs: object,
    ) -> tuple[tuple[int, int], list[list[float]], str | None]:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(review_app, "detect_clip_corners", fail_detection)
    response = client.get("/row/1/clip?algorithm=llm")
    assert response.status_code == 502
    assert response.json() == {"detail": "VLM detection failed: model unavailable"}
    monkeypatch.setattr(review_app, "detect_clip_corners", original_detect_clip_corners)

    trashed_paths: list[Path] = []

    def fake_send2trash(path: Path) -> None:
        trashed_paths.append(path)
        path.unlink()

    monkeypatch.setattr(review_app, "send2trash", fake_send2trash)
    response = client.post(
        "/row/1/clip",
        json={
            "points": [[0, 0], [7, 0], [7, 7], [0, 7]],
            "background": "#123456",
        },
    )
    assert response.status_code == 200
    assert response.json() == {
        "image_src": "/images/sample.jpg",
        "width": 7,
        "height": 7,
    }
    assert trashed_paths == [image_filename]
    assert image_filename.is_file()

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        reader = csv.DictReader(metadata_file)
        cropped_row = next(reader)
    assert reader.fieldnames is not None
    assert "quad" in reader.fieldnames
    assert json.loads(cropped_row["quad"]) == [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert cropped_row["width"] == "7"
    assert cropped_row["height"] == "7"

    response = client.delete("/row/1")
    assert response.status_code == 200
    assert response.text == (
        '<div class="alert alert-secondary delete-item-result" role="status">'
        "Deleted sample.jpg."
        "</div>"
    )
    assert '<form id="row-' not in response.text
    assert not image_filename.exists()

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        deleted_row = next(csv.DictReader(metadata_file))
    assert deleted_row["status"] == "deleted"

    response = client.get("/")
    assert response.status_code == 200
    assert "No images to review." in response.text
    assert (
        '<p id="empty-review-message" class="alert alert-info" role="status" hidden>'
        not in response.text
    )
    assert (
        '<div id="shelve-controls" class="mb-4 d-flex align-items-start" hidden>'
        not in response.text
    )

    Image.new("RGB", (8, 8), "red").save(image_filename)
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(image_filename),
                "original_filename": image_filename.name,
                "width": "8",
                "height": "8",
                "category": "art",
                "genre": "mock",
                "filename": image_filename.name,
                "clean_filename": "better_name.jpg",
                "filename_already_makes_sense": "True",
                "tags": "art;mock",
                "description": "Original description.",
                REVIEW_ID_COLUMN: "1",
            }
        )

    response = client.get("/")
    assert response.status_code == 200
    assert "Shelve" in response.text
    assert "Rename" in response.text
    assert '<span class="filename-mismatch">sample.jpg</span>' in response.text
    assert 'src="/images/sample.jpg?v=' in response.text
    assert 'data-accept-filename="sample.jpg"' in response.text
    assert 'aria-label="Use current filename as clean filename"' in response.text
    assert 'name="clean_filename" class="form-control"' in response.text

    response = client.post(
        "/row/1",
        data={
            "category": "memes",
            "genre": "joke",
            "clean_filename": "better_name.jpg",
            "tags": "meme;mock",
            "description": "Updated description.",
        },
    )
    assert response.status_code == 200
    assert "Saved." in response.text
    assert "memes" in response.text
    assert "better_name2.jpg" in response.text
    assert 'src="/images/better_name2.jpg?v=' in response.text

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        updated_row = next(csv.DictReader(metadata_file))
    assert updated_row["category"] == "memes"
    assert updated_row["genre"] == "joke"
    assert updated_row["clean_filename"] == "better_name2.jpg"
    assert updated_row["tags"] == "meme;mock"
    assert updated_row["description"] == "Updated description."
    assert not image_filename.exists()
    assert (uploads_dir / "better_name2.jpg").exists()

    response = client.post(
        "/row/1",
        data={
            "category": "memes",
            "genre": "joke",
            "clean_filename": "final_name.jpg",
            "tags": "meme;mock",
            "description": "Updated description.",
        },
    )
    assert response.status_code == 200
    assert "final_name.jpg" in response.text

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        updated_row = next(csv.DictReader(metadata_file))
    assert updated_row["clean_filename"] == "final_name.jpg"
    assert not (uploads_dir / "better_name2.jpg").exists()
    assert (uploads_dir / "final_name.jpg").exists()
    assert metadata_filename.with_suffix(".csv.bak").exists()

    def fail_save(*args: object, **kwargs: object) -> None:
        raise OSError("The metadata file is locked.")

    monkeypatch.setattr(review_app, "write_metadata_row", fail_save)
    response = client.post(
        "/row/1",
        data={
            "category": "memes",
            "genre": "joke",
            "clean_filename": "final_name.jpg",
            "tags": "meme;mock",
            "description": "Updated description.",
        },
    )
    assert response.status_code == 500
    assert response.text == "Could not save: The metadata file is locked."

    original_shelve_images = shelve_images
    shelved_review_ids: list[set[str] | None] = []
    shelve_prune_verbosity: list[int | None] = []

    def fake_shelve_images(*args: object, **kwargs: object) -> None:
        shelved_review_ids.append(cast("set[str] | None", kwargs.get("review_ids")))
        shelve_prune_verbosity.append(cast("int | None", kwargs.get("prune_verbose")))
        print("moving uploads/final_name.jpg to memes/final_name.jpg ...success!")

    monkeypatch.setattr(review_app, "shelve_images", fake_shelve_images)
    response = client.post("/row/1/shelve")
    assert response.status_code == 200
    assert response.text == (
        '<div class="alert alert-success shelve-item-result" role="status">'
        "moving uploads/final_name.jpg to memes/final_name.jpg ...success!"
        "</div>"
    )
    assert '<form id="row-' not in response.text
    assert shelved_review_ids == [{"1"}]
    assert shelve_prune_verbosity == [0]
    monkeypatch.setattr(review_app, "shelve_images", original_shelve_images)

    response = client.post("/shelve")
    assert response.status_code == 200
    assert (
        "moving uploads/final_name.jpg to memes/final_name.jpg ...success!"
        in response.text
    )
    assert 'id="review-list" hx-swap-oob="innerHTML"' in response.text
    assert response.text.endswith('hx-swap-oob="innerHTML"></div>')
    assert not (uploads_dir / "final_name.jpg").exists()
    assert (tmp_path / "memes" / "final_name.jpg").exists()


def test_review_app_toggles_legacy_image_hidden_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show legacy rows and persist hidden status from the review card."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_filename = uploads_dir / "sample.jpg"
    Image.new("RGB", (8, 8), "red").save(image_filename)
    metadata_filename = uploads_dir / "image_metadata.csv"
    legacy_columns = [column for column in csv_columns if column != "hidden"]
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=legacy_columns)
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": str(image_filename),
                "original_filename": image_filename.name,
                "clean_filename": image_filename.name,
                REVIEW_ID_COLUMN: "1",
            }
        )

    review_app.set_review_metadata(
        metadata_filename,
        write_test_stackmap(uploads_dir),
    )
    client = TestClient(review_app.app)

    def fail_image_open(*args: object, **kwargs: object) -> None:
        """Reject image reads while rendering legacy metadata."""
        raise AssertionError("review unexpectedly opened an image")

    monkeypatch.setattr(review_app.Image, "open", fail_image_open)

    response = client.get("/")
    assert response.status_code == 200
    assert ">Hide</button>" in response.text
    assert "Hidden</span>" not in response.text
    assert 'class="gallery-image row mb-4 hidden-image"' not in response.text
    assert "background-color: #fff0f2;" in response.text
    assert "outline: 2px solid #c96b78;" in response.text
    assert ".hidden-image img { opacity: 1; }" in response.text
    assert ".hidden-image .form-control { background-color: #fff8f9; }" in response.text

    response = client.post("/row/1/hidden")
    assert response.status_code == 200
    assert ">Show</button>" in response.text
    assert "Hidden</span>" in response.text
    assert 'class="gallery-image row mb-4 hidden-image"' in response.text
    metadata_df = pd.read_csv(metadata_filename, keep_default_na=False)
    assert str(metadata_df.loc[0, "hidden"]) == "True"

    response = client.post("/row/1/hidden")
    assert response.status_code == 200
    assert ">Hide</button>" in response.text
    metadata_df = pd.read_csv(metadata_filename, keep_default_na=False)
    assert str(metadata_df.loc[0, "hidden"]) == "False"


def test_review_app_pins_and_unpins_legacy_image(tmp_path: Path) -> None:
    """Migrate legacy metadata and persist both states of the pin control."""
    image_path = tmp_path / "favorite.jpg"
    Image.new("RGB", (8, 8)).save(image_path)
    metadata_path = tmp_path / "image_metadata.csv"
    pd.DataFrame(
        [
            {
                "status": "ok",
                "original_filepath": str(image_path),
                "original_filename": image_path.name,
                "description": "Keep this description",
                REVIEW_ID_COLUMN: "1",
            }
        ]
    ).to_csv(metadata_path, index=False)
    review_app.ensure_review_metadata(metadata_path, [image_path])
    assert "pinned" in pd.read_csv(metadata_path).columns
    review_app.set_review_metadata(metadata_path, write_test_stackmap(tmp_path))
    client = TestClient(review_app.app)

    assert 'aria-pressed="false"' in client.get("/").text
    response = client.post("/row/1/pinned", data={"description": "Unsaved edit"})
    assert response.status_code == 200
    assert 'aria-pressed="true"' in response.text
    assert 'class="pin-toggle"' in response.text
    assert '<path fill="currentColor"' in response.text
    assert 'transform="rotate(' not in response.text
    assert "<form" not in response.text
    assert 'aria-pressed="true"' in client.get("/").text
    metadata = pd.read_csv(metadata_path, keep_default_na=False)
    assert str(metadata.loc[0, "pinned"]) == "True"
    assert metadata.loc[0, "description"] == "Keep this description"

    response = client.post("/row/1/pinned")
    assert response.status_code == 200
    assert 'aria-pressed="false"' in response.text
    assert 'class="pin-toggle"' in response.text
    assert 'transform="rotate(35 12 12)"' in response.text
    assert '<path fill="none"' in response.text
    assert str(pd.read_csv(metadata_path).loc[0, "pinned"]) == "False"


def test_review_uuid_survives_earlier_row_pruning(tmp_path: Path) -> None:
    """Save the intended stale card after an earlier metadata row is removed."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    first_image = uploads_dir / "first.jpg"
    second_image = uploads_dir / "second.jpg"
    Image.new("RGB", (8, 8), "red").save(first_image)
    Image.new("RGB", (8, 8), "blue").save(second_image)
    metadata_filename = uploads_dir / "image_metadata.csv"
    review_app.ensure_review_metadata(
        metadata_filename,
        review_app.review_directory_images(uploads_dir),
    )
    review_app.set_review_metadata(
        metadata_filename,
        write_test_stackmap(uploads_dir),
    )
    items = review_app.review_items(metadata_filename)
    second_review_id = items[1]["row_id"]
    assert second_review_id != "2"
    metadata_df = pd.read_csv(metadata_filename, keep_default_na=False)
    metadata_df.at[1, "description"] = "Preserve this calculated row."
    metadata_df.to_csv(metadata_filename, index=False)

    first_image.unlink()
    assert prune_metadata_rows(metadata_filename, verbose=0) == 1

    response = TestClient(review_app.app).post(
        f"/row/{second_review_id}",
        data={
            "category": "art",
            "genre": "comedy",
            "clean_filename": "second.jpg",
            "tags": "second-only",
            "description": "Still belongs to the blue image.",
        },
    )

    assert response.status_code == 200
    metadata_df = pd.read_csv(metadata_filename, keep_default_na=False)
    assert len(metadata_df) == 1
    assert metadata_df.at[0, review_app.REVIEW_ID_COLUMN] == second_review_id
    assert metadata_df.at[0, "original_filename"] == "second.jpg"
    assert metadata_df.at[0, "tags"] == "second-only"
    assert metadata_df.at[0, "description"] == "Still belongs to the blue image."


def test_ensure_metadata_review_ids_migrates_once(tmp_path: Path) -> None:
    """Persist UUID7 values immediately and no-op after migration."""
    metadata_filename = tmp_path / "image_metadata.csv"
    legacy_columns = [column for column in csv_columns if column != REVIEW_ID_COLUMN]
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=legacy_columns)
        writer.writeheader()
        writer.writerow({"status": "ok", "original_filename": "first.jpg"})
        writer.writerow({"status": "ok", "original_filename": "second.jpg"})

    assert ensure_metadata_review_ids(metadata_filename)
    migrated_bytes = metadata_filename.read_bytes()
    metadata_df = pd.read_csv(metadata_filename, keep_default_na=False)
    review_ids = metadata_df[REVIEW_ID_COLUMN].tolist()
    assert len(set(review_ids)) == 2
    assert all(uuid.UUID(review_id).version == 7 for review_id in review_ids)

    assert not ensure_metadata_review_ids(metadata_filename)
    assert metadata_filename.read_bytes() == migrated_bytes


def test_review_app_categories_follow_configured_stackmap(
    tmp_path: Path,
) -> None:
    """Render category options only from the active stackmap aliases."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_filename = uploads_dir / "sample.jpg"
    Image.new("RGB", (8, 8), "red").save(image_filename)
    metadata_filename = uploads_dir / "image_metadata.csv"
    metadata_filename.write_text(
        "status,original_filepath,clean_filename,category,genre,tags,description\n"
        f"ok,{image_filename},sample.jpg,legacy,documentary,reference,Sample image.\n",
        encoding="utf-8",
    )
    stackmap = StackMap(
        filename=tmp_path / ".stackmap",
        shelves={
            "default": uploads_dir,
            "field_notes": tmp_path / "field_notes",
            "portraits": tmp_path / "portraits",
            "rejects": tmp_path / "rejects",
            "thumbs": tmp_path / "thumbs",
        },
        shelf_descriptions={},
        shelf_flags={"rejects": "manual", "thumbs": "hidden"},
    )
    review_app.set_review_metadata(metadata_filename, stackmap)

    response = TestClient(review_app.app).get("/")

    assert response.status_code == 200
    assert '<option value="field_notes">field_notes</option>' in response.text
    assert '<option value="portraits">portraits</option>' in response.text
    assert '<option value="rejects">rejects</option>' in response.text
    assert '<option value="thumbs">thumbs</option>' not in response.text
    assert '<option value="photography">photography</option>' not in response.text
    assert '<option value="legacy">legacy</option>' not in response.text


def test_prune_cli_removes_rows_without_existing_images(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Drop metadata rows whose source files are no longer present."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_filename = uploads_dir / "kept.jpg"
    Image.new("RGB", (8, 8), "red").save(image_filename)
    metadata_filename = uploads_dir / "image_metadata.csv"

    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(image_filename),
                "original_filename": "kept.jpg",
                "width": "8",
                "height": "8",
                "category": "art",
                "genre": "mock",
                "filename": "kept.jpg",
                "clean_filename": "kept.jpg",
                "filename_already_makes_sense": "True",
                "tags": "art;mock",
                "description": "Keep me.",
            }
        )
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(uploads_dir / "missing.jpg"),
                "original_filename": "missing.jpg",
                "width": "8",
                "height": "8",
                "category": "art",
                "genre": "mock",
                "filename": "missing.jpg",
                "clean_filename": "missing.jpg",
                "filename_already_makes_sense": "True",
                "tags": "art;mock",
                "description": "Remove me.",
            }
        )
    missing_image_filename = uploads_dir / "missing.jpg"
    cache_entries = {
        str(path.resolve()): (
            path.stat().st_size if path.is_file() else 0,
            path.stat().st_mtime_ns if path.is_file() else 0,
            np.ones(3, dtype=np.float64),
        )
        for path in [image_filename, missing_image_filename]
    }
    cache_filename = uploads_dir / DEDUPE_EMBEDDINGS_FILENAME
    _save_embedding_cache(
        cache_filename,
        CLIP_MODEL,
        EmbeddingCache(
            entries=cache_entries,
            reviewed_thresholds={
                path: (
                    DEFAULT_AUTOMATIC_THRESHOLD,
                    DEFAULT_LLM_THRESHOLD,
                )
                for path in cache_entries
            },
        ),
    )

    output = run_cli("prune", str(uploads_dir))

    assert output == "removed 1 row(s) from image_metadata.csv\n"
    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert [row["original_filename"] for row in rows] == ["kept.jpg"]
    assert "Remove me." not in metadata_filename.read_text(encoding="utf-8")
    cache = _load_embedding_cache(cache_filename, CLIP_MODEL)
    assert set(cache.entries) == {str(image_filename.resolve())}
    assert cache.reviewed_thresholds == {
        str(image_filename.resolve()): (
            DEFAULT_AUTOMATIC_THRESHOLD,
            DEFAULT_LLM_THRESHOLD,
        )
    }


def test_shelve_cli_moves_misplaced_images_from_directory_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
) -> None:
    """Shelve matching categories from any configured alias directory."""
    monkeypatch.chdir(tmp_path)
    stackmap_filename = tmp_path / ".stackmap"
    stackmap_filename.write_text(
        "default: shelves/inbox\nart: shelves/art\nbooks: shelves/books\n",
        encoding="utf-8",
    )
    books_dir = tmp_path / "shelves" / "books"
    art_dir = tmp_path / "shelves" / "art"
    books_dir.mkdir(parents=True)
    art_dir.mkdir(parents=True)
    misplaced = books_dir / "misplaced_art.jpg"
    correct = books_dir / "books.jpg"
    Image.new("RGB", (10, 10), "red").save(misplaced)
    Image.new("RGB", (10, 10), "blue").save(correct)
    metadata_filename = books_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(misplaced),
                "original_filename": misplaced.name,
                "width": "10",
                "height": "10",
                "category": "art",
                "genre": "mock",
                "filename": misplaced.name,
                "clean_filename": misplaced.name,
                "filename_already_makes_sense": "True",
                "tags": "art;mock",
                "description": "Move me.",
            }
        )
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(correct),
                "original_filename": correct.name,
                "width": "10",
                "height": "10",
                "category": "books",
                "genre": "mock",
                "filename": correct.name,
                "clean_filename": correct.name,
                "filename_already_makes_sense": "True",
                "tags": "books;mock",
                "description": "Keep me here.",
            }
        )

    run_cli("shelve", "books")

    assert not misplaced.exists()
    assert (art_dir / misplaced.name).exists()
    assert correct.exists()
    assert (books_dir / "image_metadata.csv").exists()


def test_prune_metadata_rows_removes_empty_metadata_file(
    tmp_path: Path,
) -> None:
    """Delete metadata files after they are fully pruned to empty."""
    metadata_filename = tmp_path / "image_metadata.csv"
    metadata_filename.write_text(
        "timestamp,status,original_filepath,original_filename\n",
        encoding="utf-8",
    )

    assert prune_metadata_rows(metadata_filename, verbose=0) == 0
    assert not metadata_filename.exists()


def test_prune_removes_entirely_uncomputed_existing_rows(tmp_path: Path) -> None:
    """Drop blank review-created rows but retain expensive computed values."""
    metadata_filename = tmp_path / "image_metadata.csv"
    image_paths = [
        tmp_path / "blank.jpg",
        tmp_path / "quad.jpg",
        tmp_path / "nsfw.jpg",
    ]
    for image_path in image_paths:
        Image.new("RGB", (8, 8)).save(image_path)
    fieldnames = [*csv_columns, "quad", "nsfw_score"]
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "status": "ok",
                    "original_filepath": image_paths[0],
                    "original_filename": image_paths[0].name,
                },
                {
                    "status": "ok",
                    "original_filepath": image_paths[1],
                    "original_filename": image_paths[1].name,
                    "quad": "[[0, 0], [1, 0], [1, 1], [0, 1]]",
                },
                {
                    "status": "ok",
                    "original_filepath": image_paths[2],
                    "original_filename": image_paths[2].name,
                    "nsfw_score": "0.25",
                },
            ]
        )

    assert prune_metadata_rows(metadata_filename, verbose=0) == 1

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert [row["original_filename"] for row in rows] == ["quad.jpg", "nsfw.jpg"]


@pytest.mark.parametrize("flag", ["hidden", "pinned"])
def test_prune_preserves_explicit_flags_on_live_images(tmp_path: Path, flag: str) -> None:
    """Keep flag-only rows and merge a duplicate's flag into the best row."""
    metadata_path = tmp_path / "image_metadata.csv"
    pin_only = tmp_path / "pin-only.jpg"
    duplicate = tmp_path / "duplicate.jpg"
    missing = tmp_path / "missing.jpg"
    pin_only.touch()
    duplicate.touch()
    pd.DataFrame(
        [
            {"original_filepath": str(pin_only), flag: "yes"},
            {"original_filepath": str(duplicate), flag: "yes"},
            {
                "original_filepath": str(duplicate),
                "description": "Retain this row",
                "category": "books",
            },
            {"original_filepath": str(missing), flag: "yes"},
        ]
    ).fillna("").to_csv(metadata_path, index=False)

    assert prune_metadata_rows(metadata_path) == 2
    with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert [Path(row["original_filepath"]) for row in rows] == [pin_only, duplicate]
    assert [row[flag] for row in rows] == ["True", "True"]
    assert rows[1]["description"] == "Retain this row"


def test_prune_prefers_complete_then_newer_duplicates_and_fixes_sizes(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Keep the best duplicate row and optionally repair its saved dimensions."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    complete_path = uploads_dir / "complete.jpg"
    newer_path = uploads_dir / "newer.jpg"
    Image.new("RGB", (20, 10)).save(complete_path)
    oriented_image = Image.new("RGB", (10, 30))
    orientation = oriented_image.getexif()
    orientation[274] = 6
    oriented_image.save(newer_path, exif=orientation)
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "timestamp": "2026-01-01T00:00:00",
                    "status": "ok",
                    "original_filepath": complete_path,
                    "original_filename": complete_path.name,
                    "width": "1",
                    "height": "1",
                    "category": "books",
                    "genre": "reference",
                    "description": "More complete row.",
                },
                {
                    "timestamp": "2026-02-01T00:00:00",
                    "status": "ok",
                    "original_filepath": complete_path,
                    "original_filename": complete_path.name,
                    "width": "2",
                    "height": "2",
                    "category": "books",
                },
                {
                    "timestamp": "2026-01-01T00:00:00",
                    "status": "ok",
                    "original_filepath": newer_path,
                    "original_filename": newer_path.name,
                    "width": "3",
                    "height": "3",
                    "category": "books",
                    "description": "Older row.",
                },
                {
                    "timestamp": "2026-02-01T00:00:00",
                    "status": "ok",
                    "original_filepath": newer_path,
                    "original_filename": newer_path.name,
                    "width": "4",
                    "height": "4",
                    "category": "books",
                    "description": "Newer row.",
                },
            ]
        )

    output = run_cli("prune", str(uploads_dir), "--fix-sizes")

    assert output == "removed 2 row(s) from image_metadata.csv\n"
    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert len(rows) == 2
    rows_by_name = {row["original_filename"]: row for row in rows}
    assert rows_by_name[complete_path.name]["description"] == "More complete row."
    assert rows_by_name[complete_path.name]["width"] == "20"
    assert rows_by_name[complete_path.name]["height"] == "10"
    assert rows_by_name[newer_path.name]["description"] == "Newer row."
    assert rows_by_name[newer_path.name]["width"] == "30"
    assert rows_by_name[newer_path.name]["height"] == "10"


def test_review_metadata_cleans_backup_on_keyboard_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure the review server removes its backup when interrupted."""
    metadata_filename = tmp_path / "image_metadata.csv"
    metadata_filename.write_text(
        "timestamp,status,original_filepath,original_filename\n",
        encoding="utf-8",
    )
    backup_filename = metadata_filename.with_suffix(".csv.bak")
    backup_filename.write_text("backup", encoding="utf-8")
    Image.new("RGB", (8, 8), "red").save(tmp_path / "sample.jpg")

    monkeypatch.setattr(review_app.webbrowser, "open", lambda *args, **kwargs: None)

    import uvicorn

    def fake_run(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn, "run", fake_run)

    with pytest.raises(KeyboardInterrupt):
        review_app.review_metadata(
            metadata_filename,
            stackmap=write_test_stackmap(tmp_path),
        )

    assert not backup_filename.exists()


def test_review_cli_exits_if_directory_has_no_images(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Exit with a message instead of opening an empty review app."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()

    output = run_cli("review", str(uploads_dir))

    assert output == f"No images found in {uploads_dir}.\n"
    assert not (uploads_dir / "image_metadata.csv").exists()


def test_review_cli_passes_provider_and_verbose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
) -> None:
    """Pass review VLM configuration into the server."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    Image.new("RGB", (8, 8), "red").save(uploads_dir / "sample.jpg")
    calls: list[dict[str, object]] = []

    def fake_review_metadata(metadata_filename: Path, **kwargs: object) -> None:
        calls.append({"metadata_filename": metadata_filename, **kwargs})

    monkeypatch.setattr(review_app, "review_metadata", fake_review_metadata)

    run_cli(
        "review",
        str(uploads_dir),
        "--provider",
        "qwen",
        "--filename",
        "sample-*.jpg",
        "-v",
    )

    assert calls == [
        {
            "metadata_filename": uploads_dir / "image_metadata.csv",
            "stackmap": write_test_stackmap(uploads_dir),
            "provider": "qwen",
            "verbose": 2,
            "filename_glob": "sample-*.jpg",
            "nsfw_show_threshold": 0.1,
            "nsfw_highlight_threshold": 0.2,
        }
    ]


def test_review_metadata_creates_blank_rows_for_all_directory_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open review without metadata and show every allowed image with blank fields."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    first_image = uploads_dir / "first.jpg"
    oversized_image = uploads_dir / "oversized.jpg"
    second_image = uploads_dir / "second.png"
    ignored_image = uploads_dir / "ignored.webp"
    Image.new("RGB", (8, 8), "red").save(first_image)
    Image.new("RGB", (2001, 3), "yellow").save(oversized_image)
    Image.new("RGB", (9, 7), "blue").save(second_image)
    Image.new("RGB", (6, 6), "green").save(ignored_image)
    metadata_filename = uploads_dir / "image_metadata.csv"
    opened_urls: list[str] = []
    monkeypatch.setattr(review_app.webbrowser, "open", opened_urls.append)

    import uvicorn

    def fake_run(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn, "run", fake_run)

    with pytest.raises(KeyboardInterrupt):
        review_app.review_metadata(
            metadata_filename,
            stackmap=write_test_stackmap(uploads_dir),
        )

    assert len(opened_urls) == 1
    assert opened_urls[0].startswith("http://127.0.0.1:")
    metadata_df = pd.read_csv(metadata_filename, keep_default_na=False)
    assert metadata_df["original_filename"].tolist() == [
        "first.jpg",
        "oversized.jpg",
        "second.png",
    ]
    assert metadata_df["status"].tolist() == ["ok", "ok", "ok"]
    assert metadata_df["category"].tolist() == ["", "", ""]
    assert metadata_df["genre"].tolist() == ["", "", ""]
    assert metadata_df["clean_filename"].tolist() == ["", "", ""]
    assert metadata_df["tags"].tolist() == ["", "", ""]
    assert metadata_df["description"].tolist() == ["", "", ""]
    assert metadata_df["width"].tolist() == [8, 2001, 9]
    assert metadata_df["height"].tolist() == [8, 3, 7]

    response = TestClient(review_app.app).get("/")
    assert response.status_code == 200
    assert "first.jpg" in response.text
    assert "oversized.jpg" in response.text
    assert "second.png" in response.text
    assert "ignored.webp" not in response.text
    assert response.text.count('class="gallery-image row mb-4"') == 3
    assert (
        response.text.count('name="clean_filename" class="form-control" value=""') == 3
    )
    assert response.text.count('<option value="" selected></option>') == 6
    assert (
        '<span class="image-dimensions"><span class="filename-mismatch">2001</span>x<span>3</span></span>'
        in response.text
    )


def test_review_metadata_filters_images_by_filename_glob(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show only existing metadata rows matching the filename glob."""
    Image.new("RGB", (8, 8), "red").save(tmp_path / "book-cover.jpg")
    Image.new("RGB", (8, 8), "blue").save(tmp_path / "poster.jpg")
    metadata_filename = tmp_path / "image_metadata.csv"
    monkeypatch.setattr(review_app.webbrowser, "open", lambda *args, **kwargs: None)

    import uvicorn

    def fake_run(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn, "run", fake_run)

    with pytest.raises(KeyboardInterrupt):
        review_app.review_metadata(
            metadata_filename,
            stackmap=write_test_stackmap(tmp_path),
        )

    metadata_df = pd.read_csv(metadata_filename, keep_default_na=False)
    assert metadata_df["original_filename"].tolist() == ["book-cover.jpg", "poster.jpg"]

    with pytest.raises(KeyboardInterrupt):
        review_app.review_metadata(
            metadata_filename,
            stackmap=write_test_stackmap(tmp_path),
            filename_glob="book-*.jpg",
        )

    response = TestClient(review_app.app).get("/")
    assert "book-cover.jpg" in response.text
    assert "poster.jpg" not in response.text


def test_gallery_cli_defaults_output_to_selected_directory(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Write gallery index beside metadata in the selected directory."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_filename = uploads_dir / "books.jpg"
    Image.new("RGB", (20, 20)).save(image_filename)
    with (uploads_dir / "image_metadata.csv").open(
        "w", newline="", encoding="utf-8"
    ) as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-06-15T17:20:57.966360",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(image_filename),
                "original_filename": image_filename.name,
                "width": "20",
                "height": "20",
                "category": "books",
                "genre": "mock",
                "filename": image_filename.name,
                "clean_filename": image_filename.name,
                "filename_already_makes_sense": "True",
                "tags": "books;mock",
                "description": "Mock description for books.jpg.",
            }
        )

    run_cli("gallery", str(uploads_dir), "--no-preview")

    gallery_filename = uploads_dir / "index.html"
    assert gallery_filename.exists()
    assert "Mock description for books.jpg." in gallery_filename.read_text(
        encoding="utf-8"
    )
    assert not (tmp_path / "index.html").exists()


def test_wall_cli_generates_regular_grid_with_relative_image_paths(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Render a standalone image wall from discovered images."""
    uploads_dir = tmp_path / "books"
    nested_dir = uploads_dir / "nested"
    nested_dir.mkdir(parents=True)
    square_filename = uploads_dir / "square.jpg"
    Image.new("RGB", (100, 100)).save(square_filename)
    Image.new("RGB", (200, 100)).save(nested_dir / "wide.png")
    Image.new("RGB", (500, 100)).save(uploads_dir / "wider.jpg")
    with (uploads_dir / "image_metadata.csv").open(
        "w", newline="", encoding="utf-8"
    ) as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": str(square_filename),
                "original_filename": square_filename.name,
                "width": "100",
                "height": "100",
                "clean_filename": square_filename.name,
                "category": "books",
                "genre": "mock",
                "tags": "library;reference",
                "description": "Mock description for square.jpg.",
            }
        )
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": str(nested_dir / "wide.png"),
                "original_filename": "wide.png",
                "width": "200",
                "height": "100",
                "clean_filename": "wide.png",
                "category": "books",
                "genre": "mock",
                "tags": "",
                "description": "Mock description for wide.png.",
            }
        )
        writer.writerow(
            {
                "status": "error",
                "original_filename": "failed.jpg",
                "width": "",
                "height": "",
            }
        )

    output = run_cli("wall", str(uploads_dir), "--no-preview")

    wall_filename = uploads_dir / "index.html"
    html = wall_filename.read_text(encoding="utf-8")
    assert output == (
        f"wrote {quote_display_path(wall_filename)}\n"
        "3 images + 1 double-wide = 4 (15.0%)\n"
    )
    assert wall_filename.exists()
    assert html.startswith("<!doctype html>")
    assert "<title>Book Wall</title>" in html
    assert "--cell-width: 200px;" in html
    assert "--cell-height: 100px;" in html
    assert "grid-template-columns: repeat(auto-fill" in html
    assert "grid-auto-rows: var(--cell-height);" in html
    assert "grid-auto-rows: calc(var(--cell-height) / 2);" in html
    assert ".wall.single-column .tile {\n            grid-row: span 2;" in html
    assert "grid-row: span 1;" in html
    assert "object-fit: cover;" in html
    assert "object-position: center top;" in html
    assert "max-height: calc(100vh - 2vmin);" in html
    assert 'class="tile double-wide"' in html
    assert 'src="square.jpg"' in html
    assert 'src="nested/wide.png"' in html
    assert 'src="wider.jpg"' in html
    assert set(wall_image_srcs(html)) == {"square.jpg", "nested/wide.png", "wider.jpg"}
    assert 'title="square.jpg (100x100)' in html
    assert "Category: books" in html
    assert "Tags: library, reference" in html
    assert "Mock description for square.jpg." in html
    assert 'title="wider.jpg"' in html
    assert str(uploads_dir) not in html
    assert 'class="hud-toggle"' in html
    assert 'aria-label="Open wall controls"' in html
    assert "hudToggleButton.addEventListener('click'" in html
    assert "hudToggleButton.setAttribute('aria-expanded'" in html
    assert "const startsInSingleColumn" in html
    assert "(max-width: 48rem) and (orientation: portrait)" in html
    assert "setColumnCount(1);" in html
    assert 'class="search-panel"' in html
    assert 'type="range"' in html
    assert 'aria-label="Wall columns"' in html
    assert ".zoom-control {\n            flex: 1;" in html
    assert '.zoom-control input[type="range"] {\n            flex: 1;' in html
    assert "const setCellWidth" in html
    assert "const setColumnCount" in html
    assert "const zoomByColumns" in html
    assert "const resetZoom" in html
    assert "setCellWidth(initialCellWidth)" in html
    assert html.count("wall.classList.toggle('single-column', columnCount === 1);") == 2
    assert "const formatColumnCount" in html
    assert "const maximumColumnCount = 60;" in html
    assert "level < currentColumnCount" in html
    assert "level > currentColumnCount" in html
    assert "window.wallZoomLevels = [];" in html
    assert "style.setProperty('--cell-width'" in html
    assert "style.setProperty('--cell-height'" in html
    assert "const isZoomShortcut" in html
    assert "window.addEventListener('wheel'" in html
    assert "{ passive: false }" in html
    assert "const ASCII_EQUIVALENTS" in html
    assert ".normalize('NFKD')" in html
    assert "terms.every((term) => searchText.includes(term))" in html
    assert "const closeSearch" in html
    assert "const key = event.key.toLowerCase()" in html
    assert "if (key === 'f'" in html
    assert "n: 'name'" in html
    assert "d: 'date'" in html
    assert "r: 'random'" in html
    assert "g: 'grid'" in html
    assert "lightbox.classList.add('is-open')" in html
    assert "lightbox.classList.remove('is-open')" in html
    assert 'class="lightbox-info-button order-button"' in html
    assert "lightboxInfoText.textContent = image.title" in html
    assert "if (key === 'i')" in html
    assert "event.key === 'ArrowLeft'" in html
    assert "event.key === 'ArrowRight'" in html

    quiet_output = run_cli("wall", str(uploads_dir), "--no-preview", "-q")
    assert quiet_output == ""


def test_wall_cli_dry_run_calculates_layout_without_writing(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Report the wall layout without generating its HTML file."""
    uploads_dir = tmp_path / "books"
    uploads_dir.mkdir()
    Image.new("RGB", (100, 100)).save(uploads_dir / "square.jpg")

    output = run_cli("wall", str(uploads_dir), "--no-preview", "--dry-run")

    assert output == "1 images + 0 double-wide = 1 (5.0%)\n"
    assert not (uploads_dir / "index.html").exists()


def test_wall_skips_hidden_images_and_counts_only_visible_cells(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Exclude hidden metadata rows from wall rendering and layout counts."""
    uploads_dir = tmp_path / "books"
    uploads_dir.mkdir()
    visible_path = uploads_dir / "visible.jpg"
    hidden_path = uploads_dir / "hidden.jpg"
    Image.new("RGB", (10, 10)).save(visible_path)
    Image.new("RGB", (30, 10)).save(hidden_path)
    with (uploads_dir / "image_metadata.csv").open(
        "w", newline="", encoding="utf-8"
    ) as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "status": "ok",
                    "original_filepath": str(visible_path),
                    "original_filename": visible_path.name,
                },
                {
                    "status": "ok",
                    "original_filepath": str(hidden_path),
                    "original_filename": hidden_path.name,
                    "hidden": "True",
                },
            ]
        )

    output = run_cli("wall", str(uploads_dir), "--no-preview")
    html = (uploads_dir / "index.html").read_text(encoding="utf-8")

    assert "1 images + 0 double-wide = 1 (5.0%)" in output
    assert 'src="visible.jpg"' in html
    assert 'src="hidden.jpg"' not in html

    run_cli("wall", str(uploads_dir), "--include-hidden", "--no-preview")
    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert 'src="visible.jpg"' in html
    assert 'src="hidden.jpg"' in html

    run_cli("wall", str(uploads_dir), "--only-hidden", "--no-preview")
    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert 'src="visible.jpg"' not in html
    assert 'src="hidden.jpg"' in html


def test_wall_cli_caps_cells_before_ordering_visible_images(
    tmp_path: Path,
    run_cli: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fit wide pins and recent images into an exact visible wall budget."""
    uploads_dir = tmp_path / "books"
    uploads_dir.mkdir()
    for filename in ("new.jpg", "older.jpg", "extra.jpg", "wide.jpg", "hidden.jpg"):
        size = (300, 100) if filename in {"wide.jpg", "hidden.jpg"} else (100, 100)
        Image.new("RGB", size).save(uploads_dir / filename)
    pd.DataFrame(
        [
            {
                "original_filepath": str(uploads_dir / "wide-original.jpg"),
                "clean_filename": "wide.jpg",
                "pinned": "yes",
            },
            {
                "original_filepath": str(uploads_dir / "hidden.jpg"),
                "pinned": "true",
                "hidden": "1",
            },
        ]
    ).fillna("").to_csv(uploads_dir / "image_metadata.csv", index=False)
    monkeypatch.setattr(wall, "wall_added_time", lambda path: int(path.name == "new.jpg"))

    output = run_cli(
        "wall", str(uploads_dir), "--no-preview", "--order=name",
        "--max-cells=4", "--keep-recent=1",
    )
    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert "3 images + 1 double-wide = 4" in output
    assert 'src="hidden.jpg"' not in html
    assert html.index('src="new.jpg"') < html.index('src="wide.jpg"')
    assert ('src="older.jpg"' in html) != ('src="extra.jpg"' in html)


def test_wall_cli_uses_exif_orientation_and_reweighted_cell_aspect_ratio(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Render camera images using their display orientation and tile span."""
    uploads_dir = tmp_path / "camera"
    uploads_dir.mkdir()
    for index in range(3):
        portrait = Image.new("RGB", (400, 300))
        exif = portrait.getexif()
        exif[274] = 6
        portrait.save(uploads_dir / f"portrait-{index}.jpg", exif=exif)
    Image.new("RGB", (400, 300)).save(uploads_dir / "landscape.jpg")

    run_cli("wall", str(uploads_dir), "--no-preview")

    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert "--cell-height: 267px;" in html
    assert html.count('class="tile double-wide"') == 1


def test_wall_cli_allows_configuring_double_wide_threshold(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Use the requested threshold when assigning double-wide wall tiles."""
    uploads_dir = tmp_path / "threshold"
    uploads_dir.mkdir()
    Image.new("RGB", (100, 100)).save(uploads_dir / "square.jpg")
    Image.new("RGB", (200, 100)).save(uploads_dir / "wide.jpg")

    run_cli(
        "wall",
        str(uploads_dir),
        "--double-wide-threshold",
        "1.2",
        "--no-preview",
    )

    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert html.count('class="tile double-wide"') == 1


def test_wall_cli_can_limit_zoom_to_1260_divisors(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Embed the requested divisor-only wall zoom levels when enabled."""
    uploads_dir = tmp_path / "books"
    uploads_dir.mkdir()
    Image.new("RGB", (100, 100)).save(uploads_dir / "cover.jpg")

    run_cli("wall", str(uploads_dir), "--divisible-zoom", "--no-preview")

    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert "window.wallZoomLevels = [" in html


def test_infer_wall_layout_reweights_double_wide_images() -> None:
    """Re-estimate the base cell ratio after assigning double-wide tiles."""
    aspect_ratios = {
        Path("narrow.jpg"): 0.9,
        Path("square.jpg"): 1.0,
        Path("base.jpg"): 1.2,
        Path("wide.jpg"): 2.1,
        Path("wider.jpg"): 2.2,
    }

    cell_aspect_ratio, double_wide_paths = infer_wall_layout(aspect_ratios)

    assert cell_aspect_ratio == pytest.approx(1.05)
    assert double_wide_paths == {Path("wide.jpg"), Path("wider.jpg")}


def test_wall_cli_title_can_be_overridden(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Use an explicit HTML title when provided."""
    uploads_dir = tmp_path / "books"
    uploads_dir.mkdir()
    Image.new("RGB", (100, 100)).save(uploads_dir / "square.jpg")

    run_cli("wall", str(uploads_dir), "--title", "Library Shelf", "--no-preview")

    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert "<title>Library Shelf</title>" in html


def test_wall_cli_orders_images_by_date_newest_first(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Render the image wall with newest images first."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    older_filename = uploads_dir / "z-older.jpg"
    newer_filename = uploads_dir / "a-newer.jpg"
    Image.new("RGB", (100, 100)).save(older_filename)
    Image.new("RGB", (100, 100)).save(newer_filename)
    os.utime(older_filename, (100, 100))
    os.utime(newer_filename, (200, 200))

    run_cli("wall", str(uploads_dir), "--order", "date", "--no-preview")

    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert html.index('src="a-newer.jpg"') < html.index('src="z-older.jpg"')


def test_wall_cli_embeds_cached_similarity_data_and_order_controls(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Expose cached CLIP similarity and metadata to wall controls."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_paths = [uploads_dir / f"image-{index}.jpg" for index in range(4)]
    for index, image_path in enumerate(image_paths):
        Image.new("RGB", (100, 100), color=(index, index, index)).save(image_path)
        os.utime(image_path, (100 + index, 100 + index))

    entries = {}
    vectors = np.eye(3, dtype=float)
    for image_path, vector in zip(image_paths[:3], vectors, strict=True):
        stat = image_path.stat()
        entries[str(image_path.resolve())] = (stat.st_size, stat.st_mtime_ns, vector)
    _save_embedding_cache(
        uploads_dir / DEDUPE_EMBEDDINGS_FILENAME,
        CLIP_MODEL,
        EmbeddingCache(entries=entries, reviewed_thresholds={}),
    )

    run_cli("wall", str(uploads_dir), "--order", "name", "--no-preview")

    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    similarity_match = re.search(r"window\.wallSimilarity = (\[.*?\]);", html)
    assert similarity_match is not None
    assert json.loads(similarity_match.group(1)) == np.eye(3).tolist()
    assert html.count('class="order-button') == 4
    assert 'data-filename="image-0.jpg"' in html
    assert 'data-mtime-ns="100000000000"' in html
    assert 'data-similarity-index="0"' in html
    assert 'data-similarity-index=""' in html


def test_clip_grid_wall_order_budgets_double_wide_and_empty_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use two slots for wide images and remove padded grid entries."""
    filepaths = [
        tmp_path / "alpha.jpg",
        tmp_path / "bravo.jpg",
        tmp_path / "charlie.jpg",
        tmp_path / "delta.jpg",
    ]
    captured_vectors: list[np.ndarray] = []

    def fake_embed_image_paths(paths: list[Path], **_: object) -> np.ndarray:
        return np.arange(len(paths) * 3, dtype=float).reshape(len(paths), 3) + 1

    def fake_arrange_clip_grid(
        vectors: np.ndarray,
        *,
        rows: int,
        cols: int,
        perplexity: float,
    ) -> np.ndarray:
        captured_vectors.append(vectors)
        assert (rows, cols, perplexity) == (2, 3, 5.0)
        return np.array([[5, 4, 3], [2, 1, 0]])

    monkeypatch.setattr("image_tagger.wall.embed_image_paths", fake_embed_image_paths)
    monkeypatch.setattr("image_tagger.wall.arrange_clip_grid", fake_arrange_clip_grid)

    ordered = clip_grid_wall_order(
        filepaths,
        {filepaths[1]},
        tmp_path,
        assume_columns=3,
    )

    assert captured_vectors[0].shape == (6, 3)
    assert ordered == [filepaths[0], filepaths[3], filepaths[2], filepaths[1]]


def test_wall_cli_orders_images_by_clip_grid(
    tmp_path: Path,
    run_cli: Callable[..., str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route the grid order mode through CLIP wall ordering."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    for filename in ["alpha.jpg", "bravo.jpg", "charlie.jpg"]:
        Image.new("RGB", (100, 100)).save(uploads_dir / filename)

    def reverse_grid_order(
        filepaths: list[Path],
        double_wide_paths: set[Path],
        directory: Path,
        assume_columns: int,
        verbose: int,
    ) -> list[Path]:
        assert not double_wide_paths
        assert directory == uploads_dir
        assert assume_columns == 2
        assert verbose == 1
        return list(reversed(filepaths))

    monkeypatch.setattr(
        "image_tagger.wall.clip_grid_wall_order",
        reverse_grid_order,
    )

    run_cli(
        "wall",
        str(uploads_dir),
        "--order",
        "grid",
        "--assume-columns",
        "2",
        "--no-preview",
    )

    html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    assert wall_image_srcs(html) == ["charlie.jpg", "bravo.jpg", "alpha.jpg"]


def test_wall_cli_random_order_accepts_seed(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Render deterministic random wall ordering from a seed."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    for filename in ["alpha.jpg", "bravo.jpg", "charlie.jpg", "delta.jpg"]:
        Image.new("RGB", (100, 100)).save(uploads_dir / filename)

    run_cli(
        "wall", str(uploads_dir), "--order", "random", "--seed", "1", "--no-preview"
    )
    first_html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    run_cli(
        "wall", str(uploads_dir), "--order", "random", "--seed", "1", "--no-preview"
    )
    repeated_html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    run_cli(
        "wall", str(uploads_dir), "--order", "random", "--seed", "2", "--no-preview"
    )
    different_html = (uploads_dir / "index.html").read_text(encoding="utf-8")

    assert first_html == repeated_html
    assert first_html != different_html


def test_wall_cli_random_order_defaults_to_seed(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Use seed for random wall ordering when no seed is provided."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    for filename in ["alpha.jpg", "bravo.jpg", "charlie.jpg", "delta.jpg"]:
        Image.new("RGB", (100, 100)).save(uploads_dir / filename)

    run_cli("wall", str(uploads_dir), "--no-preview")
    default_seed_html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    run_cli(
        "wall", str(uploads_dir), "--order", "random", "--seed", "42", "--no-preview"
    )
    explicit_seed_html = (uploads_dir / "index.html").read_text(encoding="utf-8")

    assert default_seed_html == explicit_seed_html


def test_wall_cli_seeded_random_order_preserves_existing_relative_order(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Keep seeded random order stable when new images are added."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    original_filenames = ["alpha.jpg", "bravo.jpg", "charlie.jpg", "delta.jpg"]
    for filename in original_filenames:
        Image.new("RGB", (100, 100)).save(uploads_dir / filename)

    run_cli(
        "wall", str(uploads_dir), "--order", "random", "--seed", "42", "--no-preview"
    )
    first_html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    original_order = wall_image_srcs(first_html)

    Image.new("RGB", (100, 100)).save(uploads_dir / "echo.jpg")
    run_cli(
        "wall", str(uploads_dir), "--order", "random", "--seed", "42", "--no-preview"
    )
    expanded_html = (uploads_dir / "index.html").read_text(encoding="utf-8")
    expanded_original_order = [
        src for src in wall_image_srcs(expanded_html) if src in original_filenames
    ]

    assert expanded_original_order == original_order
    assert "echo.jpg" in wall_image_srcs(expanded_html)


def test_paths_with_mtime_accepts_iterators(tmp_path: Path) -> None:
    """Pair iterable file paths with modification times."""
    first_filename = tmp_path / "first.jpg"
    second_filename = tmp_path / "second.jpg"
    first_filename.touch()
    second_filename.touch()
    os.utime(first_filename, (300, 300))
    os.utime(second_filename, (400, 400))

    pairs = paths_with_mtime(iter([first_filename, second_filename]))

    assert pairs == [(300, first_filename), (400, second_filename)]


def test_find_images_recurses_into_subdirectories(tmp_path: Path) -> None:
    """Find supported image files below nested directories."""
    root_image = tmp_path / "root.jpg"
    nested_dir = tmp_path / "art" / "paintings"
    nested_dir.mkdir(parents=True)
    nested_image = nested_dir / "nested.png"
    ignored_text = nested_dir / "notes.txt"

    root_image.touch()
    nested_image.touch()
    ignored_text.touch()

    assert find_images(tmp_path) == [root_image, nested_image]


def test_make_unique_returns_original_when_available(
    tmp_path: Path,
) -> None:
    """Return unchanged paths when no collision exists."""
    path = tmp_path / "image.jpg"

    assert make_unique(path) == str(path)


@pytest.mark.parametrize(
    ("filename", "existing_filenames", "expected_filename"),
    [
        ("image.jpg", ["image.jpg"], "image2.jpg"),
        ("image.jpg", ["image.jpg", "image2.jpg"], "image3.jpg"),
        ("image1.jpg", ["image1.jpg"], "image1_2.jpg"),
        ("image1.jpg", ["image1.jpg", "image1_2.jpg"], "image1_3.jpg"),
    ],
)
def test_make_unique_uses_suffixes_two_through_nine(
    tmp_path: Path,
    filename: str,
    existing_filenames: list[str],
    expected_filename: str,
) -> None:
    """Append suffixes for filename collisions."""
    for existing_filename in existing_filenames:
        (tmp_path / existing_filename).touch()

    assert make_unique(tmp_path / filename) == str(tmp_path / expected_filename)


def test_make_unique_raises_after_suffix_nine(
    tmp_path: Path,
) -> None:
    """Raise when all supported suffixes are taken."""
    (tmp_path / "image.jpg").touch()
    for suffix in range(2, 10):
        (tmp_path / f"image{suffix}.jpg").touch()

    with pytest.raises(FileExistsError):
        make_unique(tmp_path / "image.jpg")


def test_display_path_uses_absolute_path_outside_relative_root(tmp_path: Path) -> None:
    """Display configured shelves outside the workspace without failing."""
    workspace = tmp_path / "workspace"
    shelf = tmp_path / "shelf" / "image.jpg"
    workspace.mkdir()
    shelf.parent.mkdir()

    assert display_path(shelf, verbose=1, relative_to=workspace) == str(shelf)


def test_rename_verbosity_one_prints_working_folder_and_relative_quoted_paths(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Show relative rename paths at default verbosity."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    source = uploads_dir / "image 234.jpg"
    source.touch()
    image_without_clean_filename = uploads_dir / "untagged.jpg"
    image_without_clean_filename.touch()
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": str(source),
                "original_filename": source.name,
                "clean_filename": "handwritten_note.jpg",
            }
        )
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": str(image_without_clean_filename),
                "original_filename": image_without_clean_filename.name,
                "clean_filename": "",
            }
        )

    output = run_cli("rename", str(uploads_dir))

    assert output.splitlines()[0] == f"working in {quote_display_path(uploads_dir)}"
    assert 'renaming "image 234.jpg" to handwritten_note.jpg ...success!' in output
    assert image_without_clean_filename.exists()


def test_shelve_verbosity_one_prints_parent_folder_and_relative_quoted_paths(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Show parent-relative shelve paths at default verbosity."""
    uploads_dir = tmp_path / "uploads"
    diagrams_dir = tmp_path / "diagrams"
    uploads_dir.mkdir()
    diagrams_dir.mkdir()
    source = uploads_dir / "handwritten_note.jpg"
    source.touch()
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "category": "diagrams",
                "original_filepath": str(source),
                "original_filename": source.name,
                "clean_filename": source.name,
            }
        )

    output = run_cli("shelve", str(uploads_dir))

    assert output.splitlines()[0] == f"working in {quote_display_path(tmp_path)}"
    assert (
        "moving uploads/handwritten_note.jpg to diagrams/handwritten_note.jpg ...success!"
        in output
    )


def test_shelve_verbosity_one_handles_shelves_outside_stackmap_directory(
    tmp_path: Path,
) -> None:
    """Move between independently located configured shelves."""
    config_directory = tmp_path / "project"
    uploads_dir = tmp_path / "uploads"
    diagrams_dir = tmp_path / "diagrams"
    config_directory.mkdir()
    uploads_dir.mkdir()
    diagrams_dir.mkdir()
    stackmap_filename = config_directory / ".stackmap"
    stackmap_filename.write_text(
        f"default: {uploads_dir}\ndiagrams: {diagrams_dir}\n",
        encoding="utf-8",
    )
    source = uploads_dir / "handwritten_note.jpg"
    source.touch()
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "category": "diagrams",
                "original_filepath": str(source),
                "original_filename": source.name,
                "clean_filename": source.name,
            }
        )

    stdout = StringIO()
    with redirect_stdout(stdout):
        shelve_images(metadata_filename, stackmap=StackMap.load(stackmap_filename))

    assert (
        f"moving {source} to {diagrams_dir / source.name} ...success!"
        in stdout.getvalue()
    )
    assert (diagrams_dir / source.name).is_file()


@pytest.mark.parametrize("legacy_metadata_exists", [True, False])
def test_shelve_appends_metadata_to_target_directory_after_unique_filename(
    tmp_path: Path,
    run_cli: Callable[..., str],
    legacy_metadata_exists: bool,
) -> None:
    """Copy shelved metadata to target metadata with the final filename."""
    uploads_dir = tmp_path / "uploads"
    books_dir = tmp_path / "books"
    uploads_dir.mkdir()
    books_dir.mkdir()
    source = uploads_dir / "library_book.jpg"
    source.touch()
    (books_dir / "library_book.jpg").touch()

    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-06-26T12:00:00",
                "status": "ok",
                "total_tokens": "42",
                "provider_name": "Mock",
                "model": "mock-vision",
                "original_filepath": str(source),
                "original_filename": source.name,
                "width": "100",
                "height": "100",
                "category": "books",
                "genre": "mock",
                "filename": source.name,
                "clean_filename": source.name,
                "filename_already_makes_sense": "True",
                "tags": "books;mock",
                "description": "Mock description.",
                "hidden": "True",
                "pinned": "True",
            }
        )

    target_metadata_filename = books_dir / "image_metadata.csv"
    if legacy_metadata_exists:
        with target_metadata_filename.open(
            "w", newline="", encoding="utf-8"
        ) as metadata_file:
            legacy_columns = [
                column for column in csv_columns if column not in {"hidden", "pinned"}
            ]
            writer = csv.DictWriter(metadata_file, fieldnames=legacy_columns)
            writer.writeheader()
            writer.writerow(
                {
                    "status": "ok",
                    "original_filepath": str(books_dir / "library_book.jpg"),
                    "original_filename": "library_book.jpg",
                    "clean_filename": "library_book.jpg",
                }
            )

    run_cli("shelve", str(uploads_dir))

    assert (books_dir / "library_book2.jpg").exists()
    with target_metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert len(rows) == (2 if legacy_metadata_exists else 1)
    appended_row = rows[-1]
    assert appended_row["original_filepath"] == str(books_dir / "library_book2.jpg")
    assert appended_row["original_filename"] == "library_book2.jpg"
    assert appended_row["clean_filename"] == "library_book2.jpg"
    assert appended_row["description"] == "Mock description."
    assert appended_row["hidden"] == "True"
    assert appended_row["pinned"] == "True"


def test_shelve_merges_pin_from_duplicate_source_into_existing_destination_row(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Preserve the pin even if the moved row and destination row are unpinned."""
    uploads_dir = tmp_path / "uploads"
    books_dir = tmp_path / "books"
    uploads_dir.mkdir()
    books_dir.mkdir()
    source = uploads_dir / "favorite.jpg"
    target = books_dir / source.name
    source.touch()
    moving_row = {
        "status": "ok",
        "original_filepath": str(source),
        "original_filename": source.name,
        "clean_filename": source.name,
        "category": "books",
    }
    pd.DataFrame([moving_row, {**moving_row, "pinned": True}]).fillna("").to_csv(
        uploads_dir / "image_metadata.csv", index=False,
    )
    target_metadata = books_dir / "image_metadata.csv"
    pd.DataFrame(
        [{**moving_row, "original_filepath": str(target), "description": "Keep me"}]
    ).to_csv(target_metadata, index=False)

    run_cli("shelve", str(uploads_dir))

    assert target.is_file()
    with target_metadata.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert len(rows) == 1
    assert rows[0]["pinned"] == "True"
    assert rows[0]["description"] == "Keep me"


def test_rename_verbosity_two_prints_full_quoted_paths(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Show full rename paths at higher verbosity."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    source = uploads_dir / "My Mother's Photo.jpg"
    source.touch()
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": str(source),
                "original_filename": source.name,
                "clean_filename": "family_photo.jpg",
            }
        )

    output = run_cli("rename", str(uploads_dir), "-v")

    assert output.startswith(
        f"renaming {quote_display_path(source)} to {quote_display_path(uploads_dir / 'family_photo.jpg')} ...success!"
    )


def test_convert_verbosity_one_prints_working_folder_and_relative_paths(
    tmp_path: Path,
    run_cli: Callable[..., str],
    workflow_workspace: dict[str, Path],
) -> None:
    """Show relative convert paths at default verbosity."""
    uploads_dir = tmp_path / "convert_uploads"
    shutil.copytree(workflow_workspace["uploads"], uploads_dir)

    output = run_cli("convert", str(uploads_dir))

    assert output.splitlines()[0] == f"working in {quote_display_path(uploads_dir)}"
    assert "converting comics.bmp to comics.png ...success!" in output
    assert "renaming ai.jpeg to ai.jpg ...success!" in output
    assert str(uploads_dir) not in output.splitlines()[1]


def test_convert_verbosity_two_prints_full_quoted_paths(
    tmp_path: Path,
    run_cli: Callable[..., str],
    workflow_workspace: dict[str, Path],
) -> None:
    """Show full convert paths at higher verbosity."""
    uploads_dir = tmp_path / "convert uploads"
    shutil.copytree(workflow_workspace["uploads"], uploads_dir)
    source = uploads_dir / "a.b.webp"
    target = uploads_dir / "a.b.jpg"

    output = run_cli("convert", str(uploads_dir), "-v")

    assert output.startswith(
        f"converting {quote_display_path(source)} to {quote_display_path(target)} ...success!"
    )


def test_convert_fixes_mismatched_image_formats(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Fix mismatched extensions before converting images."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    shutil.copy2(
        REPO_ROOT / "tests" / "images" / "hygge.webp", uploads_dir / "hygge.webp"
    )
    shutil.copy2(
        REPO_ROOT / "tests" / "images" / "speculative.bmp",
        uploads_dir / "speculative.bmp",
    )

    output = run_cli("convert", str(uploads_dir))

    assert "renaming hygge.webp to hygge.bmp ...success!" in output
    assert "converting hygge.bmp to hygge.png ...success!" in output
    assert "renaming speculative.bmp to speculative.webp ...success!" in output
    assert "converting speculative.webp to speculative.jpg ...success!" in output
    assert (uploads_dir / "hygge.png").exists()
    assert (uploads_dir / "speculative.jpg").exists()


def test_convert_updates_existing_metadata_filenames(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Synchronize metadata when conversion changes an existing image file."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    source = uploads_dir / "comics.bmp"
    shutil.copy2(REPO_ROOT / "tests" / "images" / "comics.bmp", source)
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(
            metadata_file,
            fieldnames=[
                "status",
                "original_filepath",
                "original_filename",
                "clean_filename",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": str(source),
                "original_filename": source.name,
                "clean_filename": "garfield.bmp",
            }
        )

    run_cli("convert", str(uploads_dir))

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        row = next(csv.DictReader(metadata_file))
    assert row["original_filepath"] == str(uploads_dir / "comics.png")
    assert row["original_filename"] == "comics.png"
    assert row["clean_filename"] == "garfield.png"


def test_convert_allows_welcome_extensions_override(
    tmp_path: Path,
    run_cli: Callable[..., str],
) -> None:
    """Convert to the custom welcome extension."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    shutil.copy2(
        REPO_ROOT / "tests" / "images" / "a.b.webp", uploads_dir / "image.webp"
    )
    shutil.copy2(
        REPO_ROOT / "tests" / "images" / "comics.bmp", uploads_dir / "other.bmp"
    )

    output = run_cli(
        "convert",
        str(uploads_dir),
        "-w",
        "jpg",
    )

    assert "converting image.webp to image.jpg ...success!" in output
    assert "converting other.bmp to other.jpg ...success!" in output
    assert (uploads_dir / "image.jpg").exists()
    assert (uploads_dir / "other.jpg").exists()


@pytest.mark.parametrize(
    ("verbosity_args", "expected"),
    [
        (("-q",), "number of image files to tag: 14\n.............."),
        ((), "books.jpg -> library_book.jpg"),
        (("-v",), "'original_filename': 'books.jpg'"),
    ],
)
def test_tag_verbosity_zero_one_and_two(
    tmp_path: Path,
    run_cli: Callable[..., str],
    run_tag: Callable[..., str],
    workflow_workspace: dict[str, Path],
    verbosity_args: tuple[str, ...],
    expected: str,
) -> None:
    """Respect tag verbosity levels."""
    uploads_dir = tmp_path / "verbosity_uploads"
    shutil.copytree(workflow_workspace["uploads"], uploads_dir)
    run_cli("convert", str(uploads_dir))

    output = run_tag(uploads_dir, *verbosity_args)

    assert expected in output


def test_tag_repairs_incomplete_row_without_wiping_expensive_fields(
    tmp_path: Path,
    run_tag: Callable[..., str],
) -> None:
    """Retag an incomplete row in place while preserving other calculations."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_path = uploads_dir / "ai.jpg"
    Image.new("RGB", (10, 20), "white").save(image_path)
    metadata_filename = uploads_dir / "image_metadata.csv"
    fieldnames = [*csv_columns, "quad", "nsfw_score", "custom"]
    review_id = str(uuid.uuid7())
    saved_quad = "[[0, 0], [1, 0], [1, 1], [0, 1]]"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "status": "ok",
                "original_filepath": image_path,
                "original_filename": image_path.name,
                REVIEW_ID_COLUMN: review_id,
                "hidden": "True",
                "quad": saved_quad,
                "nsfw_score": "0.75",
                "custom": "preserve me",
            }
        )

    output = run_tag(uploads_dir, "-q")

    assert "number of image files to tag: 1" in output
    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    assert len(rows) == 1
    row = rows[0]
    assert row["category"] == "ai"
    assert row["genre"] == "mock"
    assert row["clean_filename"] == "robot_portrait.jpg"
    assert row["description"] == "Mock description for ai.jpg."
    assert row[REVIEW_ID_COLUMN] == review_id
    assert row["hidden"] == "True"
    assert row["quad"] == saved_quad
    assert row["nsfw_score"] == "0.75"
    assert row["custom"] == "preserve me"


def test_tag_records_original_dimensions_before_model_resize(
    tmp_path: Path,
    run_tag: Callable[..., str],
) -> None:
    """Store source display dimensions instead of resized model-input dimensions."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_path = uploads_dir / "ai.jpg"
    Image.new("RGB", (1000, 100)).save(image_path)

    run_tag(uploads_dir, "-q")

    with (uploads_dir / "image_metadata.csv").open(
        newline="", encoding="utf-8"
    ) as metadata_file:
        row = next(csv.DictReader(metadata_file))
    assert row["width"] == "1000"
    assert row["height"] == "100"


def test_tag_allows_instructions_filename_override(
    tmp_path: Path,
    run_cli: Callable[..., str],
    run_tag: Callable[..., str],
    workflow_workspace: dict[str, Path],
) -> None:
    """Use custom tagging instructions."""
    uploads_dir = tmp_path / "instructions_uploads"
    shutil.copytree(workflow_workspace["uploads"], uploads_dir)
    run_cli("convert", str(uploads_dir))
    instructions_filename = tmp_path / "instructions.md"
    instructions_filename.write_text(
        'Custom tagging instructions.\n\nCurrent filename: "{filename}"\n',
        encoding="utf-8",
    )
    PROMPTS.clear()

    run_tag(uploads_dir, "-q", "--instructions-filename", str(instructions_filename))

    assert PROMPTS
    assert all(prompt.startswith("Custom tagging instructions.") for prompt in PROMPTS)


def test_tag_quad_writes_detected_corners_and_migrates_metadata_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_tag: Callable[..., str],
) -> None:
    """Store detected normalized image corners when requested."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    Image.new("RGB", (10, 20), "white").save(uploads_dir / "ai.jpg")
    metadata_filename = uploads_dir / "image_metadata.csv"
    metadata_filename.write_text(",".join(csv_columns) + "\n", encoding="utf-8")
    expected_quad = [[0.1, 0.2], [0.9, 0.2], [0.8, 0.9], [0.2, 0.9]]
    calls: list[tuple[Path, int]] = []

    def fake_detect_quad(
        filepath: Path,
        client_adapter: VisionModelClientAdapter,
        verbose: int,
    ) -> list[list[float]]:
        """Return fixed detected corners while recording the request."""
        del client_adapter
        calls.append((filepath, verbose))
        return expected_quad

    monkeypatch.setattr(transform, "detect_quad", fake_detect_quad, raising=False)

    run_tag(uploads_dir, "--quad", "-q")

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        reader = csv.DictReader(metadata_file)
        rows = list(reader)

    assert reader.fieldnames is not None
    assert "quad" in reader.fieldnames
    assert json.loads(rows[0]["quad"]) == expected_quad
    assert calls == [(uploads_dir / "ai.jpg", 0)]


def test_quad_cli_populates_only_existing_tagged_images_without_quads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
) -> None:
    """Populate blank quad values without retagging or revisiting saved values."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    image_filename = uploads_dir / "needs_quad.jpg"
    Image.new("RGB", (10, 20), "white").save(image_filename)
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "status": "ok",
                    "original_filepath": str(image_filename),
                    "original_filename": image_filename.name,
                },
                {
                    "status": "ok",
                    "original_filepath": str(uploads_dir / "missing.jpg"),
                    "original_filename": "missing.jpg",
                },
            ]
        )
    expected_quad = [[0.1, 0.2], [0.9, 0.2], [0.8, 0.9], [0.2, 0.9]]
    calls: list[Path] = []

    def fake_detect_quad(
        filepath: Path,
        client_adapter: VisionModelClientAdapter,
        verbose: int,
    ) -> list[list[float]]:
        """Return fixed corners while recording the image selected for processing."""
        del client_adapter, verbose
        calls.append(filepath)
        return expected_quad

    monkeypatch.setattr(transform, "detect_quad", fake_detect_quad, raising=False)
    monkeypatch.setattr(
        tagging,
        "get_vision_model_client_adapter",
        lambda provider: MockVisionModelClientAdapter(),
    )

    run_cli("quad", str(uploads_dir), "-q")
    run_cli("quad", str(uploads_dir), "-q")

    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        reader = csv.DictReader(metadata_file)
        rows = list(reader)

    assert reader.fieldnames is not None
    assert "quad" in reader.fieldnames
    assert json.loads(rows[0]["quad"]) == expected_quad
    assert rows[1]["quad"] == ""
    assert calls == [image_filename]


def test_dedupe_image_matches_accepts_self_comparison_upper_triangle(
    tmp_path: Path,
) -> None:
    """Accept high-score self-comparison matches from the strategy."""
    paths = [tmp_path / "b.jpg", tmp_path / "a.jpg", tmp_path / "c.jpg"]
    for path in paths:
        Image.new("RGB", (4, 4)).save(path)
    comparison_method = FakeImageComparisonMethod(
        {
            ("a.jpg", "b.jpg"): 0.995,
            ("a.jpg", "c.jpg"): 0.2,
            ("b.jpg", "c.jpg"): 0.89,
        }
    )

    matches = dedupe_image_matches(
        paths,
        automatic_threshold=0.99,
        llm_threshold=0.9,
        comparison_method=comparison_method,
        verbose=0,
    )

    assert comparison_method.calls[0][0] == [
        tmp_path / "a.jpg",
        tmp_path / "b.jpg",
        tmp_path / "c.jpg",
    ]
    assert comparison_method.calls[0][1] is None
    assert [(match.left_path.name, match.right_path.name) for match in matches] == [
        ("a.jpg", "b.jpg")
    ]
    assert matches[0].decision_source == "clip"


def test_dedupe_image_matches_accepts_asymmetric_rectangular_pairs(
    tmp_path: Path,
) -> None:
    """Accept high-score left/right matches for future asymmetric workflows."""
    left_a = tmp_path / "left-a.jpg"
    left_b = tmp_path / "left-b.jpg"
    right_a = tmp_path / "right-a.jpg"
    right_b = tmp_path / "right-b.jpg"
    for path in [left_a, left_b, right_a, right_b]:
        Image.new("RGB", (4, 4)).save(path)
    comparison_method = FakeImageComparisonMethod(
        {
            ("left-a.jpg", "right-a.jpg"): 0.991,
            ("left-a.jpg", "right-b.jpg"): 0.1,
            ("left-b.jpg", "right-a.jpg"): 0.4,
        }
    )

    matches = dedupe_image_matches(
        [left_b, left_a],
        [right_b, right_a],
        automatic_threshold=0.99,
        llm_threshold=0.9,
        comparison_method=comparison_method,
        verbose=0,
    )

    assert comparison_method.calls[0][1] == [right_a, right_b]
    assert [(match.left_path.name, match.right_path.name) for match in matches] == [
        ("left-a.jpg", "right-a.jpg")
    ]


def test_dedupe_image_matches_keeps_larger_image_automatically(
    tmp_path: Path,
) -> None:
    """Keep the larger image for automatic high-confidence matches."""
    small_path = tmp_path / "a-small.jpg"
    large_path = tmp_path / "z-large.jpg"
    Image.new("RGB", (4, 4)).save(small_path)
    Image.new("RGB", (8, 8)).save(large_path)
    comparison_method = FakeImageComparisonMethod(
        {(small_path.name, large_path.name): 0.995}
    )

    matches = dedupe_image_matches(
        [small_path, large_path],
        comparison_method=comparison_method,
        verbose=0,
    )

    assert [(match.left_path, match.right_path) for match in matches] == [
        (large_path, small_path)
    ]


def test_dedupe_image_matches_breaks_automatic_size_ties_by_filename(
    tmp_path: Path,
) -> None:
    """Keep the lexicographically first filename when image sizes tie."""
    first_path = tmp_path / "a-first.jpg"
    second_path = tmp_path / "b-second.jpg"
    Image.new("RGB", (4, 4)).save(first_path)
    Image.new("RGB", (4, 4)).save(second_path)
    comparison_method = FakeImageComparisonMethod(
        {(first_path.name, second_path.name): 0.995}
    )

    matches = dedupe_image_matches(
        [second_path, first_path],
        comparison_method=comparison_method,
        verbose=0,
    )

    assert [(match.left_path, match.right_path) for match in matches] == [
        (first_path, second_path)
    ]


def test_dedupe_image_matches_skips_llm_for_planned_removal(
    tmp_path: Path,
) -> None:
    """Avoid LLM adjudication for pairs containing a selected duplicate."""
    kept_path = tmp_path / "a-kept.jpg"
    duplicate_path = tmp_path / "b-duplicate.jpg"
    other_path = tmp_path / "c-other.jpg"
    Image.new("RGB", (10, 10)).save(kept_path)
    Image.new("RGB", (4, 4)).save(duplicate_path)
    Image.new("RGB", (4, 4)).save(other_path)
    comparison_method = FakeImageComparisonMethod(
        {
            (kept_path.name, duplicate_path.name): 1.0,
            (duplicate_path.name, other_path.name): 0.95,
        }
    )
    client_adapter = MockSameImageClientAdapter("left")

    matches = dedupe_image_matches(
        [kept_path, duplicate_path, other_path],
        comparison_method=comparison_method,
        client_adapter=client_adapter,
        verbose=0,
    )

    assert [(match.left_path, match.right_path) for match in matches] == [
        (kept_path, duplicate_path)
    ]
    assert client_adapter.calls == []


@pytest.mark.parametrize("provider", list(VisionModelProvider))
@pytest.mark.parametrize("keep", ["left", "right", "both"])
def test_dedupe_image_matches_uses_llm_for_borderline_candidates(
    tmp_path: Path,
    provider: VisionModelProvider,
    keep: str,
) -> None:
    """Confirm borderline pairs through an injected vision adapter."""
    left_path = tmp_path / "left.jpg"
    right_path = tmp_path / "right.jpg"
    Image.new("RGB", (4, 5)).save(left_path)
    Image.new("RGB", (6, 7)).save(right_path)
    comparison_method = FakeImageComparisonMethod({("left.jpg", "right.jpg"): 0.95})
    client_adapter = MockSameImageClientAdapter(keep)

    matches = dedupe_image_matches(
        [left_path, right_path],
        automatic_threshold=0.99,
        llm_threshold=0.9,
        provider=provider,
        comparison_method=comparison_method,
        client_adapter=client_adapter,
        verbose=0,
    )

    assert len(client_adapter.calls) == 1
    assert 'Left file: "left.jpg" (4x5)' in client_adapter.prompts[0]
    assert 'Right file: "right.jpg" (6x7)' in client_adapter.prompts[0]
    assert "tightly framed, fronto-parallel cover image" in client_adapter.prompts[0]
    assert "keystone distortion" in client_adapter.prompts[0]
    assert len(matches) == (0 if keep == "both" else 1)
    if keep != "both":
        assert matches[0].decision_source == "llm"
        assert matches[0].judgement_text == f"keep {keep}"
        expected_kept = left_path if keep == "left" else right_path
        expected_duplicate = right_path if keep == "left" else left_path
        assert (matches[0].left_path, matches[0].right_path) == (
            expected_kept,
            expected_duplicate,
        )
        assert (matches[0].presented_left_path, matches[0].presented_right_path) == (
            left_path,
            right_path,
        )
        review_entry = _dedupe_review_entry(matches[0], action="")
        assert (review_entry.left_path, review_entry.right_path) == (
            left_path,
            right_path,
        )
        assert review_entry.duplicate_side == ("right" if keep == "left" else "left")


def test_dedupe_image_matches_prints_verbose_llm_judgement_details(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Show second-pass LLM details at high verbosity."""
    left_path = tmp_path / "left image.jpg"
    right_path = tmp_path / "right.jpg"
    Image.new("RGB", (4, 5)).save(left_path)
    Image.new("RGB", (6, 7)).save(right_path)
    comparison_method = FakeImageComparisonMethod(
        {(left_path.name, right_path.name): 0.95}
    )
    client_adapter = MockSameImageClientAdapter("both")
    rejected_llm_matches: list[ImageDuplicateMatch] = []

    matches = dedupe_image_matches(
        [left_path, right_path],
        automatic_threshold=0.99,
        llm_threshold=0.9,
        comparison_method=comparison_method,
        client_adapter=client_adapter,
        rejected_llm_matches=rejected_llm_matches,
        verbose=2,
    )

    output = capsys.readouterr().out
    assert matches == []
    assert rejected_llm_matches == [
        ImageDuplicateMatch(
            score=0.95,
            left_path=left_path,
            right_path=right_path,
            decision_source="llm",
            judgement_text="keep both",
            presented_left_path=left_path,
            presented_right_path=right_path,
        )
    ]
    assert "LLM duplicate candidate 95.00%:" in output
    assert f"left: {quote_display_path(left_path)} (4x5)" in output
    assert f"right: {quote_display_path(right_path)} (6x7)" in output
    assert "keep: both" in output
    assert "reason: keep both" in output


@pytest.mark.parametrize("dry_run", [False, True])
def test_dedupe_cli_removes_duplicate_with_relative_default_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
    dry_run: bool,
) -> None:
    """Remove duplicate files through the CLI while respecting dry-run."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    kept = uploads_dir / "kept.jpg"
    duplicate = uploads_dir / "duplicate.jpg"
    Image.new("RGB", (600, 300), "white").save(kept)
    Image.new("RGB", (300, 1200), "black").save(duplicate)
    metadata_filename = uploads_dir / "image_metadata.csv"
    with metadata_filename.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "status": "ok",
                    "original_filepath": kept,
                    "original_filename": kept.name,
                    "clean_filename": kept.name,
                    "hidden": "False",
                },
                {
                    "status": "ok",
                    "original_filepath": duplicate,
                    "original_filename": duplicate.name,
                    "clean_filename": duplicate.name,
                    "hidden": "True",
                },
            ]
        )

    monkeypatch.setattr(
        dedupe,
        "dedupe_new_image_matches",
        lambda *args, **kwargs: [
            ImageDuplicateMatch(
                score=1.0,
                left_path=kept,
                right_path=duplicate,
                decision_source="clip",
            )
        ],
    )
    recycled_paths: list[Path] = []

    def fake_send2trash(path: Path) -> None:
        """Record the recycle action without changing the system recycle bin."""
        recycled_paths.append(path)
        path.unlink()

    monkeypatch.setattr(dedupe, "send2trash", fake_send2trash)
    previewed_paths: list[Path] = []
    monkeypatch.setattr(cli, "preview", previewed_paths.append)
    dry_run_args = ("--dry-run",) if dry_run else ()

    output = run_cli("dedupe", str(uploads_dir), *dry_run_args)

    assert output.splitlines()[0] == f"working in {quote_display_path(uploads_dir)}"
    assert "removing duplicate duplicate.jpg to kept.jpg ...success!" in output
    assert duplicate.exists() is dry_run
    assert recycled_paths == ([] if dry_run else [duplicate])
    assert kept.exists()
    review_filename = uploads_dir / DEDUPE_REVIEW_FILENAME
    review_html = review_filename.read_text(encoding="utf-8")
    expected_action = "Right would remove" if dry_run else "Right removed"
    assert "data:image/png;base64," in review_html
    assert "Automatic CLIP match" in review_html
    assert review_html.count(">Visible</span>") == 1
    assert review_html.count(">Hidden</span>") == 1
    assert expected_action in review_html
    highlighted_action = f'<p class="filename-mismatch">{expected_action}</p>'
    assert (highlighted_action in review_html) is not dry_run
    assert previewed_paths == [review_filename]
    encoded_thumbnails = re.findall(r'data:image/png;base64,([^"\']+)', review_html)
    thumbnail_sizes = [
        Image.open(BytesIO(base64.b64decode(encoded_thumbnail))).size
        for encoded_thumbnail in encoded_thumbnails
    ]
    assert thumbnail_sizes == [(500, 250), (188, 750)]
    with metadata_filename.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))
    expected_hidden = "False" if dry_run else "True"
    assert rows[0]["hidden"] == expected_hidden


@pytest.mark.parametrize("survivor_has_row", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
def test_dedupe_transfers_explicit_flags_after_removal(
    tmp_path: Path,
    survivor_has_row: bool,
    dry_run: bool,
) -> None:
    """Collapse duplicates normally and transfer flags only after removal."""
    kept = tmp_path / "kept.jpg"
    duplicate = tmp_path / "duplicate.jpg"
    for image_path in (kept, duplicate):
        Image.new("RGB", (8, 8)).save(image_path)
    metadata_path = tmp_path / "image_metadata.csv"
    rows = [{"original_filepath": str(duplicate), "pinned": "yes", "hidden": "True"}]
    if survivor_has_row:
        rows.append({"original_filepath": str(kept), "pinned": "False"})
    pd.DataFrame(rows).fillna("").to_csv(metadata_path, index=False)
    original_metadata = metadata_path.read_bytes()
    match = ImageDuplicateMatch(
        score=1.0,
        left_path=kept,
        right_path=duplicate,
        decision_source="clip",
    )

    dedupe_images(
        tmp_path,
        dedupe_new_image_matches_func=lambda *args, **kwargs: [match],
        send2trash_func=Path.unlink,
        dry_run=dry_run,
        verbose=0,
    )

    assert kept.is_file()
    assert duplicate.is_file() is dry_run
    report = (tmp_path / DEDUPE_REVIEW_FILENAME).read_text(encoding="utf-8")
    assert ("Right would remove" if dry_run else "Right removed") in report
    if dry_run:
        assert metadata_path.read_bytes() == original_metadata
    else:
        with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
            survivor = next(
                row for row in csv.DictReader(metadata_file)
                if row["original_filepath"] == str(kept)
            )
        assert survivor["pinned"] == survivor["hidden"] == "True"


def test_generate_dedupe_review_sorts_and_highlights_actual_removals(
    tmp_path: Path,
) -> None:
    """Place actual removals first and highlight only their concise status."""
    kept_entry = DedupeReviewEntry(
        left_path=tmp_path / "kept-left.jpg",
        right_path=tmp_path / "kept-right.jpg",
        left_image_src=None,
        right_image_src=None,
        score=0.95,
        decision_source="llm",
        judgement_text="keep both",
        action="Kept both",
        duplicate_side="right",
    )
    removed_entry = DedupeReviewEntry(
        left_path=tmp_path / "removed-left.jpg",
        right_path=tmp_path / "removed-right.jpg",
        left_image_src=None,
        right_image_src=None,
        score=1.0,
        decision_source="clip",
        judgement_text=None,
        action="Right removed",
        duplicate_side="right",
        is_removal=True,
    )
    output_filename = tmp_path / "dedupe_review.html"

    generate_dedupe_review([kept_entry, removed_entry], output_filename)

    html = output_filename.read_text(encoding="utf-8")
    assert html.index("removed-left.jpg") < html.index("kept-left.jpg")
    assert '<p class="filename-mismatch">Right removed</p>' in html
    assert "<p>Kept both</p>" in html


def test_dedupe_cli_skips_preview_without_decisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
) -> None:
    """Remove stale reports and avoid previewing when no decisions remain."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    Image.new("RGB", (4, 4)).save(uploads_dir / "image.jpg")
    review_filename = uploads_dir / DEDUPE_REVIEW_FILENAME
    review_filename.write_text("stale review", encoding="utf-8")
    monkeypatch.setattr(dedupe, "dedupe_new_image_matches", lambda *args, **kwargs: [])
    previewed_paths: list[Path] = []
    monkeypatch.setattr(cli, "preview", previewed_paths.append)

    run_cli("dedupe", str(uploads_dir))

    assert not review_filename.exists()
    assert previewed_paths == []


def test_dedupe_permanently_deletes_when_recycle_bin_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back to deletion when no recycle bin is available."""
    kept = tmp_path / "kept.jpg"
    duplicate = tmp_path / "duplicate.jpg"
    kept.touch()
    duplicate.touch()
    monkeypatch.setattr(
        dedupe,
        "dedupe_new_image_matches",
        lambda *args, **kwargs: [
            ImageDuplicateMatch(
                score=1.0,
                left_path=kept,
                right_path=duplicate,
                decision_source="clip",
            )
        ],
    )

    def unavailable_trash(path: Path) -> None:
        """Simulate a filesystem without a usable recycle bin."""
        raise TrashPermissionError(path)

    monkeypatch.setattr(dedupe, "send2trash", unavailable_trash)

    dedupe_images(tmp_path, verbose=0)

    assert not duplicate.exists()
    assert kept.exists()


def test_dedupe_cli_passes_custom_thresholds_and_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli: Callable[..., str],
) -> None:
    """Pass dedupe CLI options through to the public API."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    calls: list[dict[str, object]] = []

    def fake_dedupe_images(
        directory: Path, **kwargs: object
    ) -> list[ImageDuplicateMatch]:
        calls.append({"directory": directory, **kwargs})
        return []

    monkeypatch.setattr(cli, "dedupe_images", fake_dedupe_images)

    run_cli(
        "dedupe",
        str(uploads_dir),
        "--automatic-threshold",
        "0.98",
        "--llm-threshold",
        "0.82",
        "--provider",
        "gemma",
        "--dry-run",
        "-v",
    )

    assert calls == [
        {
            "directory": uploads_dir,
            "automatic_threshold": 0.98,
            "llm_threshold": 0.82,
            "verbose": 2,
            "dry_run": True,
            "provider": "gemma",
            "filename_glob": None,
                "metadata_filename": uploads_dir / "image_metadata.csv",
        }
    ]


def test_dedupe_help_shows_default_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show dedupe option defaults in help output."""
    stdout = StringIO()
    monkeypatch.setattr(sys, "argv", ["cli.py", "dedupe", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        with redirect_stdout(stdout):
            cli.main()

    assert exc_info.value.code == 0
    output = stdout.getvalue()
    assert "--automatic-threshold AUTOMATIC_THRESHOLD" in output
    assert "(default: 0.99)" in output
    assert "--llm-threshold LLM_THRESHOLD" in output
    assert "(default: 0.85)" in output
    assert "--provider {openai,gemma,qwen}" in output
    assert "(default: openai)" in output
