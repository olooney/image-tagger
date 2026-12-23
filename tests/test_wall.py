from pathlib import Path

import pytest

from image_tagger import wall
from tests._workflow_split import export_tests

export_tests(globals(), "wall")


def test_capped_wall_recovers_cell_stranded_by_random_order(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	single, wide = Path("single.jpg"), Path("wide.jpg")
	monkeypatch.setattr(wall.random, "shuffle", lambda paths: None)

	assert wall.select_wall_paths([single, wide], {wide}, set(), 2, 0) == [wide]
	assert wall.select_wall_paths([wide, single], {wide}, set(), 1, 0) == [single]
	assert wall.select_wall_paths([wide], {wide}, set(), 1, 0) == []


def test_capped_wall_prioritizes_pins_and_recent_images(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	older, recent, pinned = map(Path, ("older.jpg", "recent.jpg", "pinned.jpg"))
	times = {older: 1, recent: 2, pinned: 3}
	monkeypatch.setattr(wall, "wall_added_time", times.__getitem__)
	monkeypatch.setattr(wall.random, "shuffle", lambda paths: None)
	paths = [older, recent, pinned]
	pins = {pinned.resolve()}

	assert wall.select_wall_paths(paths, {pinned}, pins, 3, 2) == [recent, pinned]
	assert wall.select_wall_paths(paths, {pinned}, pins, 3, 1) == [older, pinned]
	assert wall.select_wall_paths(paths, {pinned}, pins, 3, 10) == [recent, pinned]
	with pytest.raises(ValueError, match="Pinned images need 2 cells"):
		wall.select_wall_paths(paths, {pinned}, pins, 1, 10)
