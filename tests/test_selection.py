"""Tests of selections and of reading their ground from code tiles (api.selection)."""

import math
from pathlib import Path

import numpy as np
import pytest
import shapely
from obstore.store import LocalStore
from pydantic import ValidationError
from shapely.geometry.base import BaseGeometry

from earth_similarity_explorer.api.selection import (
    Selection,
    SelectionPolygons,
    build_ground_parts,
    choose_selection_level,
    find_selected_pixels,
    get_part_weights,
)
from earth_similarity_explorer.pipeline.stages.release import (
    encode_code_tile,
    pack_code_ids,
)
from earth_similarity_explorer.settings import (
    CODE_TILES_DIR,
    CODES_NODATA,
    SELECTION_MAX_POLYGONS,
    SELECTION_MAX_VERTICES,
)
from earth_similarity_explorer.shared.release import ReleaseMetadata


# HELPER FUNCTIONS
def build_polygons(
    polygon_count: int, vertices_per_polygon: int, x: float = 0.0
) -> list[list[list[list[float]]]]:
    """Return the coordinates of a MultiPolygon of equal rings.

    Each ring starts and ends at (0, 0) and has its other vertices along y = 10. The
    first of these vertices lies at x.

    Args:
        polygon_count: Number of polygons with one ring each.
        vertices_per_polygon: Number of vertices in each ring including the closing one.
        x: x coordinate of each ring's second vertex.

    Returns:
        MultiPolygon coordinates (nested lists, polygons × rings × vertices × 2).
    """
    # A ring that starts and ends at 0, 0, with its other vertices along y = 10
    ring: list[list[float]] = [
        [0.0, 0.0],
        [x, 10.0],
        *[[float(step), 10.0] for step in range(1, vertices_per_polygon - 2)],
        [0.0, 0.0],
    ]
    return [[ring] for _ in range(polygon_count)]


def build_metadata() -> ReleaseMetadata:
    """Return the metadata of a 40 km raster in 8 × 8 tiles whose bottom row is empty.

    The raster has 4,000 × 4,000 pixels of 10 m in tiles of 500 pixels (5 km). Its
    top-left corner lies at (0, 40,000 m). Tile row r spans y from
    40,000 − 5,000 (r + 1) to 40,000 − 5,000 r. The tiles that hold pixels of the area
    are

        level 0 (10 m)   columns 0 to 7, rows 0 to 6
        level 1 (20 m)   columns 0 to 3, rows 0 to 3
        level 2 (40 m)   columns 0 and 1, rows 0 and 1
        level 3 (80 m)   the single tile (0, 0)

    Returns:
        The raster's release metadata with 3 stage-1 and 2 stage-2 codes
        (ReleaseMetadata).
    """
    # Tiles at full resolution in rows 0 to 6, and at each coarser level the tiles that
    # hold them (4 × 4, then 2 × 2, then one)
    tiles: list[list[tuple[int, int]]] = [
        [(col, row) for row in range(7) for col in range(8)],
        [(col, row) for row in range(4) for col in range(4)],
        [(col, row) for row in range(2) for col in range(2)],
        [(0, 0)],
    ]
    return ReleaseMetadata(
        epsg=32632,
        west=0.0,
        north=40_000.0,
        pixel_size_m=10.0,
        width=4_000,
        height=4_000,
        stage1_codes=3,
        stage2_codes=2,
        stage2_bits=1,
        tile_size_px=500,
        tiles=tiles,
        inverse_length_min=0.9,
        inverse_length_max=1.1,
        stage1_score_bound=1.0,
        stage2_score_bound=0.1,
        class_signature_alpha=0.003,
        ground_signature_alpha=3.0,
        code_pixel_counts_level=0,
        size_bytes=1,
        cloud_centre=[0.0, 0.0, 0.0],
    )


# TESTS
@pytest.mark.parametrize(
    argnames=("coordinates", "expected_error"),
    argvalues=[
        # Exactly at both caps
        (
            build_polygons(
                polygon_count=SELECTION_MAX_POLYGONS,
                vertices_per_polygon=SELECTION_MAX_VERTICES // SELECTION_MAX_POLYGONS,
            ),
            None,
        ),
        # One polygon too many
        (
            build_polygons(
                polygon_count=SELECTION_MAX_POLYGONS + 1, vertices_per_polygon=4
            ),
            f"At most {SELECTION_MAX_POLYGONS} polygons",
        ),
        # One vertex too many
        (
            build_polygons(
                polygon_count=1, vertices_per_polygon=SELECTION_MAX_VERTICES + 1
            ),
            f"At most {SELECTION_MAX_VERTICES} vertices",
        ),
        # Coordinates that aren't finite numbers
        (
            build_polygons(polygon_count=1, vertices_per_polygon=4, x=math.nan),
            "finite number",
        ),
        (
            build_polygons(polygon_count=1, vertices_per_polygon=4, x=math.inf),
            "finite number",
        ),
    ],
)
def test_selection_accepts_only_polygons_within_the_caps_and_with_finite_coordinates(
    coordinates: list[list[list[list[float]]]], expected_error: str | None
) -> None:
    """Only polygons within the caps and with finite coordinates are accepted."""
    polygons: dict[str, object] = {"type": "MultiPolygon", "coordinates": coordinates}

    if expected_error is None:
        SelectionPolygons.model_validate(obj=polygons)
    else:
        with pytest.raises(expected_exception=ValidationError, match=expected_error):
            SelectionPolygons.model_validate(obj=polygons)


def test_ground_has_a_part_per_polygon_and_one_for_all_cells() -> None:
    """Each polygon is a ground part, and so are all cells together, each 2^L wide."""
    # The level-0 cell (column 1, row 0) is the square x 10–20, y 10–20 below the
    # raster's top-left corner (0, 20). The level-1 cell (1, 0) is x 20–40, y 0–20. The
    # polygons x 0–15 and x 5–10 (both y 10–20) overlap each other and the first cell.
    selection: Selection = Selection.model_validate(
        obj={
            "cells": [(0, 1, 0), (1, 1, 0)],
            "polygons": {
                "type": "MultiPolygon",
                "coordinates": [
                    [[[0, 10], [15, 10], [15, 20], [0, 20], [0, 10]]],
                    [[[5, 10], [10, 10], [10, 20], [5, 20], [5, 10]]],
                ],
            },
        }
    )

    ground_parts: list[BaseGeometry] = build_ground_parts(
        metadata=build_metadata().model_copy(update={"west": 0.0, "north": 20.0}),
        selection=selection,
    )

    expected: list[BaseGeometry] = [
        shapely.box(xmin=0, ymin=10, xmax=15, ymax=20),
        shapely.box(xmin=5, ymin=10, xmax=10, ymax=20),
        shapely.union(
            a=shapely.box(xmin=10, ymin=10, xmax=20, ymax=20),
            b=shapely.box(xmin=20, ymin=0, xmax=40, ymax=20),
        ),
    ]
    assert len(ground_parts) == len(expected)
    for part, expected_part in zip(ground_parts, expected, strict=True):
        assert shapely.equals(a=part, b=expected_part)


@pytest.mark.parametrize(
    argnames=("geometry", "expected_level"),
    argvalues=[
        # A 3 km² field (30,000 pixels in one tile) at full resolution
        (shapely.box(xmin=1_000, ymin=31_000, xmax=4_000, ymax=32_000), 0),
        # A 15 km square (2.25 M pixels at 10 m) at 20 m (562,500 pixels in 4 tiles)
        (shapely.box(xmin=2_500, ymin=22_500, xmax=17_500, ymax=37_500), 1),
        # 100 m squares in 31 different tiles of rows 0 to 3 (3,100 pixels), where the
        # tile budget moves to 20 m (8 tiles)
        (
            shapely.MultiPolygon(
                polygons=[
                    shapely.box(
                        xmin=col * 5_000 + 1_000,
                        ymin=35_000 - row * 5_000 + 1_000,
                        xmax=col * 5_000 + 1_100,
                        ymax=35_000 - row * 5_000 + 1_100,
                    )
                    for row in range(4)
                    for col in range(8)
                ][:31]
            ),
            1,
        ),
        # 470,400 pixels in two tiles of row 6 and 1.9 M pixels in the empty row 7,
        # which count nothing, at full resolution
        (
            shapely.MultiPolygon(
                polygons=[
                    shapely.box(xmin=100, ymin=5_100, xmax=9_900, ymax=9_900),
                    shapely.box(xmin=100, ymin=100, xmax=39_900, ymax=4_900),
                ]
            ),
            0,
        ),
        # The whole raster (14 M pixels in the 56 tiles with area) at 40 m (875,000
        # pixels)
        (shapely.box(xmin=0, ymin=0, xmax=40_000, ymax=40_000), 2),
    ],
)
def test_selection_level_is_the_finest_within_the_pixel_and_tile_budgets(
    geometry: BaseGeometry, expected_level: int
) -> None:
    """Selections are read at the finest level within the pixel and tile budgets."""
    level: int = choose_selection_level(metadata=build_metadata(), geometry=geometry)

    assert level == expected_level


def test_golden_polygon_selects_the_area_pixels_whose_centres_lie_inside_it(
    tmp_path: Path,
) -> None:
    """Polygons select the pixels of the area in any tile whose centres they hold."""
    # A raster of 4 × 2 pixels of 10 m in two tiles of 2 × 2, with its top-left corner
    # at 0, 20 m, 10 stage-1 and 8 stage-2 codes (3 bits), and inverse lengths whose
    # bytes are steps of 0.001 from 0.9
    metadata: ReleaseMetadata = ReleaseMetadata(
        epsg=32632,
        west=0.0,
        north=20.0,
        pixel_size_m=10.0,
        width=4,
        height=2,
        stage1_codes=10,
        stage2_codes=8,
        stage2_bits=3,
        tile_size_px=2,
        tiles=[[(0, 0), (1, 0)], [(0, 0)]],
        inverse_length_min=0.9,
        inverse_length_max=1.155,
        stage1_score_bound=1.0,
        stage2_score_bound=0.1,
        class_signature_alpha=0.003,
        ground_signature_alpha=3.0,
        code_pixel_counts_level=0,
        size_bytes=1,
        cloud_centre=[0.0, 0.0, 0.0],
    )
    # Codes (2 bands × 2 × 2) and inverse length bytes of each tile. The selected pixels
    # are (c1, c2, inverse length) = (5, 2, 1.01), (5, 7, 0.99) and an outside pixel in
    # the left tile and (9, 2, 1.02) in the right one, and the others are (1, 1) and
    # (3, 3).
    tiles: dict[int, tuple[list[list[list[int]]], list[list[int]]]] = {
        0: (
            [[[5, 5], [CODES_NODATA, 1]], [[2, 7], [CODES_NODATA, 1]]],
            [[110, 90], [0, 100]],
        ),
        1: ([[[9, 3], [3, 3]], [[2, 3], [3, 3]]], [[120, 100], [100, 100]]),
    }
    level_dir: Path = tmp_path / CODE_TILES_DIR / "0"
    level_dir.mkdir(parents=True)
    for col, (codes, inverse_length_bytes) in tiles.items():
        (level_dir / f"{col}_0.png").write_bytes(
            data=encode_code_tile(
                packed_ids=pack_code_ids(
                    codes=np.array(object=codes, dtype=np.uint16), stage2_bits=3
                ),
                inverse_length_bytes=np.array(
                    object=inverse_length_bytes, dtype=np.uint8
                ),
            )
        )
    # The top row of the left tile and of the right tile's first column (y 10 to 20 m,
    # x 0 to 30 m), and the left tile's bottom-left pixel
    polygons: SelectionPolygons = SelectionPolygons.model_validate(
        obj={
            "type": "MultiPolygon",
            "coordinates": [
                [[[0, 10], [30, 10], [30, 20], [0, 20], [0, 10]]],
                [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]],
            ],
        }
    )

    stage1_codes, stage2_codes, inverse_lengths, is_inside = find_selected_pixels(
        release=LocalStore(prefix=tmp_path),
        metadata=metadata,
        geometries=polygons.parts,
        level=0,
    )

    # The left tile's two pixels come first, then the right tile's pixel
    assert stage1_codes.tolist() == [5, 5, 9]
    assert stage2_codes.tolist() == [2, 7, 2]
    np.testing.assert_allclose(actual=inverse_lengths, desired=[1.01, 0.99, 1.02])
    # The first polygon holds all three pixels, the second only the outside pixel
    assert is_inside.tolist() == [[True, True, True], [False, False, False]]


@pytest.mark.parametrize(
    argnames=("part_kinds", "part_pixels", "expected_weights"),
    argvalues=[
        # Two polygons and a class: each kind weighs a half, split between the polygons
        (["polygons", "polygons", "classes"], [300, 20, 5_000], [0.25, 0.25, 0.5]),
        # Polygons, cells and a class weigh a third each
        (["polygons", "cells", "classes"], [1, 1, 1], [1 / 3, 1 / 3, 1 / 3]),
        # A polygon without pixels weighs nothing and leaves its kind to the other one
        (["polygons", "polygons", "cells"], [0, 40, 9], [0.0, 0.5, 0.5]),
    ],
    ids=["kinds-alike", "three-kinds", "empty-part"],
)
def test_part_weights_split_equally_between_kinds_and_then_between_parts(
    part_kinds: list[str], part_pixels: list[int], expected_weights: list[float]
) -> None:
    """Each kind with pixels weighs alike, and so does each part with pixels in it."""
    part_weights: np.ndarray = get_part_weights(
        part_kinds=part_kinds, part_pixels=part_pixels
    )

    np.testing.assert_allclose(actual=part_weights, desired=expected_weights)
