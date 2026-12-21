"""Selections of pixels and the reading of their ground's codes from code tiles.

The clicked cells and the drawn polygons of a selection make up its ground. The ground
is read at the finest pyramid level at which it stays within its budget of pixels and
tiles. A large or scattered ground is therefore read more coarsely. The codes and
inverse lengths of its pixels come from the code tiles that it reaches into.

Terms:
    selection: The pixels that a visitor selects, made of parts.
    part: One drawn polygon, all clicked cells together, one similar part or one class
        part. A pixel that lies in several parts counts in each of them.
    part weight: Share of a selection's mean that a part's mean makes up. The kinds of
        part share the weight equally, and so do the parts of one kind.
    cell: Square of the code raster at a pyramid level, which a click selects. At level
        L a cell is 2^L pixels wide. Its column and row count from the code raster's
        top-left corner.
    ground: The land that a selection's cells and polygons cover, in the area's UTM
        metres. Its parts are the polygons and the cells together. It selects the
        area's pixels whose centres lie inside it.
    similar part: Pixels of the whole area that an earlier search highlights at its
        threshold, which Select similar makes part of the selection.
    class part: A class that a selection holds. It adds the class's mean and counts
        the class's pixels in the area.

Terms of the release are defined in shared.release and those of the query in
shared.search.
"""

from collections import Counter
from functools import cached_property
from typing import Self

import numpy as np
import shapely
from geojson_pydantic import MultiPolygon
from obstore.store import ObjectStore
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from earth_similarity_explorer.api.tiles import (
    decode_inverse_lengths,
    read_code_tiles,
    split_code_ids,
)
from earth_similarity_explorer.settings import (
    EMBEDDING_BANDS,
    NO_CODE_ID,
    SELECTION_MAX_CELLS,
    SELECTION_MAX_CLASSES,
    SELECTION_MAX_PIXELS,
    SELECTION_MAX_POLYGONS,
    SELECTION_MAX_SIMILAR,
    SELECTION_MAX_TILES,
    SELECTION_MAX_VERTICES,
)
from earth_similarity_explorer.shared.release import ReleaseMetadata


# SELECTION MODELS
class SelectionPolygons(MultiPolygon):
    """Polygons that select pixels as a GeoJSON MultiPolygon in the area's UTM metres.

    The polygons are at most SELECTION_MAX_POLYGONS with at most SELECTION_MAX_VERTICES
    vertices in all their rings. All their coordinates are finite.

    Attributes:
        bbox: Bounding box of the polygons if the GeoJSON gives one (tuple of 4 or 6
            floats, or None).
        type: The GeoJSON type MultiPolygon.
        coordinates: Rings of each polygon with the outer ring first and the holes after
            it (list of polygons of rings of (x, y) positions). Each ring is closed and
            has at least 4 positions.
    """

    # Reject NaN and infinite coordinates, which JSON parsing in Python lets through
    model_config = ConfigDict(allow_inf_nan=False)

    @model_validator(mode="after")
    def check_size(self) -> Self:
        """Reject more polygons or vertices than the caps allow.

        Returns:
            The polygons themselves (SelectionPolygons).

        Raises:
            ValueError: There are more than SELECTION_MAX_POLYGONS polygons or more than
                SELECTION_MAX_VERTICES vertices.
        """
        # Count the polygons and the positions of all their rings (outer rings and
        # holes)
        vertex_count: int = sum(
            len(ring) for polygon in self.coordinates for ring in polygon
        )
        if len(self.coordinates) > SELECTION_MAX_POLYGONS:
            raise ValueError(f"At most {SELECTION_MAX_POLYGONS} polygons")
        if vertex_count > SELECTION_MAX_VERTICES:
            raise ValueError(f"At most {SELECTION_MAX_VERTICES} vertices")
        return self

    @cached_property
    def geometry(self) -> BaseGeometry:
        """The polygons as one valid shapely geometry in UTM metres.

        Overlapping polygons are merged. A ring that crosses itself is split into the
        parts that it encloses, and rings that enclose nothing are dropped. The geometry
        is built once on first use.
        """
        # The structure method merges overlapping polygons, splits a ring that crosses
        # itself (a lasso drawn as a figure eight) into the parts it encloses and drops
        # rings that enclose nothing
        return shapely.make_valid(
            geometry=shape(context=self), method="structure", keep_collapsed=False
        )

    @cached_property
    def parts(self) -> list[BaseGeometry]:
        """Each polygon as a valid shapely geometry in UTM metres, in the given order.

        Each polygon is made valid on its own, as geometry makes all of them valid.
        """
        return [
            shapely.make_valid(
                geometry=shapely.Polygon(shell=rings[0], holes=rings[1:]),
                method="structure",
                keep_collapsed=False,
            )
            for rings in self.coordinates
        ]


class HighlightQuery(BaseModel):
    """The query of a search and the threshold at which the page highlights.

    All values are finite.

    Attributes:
        query: Query of the search, as a search's header QUERY_HEADER gives it (list of
            64 floats).
        threshold: Similarity at or above which the page highlights a pixel.
    """

    # Reject NaN and infinite values, which JSON parsing in Python lets through
    model_config = ConfigDict(allow_inf_nan=False)

    query: list[float] = Field(
        min_length=len(EMBEDDING_BANDS), max_length=len(EMBEDDING_BANDS)
    )
    threshold: float


class Selection(BaseModel):
    """The parts of a selection. Each kind of part may be left out.

    Attributes:
        cells: The clicked cells, at most SELECTION_MAX_CELLS (list of (level, column,
            row) tuples).
        polygons: The drawn polygons (SelectionPolygons), or None.
        similar: The similar parts, at most SELECTION_MAX_SIMILAR (list of
            HighlightQuery).
        classes: Keys of the classes whose class parts the selection holds, at most
            SELECTION_MAX_CLASSES (list of str).
    """

    model_config = ConfigDict(extra="forbid")

    cells: list[tuple[NonNegativeInt, NonNegativeInt, NonNegativeInt]] = Field(
        default=[], max_length=SELECTION_MAX_CELLS
    )
    polygons: SelectionPolygons | None = None
    similar: list[HighlightQuery] = Field(default=[], max_length=SELECTION_MAX_SIMILAR)
    classes: list[str] = Field(default=[], max_length=SELECTION_MAX_CLASSES)


# LEVEL CHOICE
def get_tile_boxes(metadata: ReleaseMetadata, level: int) -> np.ndarray:
    """Return the square of ground that each tile of a pyramid level covers.

    Args:
        metadata: Metadata of the release (ReleaseMetadata).
        level: Pyramid level of the tiles.

    Returns:
        Square of each tile in UTM metres in the order of the level's tiles (array of
        shapely Polygons, tiles).
    """
    # A tile at level L spans tile_size_px · 2^L raster pixels in each direction,
    # counted from the raster's top-left corner
    span_m: float = metadata.tile_size_px * 2**level * metadata.pixel_size_m
    cols, rows = np.array(object=metadata.tiles[level]).T
    return shapely.box(
        xmin=metadata.west + cols * span_m,
        ymin=metadata.north - (rows + 1) * span_m,
        xmax=metadata.west + (cols + 1) * span_m,
        ymax=metadata.north - rows * span_m,
    )


def find_touched_tiles(
    metadata: ReleaseMetadata, geometry: BaseGeometry, level: int
) -> list[tuple[int, int]]:
    """Return the tiles of a pyramid level that a selection reaches into.

    A tile that the selection only touches at its edge doesn't count.

    Args:
        metadata: Metadata of the release (ReleaseMetadata).
        geometry: The selection's ground in UTM metres (shapely geometry).
        level: Pyramid level of the tiles.

    Returns:
        The tiles that the selection reaches into (list of (column, row) tuples).
    """
    tile_boxes: np.ndarray = get_tile_boxes(metadata=metadata, level=level)
    # Count a tile when the selection reaches into it, not when it only meets its edge
    is_touched: np.ndarray = shapely.intersects(
        a=geometry, b=tile_boxes
    ) & ~shapely.touches(a=geometry, b=tile_boxes)
    return [
        tile
        for tile, tile_is_touched in zip(metadata.tiles[level], is_touched, strict=True)
        if tile_is_touched
    ]


def choose_selection_level(metadata: ReleaseMetadata, geometry: BaseGeometry) -> int:
    """Return the finest pyramid level that keeps a selection within its budget.

    A selection stays within its budget at a level where it holds at most
    SELECTION_MAX_PIXELS pixels and reaches into at most SELECTION_MAX_TILES tiles. The
    pixels are estimated from the selection's ground inside the full-resolution tiles.
    If no level is within the budget, the function returns the coarsest level.

    Args:
        metadata: Metadata of the release (ReleaseMetadata).
        geometry: The selection's ground in UTM metres (shapely geometry).

    Returns:
        Pyramid level at which to read the selection.
    """
    # Measure the selection's ground inside the full-resolution tiles (in m²), since
    # squares of the raster without a pixel of the area have no tile
    selected_area_m2: float = shapely.area(
        geometry=shapely.intersection(
            a=geometry, b=get_tile_boxes(metadata=metadata, level=0)
        )
    ).sum()
    for level in range(len(metadata.tiles)):
        # Estimate the pixels from that ground, since a pixel at level L covers
        # 2^L × 2^L full-resolution pixels
        pixel_count: float = selected_area_m2 / (metadata.pixel_size_m * 2**level) ** 2
        tile_count: int = len(
            find_touched_tiles(metadata=metadata, geometry=geometry, level=level)
        )
        if pixel_count <= SELECTION_MAX_PIXELS and tile_count <= SELECTION_MAX_TILES:
            return level
    # The coarsest level holds the whole raster in one tile, so it is within both
    # budgets unless SELECTION_MAX_PIXELS is set below one tile's pixels
    return len(metadata.tiles) - 1


# GROUND
def build_ground_parts(
    metadata: ReleaseMetadata, selection: Selection
) -> list[BaseGeometry]:
    """Return the ground of each polygon of a selection and of all its cells together.

    Args:
        metadata: Metadata of the release (ReleaseMetadata).
        selection: The selection (Selection).

    Returns:
        The ground of each polygon in the order of the polygons, followed by the merged
        squares of the cells if the selection has cells (list of shapely geometries in
        UTM metres).
    """
    # Make the square of each cell, 2^L pixels wide at level L, counted from the code
    # raster's top-left corner
    cell_boxes: list[BaseGeometry] = [
        shapely.box(
            xmin=metadata.west + col * metadata.pixel_size_m * 2**level,
            ymin=metadata.north - (row + 1) * metadata.pixel_size_m * 2**level,
            xmax=metadata.west + (col + 1) * metadata.pixel_size_m * 2**level,
            ymax=metadata.north - row * metadata.pixel_size_m * 2**level,
        )
        for level, col, row in selection.cells
    ]
    polygons: list[BaseGeometry] = (
        [] if selection.polygons is None else selection.polygons.parts
    )
    # Merge the squares into one part, since the cells together are one part
    cells: list[BaseGeometry] = (
        [shapely.union_all(geometries=cell_boxes)] if cell_boxes else []
    )
    return polygons + cells


# SELECTED PIXELS
def find_selected_pixels(
    release: ObjectStore,
    metadata: ReleaseMetadata,
    geometries: list[BaseGeometry],
    level: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the codes and inverse lengths of the area's pixels inside some geometries.

    A pixel is selected when its centre lies inside any of the geometries and the pixel
    belongs to the area. Each tile is read once, however many geometries reach into it.
    The pixels come tile by tile and row by row within each tile. Geometries without
    such a pixel give empty arrays.

    Args:
        release: Storage of the area's release folder (obstore ObjectStore).
        metadata: Metadata of the release (ReleaseMetadata).
        geometries: The parts of a selection's ground, or a view, in UTM metres (list
            of shapely geometries).
        level: Pyramid level whose code tiles are read.

    Returns:
        stage1_codes: Stage-1 code of each selected pixel (uint32 array, pixels).
        stage2_codes: Stage-2 code of each selected pixel (uint32 array, pixels).
        inverse_lengths: Inverse length of each selected pixel (float64 array, pixels).
        is_inside: Whether each geometry holds each selected pixel's centre (bool
            array, geometries × pixels).
    """
    # A pixel at level L is 2^L full-resolution pixels wide, and a tile is tile_size_px
    # such pixels wide
    pixel_size_m: float = metadata.pixel_size_m * 2**level
    span_m: float = metadata.tile_size_px * pixel_size_m
    # Start from empty arrays, so a selection outside every tile gives no pixels
    selected_ids: list[np.ndarray] = [np.empty(shape=0, dtype=np.uint32)]
    selected_bytes: list[np.ndarray] = [np.empty(shape=0, dtype=np.uint8)]
    selected_inside: list[np.ndarray] = [
        np.empty(shape=(len(geometries), 0), dtype=bool)
    ]
    touched_tiles: list[tuple[int, int]] = find_touched_tiles(
        metadata=metadata,
        geometry=shapely.union_all(geometries=geometries),
        level=level,
    )
    for (col, row), (packed_ids, inverse_length_bytes) in zip(
        touched_tiles,
        read_code_tiles(release=release, level=level, tiles=touched_tiles),
        strict=True,
    ):
        # Mark the tile pixels whose centres lie inside each geometry, on the tile's own
        # grid from its top-left corner (geometries × rows × columns)
        is_inside_tile: np.ndarray = np.stack(
            arrays=[
                geometry_mask(
                    geometries=[geometry],
                    out_shape=packed_ids.shape,
                    transform=from_origin(
                        west=metadata.west + col * span_m,
                        north=metadata.north - row * span_m,
                        xsize=pixel_size_m,
                        ysize=pixel_size_m,
                    ),
                    invert=True,
                )
                for geometry in geometries
            ]
        )
        # Keep the pixels that any geometry marks and that belong to the area
        is_selected: np.ndarray = is_inside_tile.any(axis=0) & (
            packed_ids != NO_CODE_ID
        )
        selected_ids.append(packed_ids[is_selected])
        selected_bytes.append(inverse_length_bytes[is_selected])
        selected_inside.append(is_inside_tile[:, is_selected])
    stage1_codes, stage2_codes = split_code_ids(
        packed_ids=np.concatenate(selected_ids), stage2_bits=metadata.stage2_bits
    )
    return (
        stage1_codes,
        stage2_codes,
        decode_inverse_lengths(
            inverse_length_bytes=np.concatenate(selected_bytes), metadata=metadata
        ),
        np.concatenate(selected_inside, axis=1),
    )


# PART WEIGHTS
def get_part_weights(part_kinds: list[str], part_pixels: list[int]) -> np.ndarray:
    """Weigh the parts of a selection, each kind of part alike.

    The kinds that have a part with pixels share the weight equally, and the parts with
    pixels of one kind share their kind's weight equally. A part without pixels weighs
    nothing.

    Args:
        part_kinds: Kind of each part, named after the field of the selection that holds
            it (list of str).
        part_pixels: Number of pixels in each part (list of int).

    Returns:
        Part weight of each part in the order of the parts (float64 array, parts).
    """
    # Count the parts with pixels of each kind
    kind_part_counts: Counter[str] = Counter(
        kind
        for kind, pixel_count in zip(part_kinds, part_pixels, strict=True)
        if pixel_count > 0
    )
    # Split the weight equally between the kinds, then between the parts of each kind
    return np.array(
        object=[
            1 / (len(kind_part_counts) * kind_part_counts[kind])
            if pixel_count > 0
            else 0.0
            for kind, pixel_count in zip(part_kinds, part_pixels, strict=True)
        ]
    )
