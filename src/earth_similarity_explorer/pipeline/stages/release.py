"""The release stage that writes the files that the search API and web page serve.

The stage turns the winning codebook, the code raster and the area statistics of the
assignment stage and the classes and evaluation classes of the labels stage into a
release. It writes the codebook, the area statistics, the code pixel counts, the
labelled pixels, the class scores and the area cloud as binary files, the code tiles of
every pyramid level as PNGs, and the labels and the release metadata as JSON.

Terms of the release are defined in shared.release, those of the codebook in
pipeline.codebook, those of the code grid in pipeline.stages.assignment, those of the
label sets in pipeline.label_sets and those of the classes in pipeline.stages.labels.

Run from the project root with
    uv run python -m earth_similarity_explorer.pipeline.stages.release <area id>
"""

import argparse
import json
import math
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from earth_similarity_explorer.pipeline.config import load_area_from_command_line
from earth_similarity_explorer.pipeline.label_sets import LabelSet, load_label_set
from earth_similarity_explorer.pipeline.params import Params, load_params
from earth_similarity_explorer.settings import (
    AREA_CLOUD_FILE,
    AREA_STATISTICS_BIN_FILE,
    AREA_STATISTICS_DTYPE,
    AREA_STATISTICS_FILE,
    CLASS_SCORES_DIR,
    CLASSES_FILE,
    CODE_PIXEL_COUNTS_DTYPE,
    CODE_PIXEL_COUNTS_FILE,
    CODE_PIXEL_COUNTS_MAX_TILE_PIXELS,
    CODE_TILE_SIZE_PX,
    CODE_TILES_DIR,
    CODEBOOK_BIN_FILE,
    CODEBOOK_DIR,
    CODEBOOK_DTYPE,
    CODES_FILE,
    CODES_NODATA,
    EMBEDDING_BANDS,
    EVALUATION_CLASSES_FILE,
    EVALUATION_DIR,
    INVERSE_LENGTH_BYTE_MAX,
    LABELLED_PIXELS_COUNT,
    LABELLED_PIXELS_FILE,
    LABELS_DIR,
    METRICS_FILE,
    NO_CODE_ID,
    RELEASE_DIR,
    RELEASE_LABELS_FILE,
    RELEASE_METADATA_FILE,
    RELEASE_SEED,
    STAGE1_CODES_FILE,
    STAGE2_CODES_FILE,
)
from earth_similarity_explorer.shared.cloud import (
    PCA,
    CloudPositions,
    CodePairs,
    count_code_pairs,
    fit_pca,
    get_cloud_positions,
)
from earth_similarity_explorer.shared.release import (
    ReleaseClass,
    ReleaseLabels,
    ReleaseLabelSet,
    ReleaseMetadata,
    get_labelled_pixels_dtype,
    get_signature,
    get_signature_matrix,
    split_code_ids,
)
from earth_similarity_explorer.shared.search import (
    encode_code_scores,
    get_search_scale,
)


# METADATA
def build_metadata(
    codes_path: Path,
    stage1_codes: int,
    stage2_codes: int,
    stage2_bits: int,
    tiles: list[list[tuple[int, int]]],
    inverse_length_min: float,
    inverse_length_max: float,
    stage1_score_bound: float,
    stage2_score_bound: float,
    class_signature_alpha: float,
    ground_signature_alpha: float,
    code_pixel_counts_level: int,
    size_bytes: int,
    cloud_centre: list[float],
) -> ReleaseMetadata:
    """Build the release metadata from the code raster and the codebook's values.

    Args:
        codes_path: GeoTIFF of the area's code raster. The metadata takes the raster's
            UTM zone, top-left corner, pixel size and size from it.
        stage1_codes: Number of stage-1 codes.
        stage2_codes: Number of stage-2 codes.
        stage2_bits: Number of lowest bits of a packed ID that hold the stage-2 code.
        tiles: Column and row of every code tile of each pyramid level from full
            resolution up (list per level of (column, row) tuples).
        inverse_length_min: Inverse length that the byte 0 stands for.
        inverse_length_max: Inverse length that the largest byte stands for.
        stage1_score_bound: Score bound of the stage-1 means.
        stage2_score_bound: Score bound of the stage-2 codes.
        class_signature_alpha: Alpha of the signature matrix of a selection without
            ground pixels, such as a class.
        ground_signature_alpha: Alpha of the signature matrix of a selection of ground
            pixels only.
        code_pixel_counts_level: Pyramid level whose code tiles the code pixel counts
            come from.
        size_bytes: Total size in bytes of the release's files except the metadata file.
        cloud_centre: Centre of the area cloud along each cloud axis, divided by the
            cloud radius (list of 3 floats).

    Returns:
        The release metadata (ReleaseMetadata).
    """
    with rasterio.open(fp=codes_path) as source:
        return ReleaseMetadata(
            epsg=source.crs.to_epsg(),
            west=source.transform.c,
            north=source.transform.f,
            pixel_size_m=source.transform.a,
            width=source.width,
            height=source.height,
            stage1_codes=stage1_codes,
            stage2_codes=stage2_codes,
            stage2_bits=stage2_bits,
            tile_size_px=CODE_TILE_SIZE_PX,
            tiles=tiles,
            inverse_length_min=inverse_length_min,
            inverse_length_max=inverse_length_max,
            stage1_score_bound=stage1_score_bound,
            stage2_score_bound=stage2_score_bound,
            class_signature_alpha=class_signature_alpha,
            ground_signature_alpha=ground_signature_alpha,
            code_pixel_counts_level=code_pixel_counts_level,
            size_bytes=size_bytes,
            cloud_centre=cloud_centre,
        )


def get_release_size(release_dir: Path) -> int:
    """Add up the sizes of a release's files except the metadata file.

    Args:
        release_dir: Folder of the release.

    Returns:
        Total size of these files in bytes.
    """
    return sum(
        path.stat().st_size
        for path in release_dir.rglob(pattern="*")
        if path.is_file() and path.name != RELEASE_METADATA_FILE
    )


# CODEBOOK
def write_codebook(
    stage1_means: np.ndarray, stage2_codes: np.ndarray, path: Path
) -> None:
    """Write the stage-1 means and then the stage-2 codes to one binary file.

    Args:
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        path: Binary file to write. It holds (K1 + K2) × 64 values of CODEBOOK_DTYPE row
            by row.
    """
    # Stack the stage-2 codes below the stage-1 means ((K1 + K2) × 64) and write their
    # bytes
    codebook: np.ndarray = np.concatenate([stage1_means, stage2_codes])
    path.write_bytes(data=codebook.astype(dtype=CODEBOOK_DTYPE).tobytes())


# AREA STATISTICS
def write_area_statistics(
    area_mean: np.ndarray, covariance: np.ndarray, path: Path
) -> None:
    """Write the area's mean and then its covariance to one binary file.

    Args:
        area_mean: Mean of the area's approximations (float64 array, 64).
        covariance: Covariance of the area's approximations (float64 array, 64 × 64).
        path: Binary file to write. It holds 65 × 64 values of AREA_STATISTICS_DTYPE
            row by row, the mean first.
    """
    # Stack the mean above the covariance (65 × 64) and write their bytes
    statistics: np.ndarray = np.vstack([area_mean, covariance])
    path.write_bytes(data=statistics.astype(dtype=AREA_STATISTICS_DTYPE).tobytes())


# LABELS
def build_release_labels(
    classes: pd.DataFrame, label_sets: dict[str, LabelSet]
) -> ReleaseLabels:
    """Describe the area's label sets and classes for the release's labels file.

    Args:
        classes: The class table of the labels stage, one row per class in class ID
            order. The columns used are label_set, code and name (str), pixels (int64),
            best_f1 and threshold (float64), and curve_scores and curve_probabilities
            (arrays of float64), score_min, score_max and score_scale (float64),
            signature (array of float64) and the bands of the class mean (float64, one
            column per band of EMBEDDING_BANDS).
        label_sets: The area's label sets in the order of the area config, keyed by
            their id (dict of str to LabelSet).

    Returns:
        The release's labels (ReleaseLabels).
    """
    return ReleaseLabels(
        label_sets=[
            ReleaseLabelSet(
                id=label_set_id,
                name=label_set.name,
                source=label_set.source,
                producer=label_set.producer,
                url=label_set.url,
                license=label_set.license,
                attribution=label_set.attribution,
                changes=label_set.changes,
            )
            for label_set_id, label_set in label_sets.items()
        ],
        classes=[
            ReleaseClass(
                key=f"{row['label_set']}:{row['code']}",
                label_set=row["label_set"],
                name=row["name"],
                pixels=row["pixels"],
                best_f1=row["best_f1"],
                threshold=row["threshold"],
                score_min=row["score_min"],
                score_max=row["score_max"],
                curve_scores=row["curve_scores"].tolist(),
                curve_probabilities=row["curve_probabilities"].tolist(),
                mean=[row[band] for band in EMBEDDING_BANDS],
                signature=row["signature"].tolist(),
                score_scale=row["score_scale"],
            )
            for row in classes.to_dict(orient="records")
        ],
    )


# SCORES
def get_score_bound(codes: np.ndarray) -> float:
    """Find the score bound of the codes of one stage.

    Args:
        codes: The stage-1 means or the stage-2 codes (float32 array, codes × 64).

    Returns:
        The score bound.
    """
    # A query scaled to length 1 scores a code at most the code's own length (when both
    # point the same way), so the longest code bounds every score
    return float(np.linalg.norm(x=codes, axis=1).max())


def get_class_score_ranges(
    class_signatures: np.ndarray,
    stage1_means: np.ndarray,
    stage2_codes: np.ndarray,
    inverse_lengths: np.ndarray,
    code_pixel_counts: np.ndarray,
    stage2_bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Find each class's lowest and highest score over the pixels of the pixel counts.

    Args:
        class_signatures: Signature of each class (float64 array, classes × 64).
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        inverse_lengths: Inverse length of every code pair (float64 array, K1 × K2).
        code_pixel_counts: The area's pixels counted per packed ID and inverse length
            byte (structured array of CODE_PIXEL_COUNTS_DTYPE, one record per
            combination).
        stage2_bits: Number of lowest bits of a packed ID that hold the stage-2 code.

    Returns:
        score_mins: Lowest score of each class (float64 array, classes).
        score_maxs: Highest score of each class (float64 array, classes).
    """
    # Split each combination's packed ID into its two codes
    pixel_stage1_codes, pixel_stage2_codes = split_code_ids(
        packed_ids=code_pixel_counts["packed_id"], stage2_bits=stage2_bits
    )
    # Look up the exact inverse length of each combination's code pair
    pixel_inverse_lengths: np.ndarray = inverse_lengths[
        pixel_stage1_codes, pixel_stage2_codes
    ]
    # Score every stage-1 mean and stage-2 code under each class's signature
    # (classes × K1 and classes × K2)
    stage1_scores: np.ndarray = class_signatures @ stage1_means.T
    stage2_scores: np.ndarray = class_signatures @ stage2_codes.T
    score_mins: list[float] = []
    score_maxs: list[float] = []
    # Score the combinations one class at a time, since all classes at once would take
    # gigabytes for a large area
    for class_stage1_scores, class_stage2_scores in zip(
        stage1_scores, stage2_scores, strict=True
    ):
        # Add the scores of the two codes and multiply by the inverse length
        pixel_scores: np.ndarray = (
            class_stage1_scores[pixel_stage1_codes]
            + class_stage2_scores[pixel_stage2_codes]
        ) * pixel_inverse_lengths
        score_mins.append(float(pixel_scores.min()))
        score_maxs.append(float(pixel_scores.max()))
    return np.array(object=score_mins), np.array(object=score_maxs)


def write_class_scores(
    class_signatures: np.ndarray,
    stage1_means: np.ndarray,
    stage2_codes: np.ndarray,
    stage1_score_bound: float,
    stage2_score_bound: float,
    out_dir: Path,
) -> None:
    """Write the class scores of every class.

    Args:
        class_signatures: Signature of each class (float64 array, classes × 64).
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        stage1_score_bound: Score bound of the stage-1 codes.
        stage2_score_bound: Score bound of the stage-2 codes.
        out_dir: Folder for the files. Each class gets the file <class ID>.bin, which
            holds the score level of every stage-1 code and then of every stage-2 code
            (little-endian uint16 each).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for class_id, class_signature in enumerate(class_signatures):
        # Score every code against the class's signature, as the API scores a search
        encoded_stage1_scores, encoded_stage2_scores = encode_code_scores(
            stage1_means=stage1_means,
            stage2_codes=stage2_codes,
            stage1_score_bound=stage1_score_bound,
            stage2_score_bound=stage2_score_bound,
            query_vector=class_signature,
        )
        (out_dir / f"{class_id}.bin").write_bytes(
            data=encoded_stage1_scores + encoded_stage2_scores
        )


# CODE TILES
def get_inverse_lengths(
    stage1_means: np.ndarray, stage2_codes: np.ndarray
) -> np.ndarray:
    """Calculate the inverse length of every code pair.

    Args:
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).

    Returns:
        Inverse length of every code pair (float64 array, K1 × K2).
    """
    # Calculate the squared length of every pair (K1 × K2) as |m|² + 2 m·o + |o|² in
    # float64, without building the sums of all pairs (K1 × K2 × 64)
    means: np.ndarray = stage1_means.astype(dtype=np.float64)
    offsets: np.ndarray = stage2_codes.astype(dtype=np.float64)
    squared_lengths: np.ndarray = (
        np.sum(a=means**2, axis=1)[:, np.newaxis]
        + 2 * means @ offsets.T
        + np.sum(a=offsets**2, axis=1)[np.newaxis, :]
    )
    return 1 / np.sqrt(squared_lengths)


def pack_code_ids(codes: np.ndarray, stage2_bits: int) -> np.ndarray:
    """Pack the two codes of each pixel into one packed ID.

    Args:
        codes: Stage-1 and stage-2 code of each pixel, such as a tile's code grid
            (uint16 array, 2 × pixels in any shape).
        stage2_bits: Number of lowest bits that hold the stage-2 code.

    Returns:
        Packed ID of every pixel (uint32 array, pixels in the shape of one band).
    """
    # Shift the stage-1 code above the stage-2 bits and add the stage-2 code
    packed: np.ndarray = (codes[0].astype(dtype=np.uint32) << stage2_bits) + codes[1]
    return np.where(codes[0] == CODES_NODATA, NO_CODE_ID, packed).astype(
        dtype=np.uint32
    )


def get_inverse_length_bytes(
    codes: np.ndarray,
    inverse_lengths: np.ndarray,
    inverse_length_min: float,
    inverse_length_max: float,
) -> np.ndarray:
    """Encode the inverse length of each pixel's approximation as one byte.

    Pixels outside the area get the byte 0.

    Args:
        codes: Stage-1 and stage-2 code of each pixel, such as a tile's code grid
            (uint16 array, 2 × pixels in any shape).
        inverse_lengths: Inverse length of every code pair (float64 array, K1 × K2).
        inverse_length_min: Inverse length that becomes the byte 0.
        inverse_length_max: Inverse length that becomes the largest byte.

    Returns:
        Inverse length byte of every pixel (uint8 array, pixels in the shape of one
        band).
    """
    inside: np.ndarray = codes[0] != CODES_NODATA
    # Look up the inverse length of each inside pixel's code pair
    pixel_inverse_lengths: np.ndarray = inverse_lengths[
        codes[0][inside], codes[1][inside]
    ]
    # Map the release's range linearly onto the bytes from 0 to INVERSE_LENGTH_BYTE_MAX
    # and round to the nearest byte
    inverse_length_bytes: np.ndarray = np.zeros(shape=codes.shape[1:], dtype=np.uint8)
    inverse_length_bytes[inside] = np.round(
        (pixel_inverse_lengths - inverse_length_min)
        / (inverse_length_max - inverse_length_min)
        * INVERSE_LENGTH_BYTE_MAX
    )
    return inverse_length_bytes


def encode_code_tile(packed_ids: np.ndarray, inverse_length_bytes: np.ndarray) -> bytes:
    """Encode a code tile as a losslessly compressed RGBA PNG.

    Args:
        packed_ids: Packed ID of every pixel of the tile (uint32 array, rows × columns).
        inverse_length_bytes: Inverse length byte of every pixel of the tile (uint8
            array, rows × columns).

    Returns:
        The bytes of the PNG file.
    """
    # Split each packed ID into its high, middle and low byte, and add the inverse
    # length byte as the fourth (height × width × 4)
    rgba: np.ndarray = np.stack(
        arrays=[
            (packed_ids >> 16) & 255,
            (packed_ids >> 8) & 255,
            packed_ids & 255,
            inverse_length_bytes,
        ],
        axis=-1,
    ).astype(dtype=np.uint8)
    # Write the PNG into memory. Pillow adds no colour profile, and optimize finds the
    # smallest lossless compression
    buffer: BytesIO = BytesIO()
    Image.fromarray(obj=rgba).save(fp=buffer, format="PNG", optimize=True)
    return buffer.getvalue()


# TILE PYRAMID
def get_level_count(width: int, height: int) -> int:
    """Count the pyramid levels that the code raster needs.

    The coarsest level holds the whole raster in one code tile.

    Args:
        width: Width of the code raster in pixels.
        height: Height of the code raster in pixels.

    Returns:
        Number of pyramid levels.
    """
    # The raster is at least one tile wide, since export tiles are whole code tiles
    return math.ceil(math.log2(max(width, height) / CODE_TILE_SIZE_PX)) + 1


def read_tile_codes(source: Any, level: int, col: int, row: int) -> np.ndarray:
    """Read the code grid of one code tile of a pyramid level.

    Each tile pixel keeps the codes of one raster pixel in its block. That raster pixel
    lies just below and to the right of the block's centre. Tile pixels beyond the
    raster's edge count as outside the area.

    Args:
        source: The code raster opened with rasterio.
        level: Pyramid level of the tile.
        col: Column of the tile counted from 0 at the raster's west edge.
        row: Row of the tile counted from 0 at the raster's north edge.

    Returns:
        The tile's code grid (uint16 array, 2 × tile size × tile size).
    """
    # Read the raster window that the tile covers (CODE_TILE_SIZE_PX · 2^L pixels wide)
    # into the tile's size. Nearest-neighbour resampling keeps one pixel per block. The
    # boundless read fills the part beyond the raster's edge with the no-data value
    span: int = CODE_TILE_SIZE_PX * 2**level
    return source.read(
        window=Window.from_slices(
            rows=(row * span, (row + 1) * span), cols=(col * span, (col + 1) * span)
        ),
        out_shape=(2, CODE_TILE_SIZE_PX, CODE_TILE_SIZE_PX),
        resampling=Resampling.nearest,
        boundless=True,
        fill_value=CODES_NODATA,
    )


def write_code_tiles(
    codes_path: Path,
    level: int,
    stage2_bits: int,
    inverse_lengths: np.ndarray,
    inverse_length_min: float,
    inverse_length_max: float,
    out_dir: Path,
) -> list[tuple[int, int]]:
    """Write the code tiles of one pyramid level that hold pixels of the area.

    Args:
        codes_path: GeoTIFF of the area's code raster.
        level: Pyramid level of the tiles.
        stage2_bits: Number of lowest bits of a packed ID that hold the stage-2 code.
        inverse_lengths: Inverse length of every code pair (float64 array, K1 × K2).
        inverse_length_min: Inverse length that becomes the byte 0.
        inverse_length_max: Inverse length that becomes the largest byte.
        out_dir: Folder that receives the code tiles in one subfolder per level.

    Returns:
        Column and row of every written tile in row order (list of (column, row)
        tuples).
    """
    level_dir: Path = out_dir / str(level)
    level_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[tuple[int, int]] = []
    with rasterio.open(fp=codes_path) as source:
        # Cover the raster with tiles of CODE_TILE_SIZE_PX · 2^L raster pixels. The last
        # tiles reach beyond the raster's edge
        span: int = CODE_TILE_SIZE_PX * 2**level
        for row in range(math.ceil(source.height / span)):
            for col in range(math.ceil(source.width / span)):
                codes: np.ndarray = read_tile_codes(
                    source=source, level=level, col=col, row=row
                )
                # Skip tiles without a pixel of the area
                if np.all(codes[0] == CODES_NODATA):
                    continue
                png: bytes = encode_code_tile(
                    packed_ids=pack_code_ids(codes=codes, stage2_bits=stage2_bits),
                    inverse_length_bytes=get_inverse_length_bytes(
                        codes=codes,
                        inverse_lengths=inverse_lengths,
                        inverse_length_min=inverse_length_min,
                        inverse_length_max=inverse_length_max,
                    ),
                )
                (level_dir / f"{col}_{row}.png").write_bytes(data=png)
                tiles.append((col, row))
    return tiles


# CODE PIXEL COUNTS
def choose_code_pixel_counts_level(tiles: list[list[tuple[int, int]]]) -> int:
    """Return the finest pyramid level whose code tiles fit the counts' pixel budget.

    The tiles fit when they hold at most CODE_PIXEL_COUNTS_MAX_TILE_PIXELS pixels. If no
    level fits, the function returns the coarsest level.

    Args:
        tiles: Column and row of every code tile of each pyramid level from full
            resolution up (list per level of (column, row) tuples).

    Returns:
        Pyramid level at which to count the area's pixels.
    """
    for level, level_tiles in enumerate(tiles):
        # Count every pixel of the level's tiles, also those outside the area, so the
        # level follows from the tile list alone
        if len(level_tiles) * CODE_TILE_SIZE_PX**2 <= CODE_PIXEL_COUNTS_MAX_TILE_PIXELS:
            return level
    # The coarsest level holds the whole raster in one tile, so it is within the budget
    # unless CODE_PIXEL_COUNTS_MAX_TILE_PIXELS is set below one tile's pixels
    return len(tiles) - 1


def count_code_pixels(
    codes_path: Path,
    level: int,
    tiles: list[tuple[int, int]],
    stage2_bits: int,
    inverse_lengths: np.ndarray,
    inverse_length_min: float,
    inverse_length_max: float,
) -> np.ndarray:
    """Count the area's pixels per packed ID and inverse length byte in a level's tiles.

    Args:
        codes_path: GeoTIFF of the area's code raster.
        level: Pyramid level of the tiles.
        tiles: Column and row of every code tile of the level (list of (column, row)
            tuples).
        stage2_bits: Number of lowest bits of a packed ID that hold the stage-2 code.
        inverse_lengths: Inverse length of every code pair (float64 array, K1 × K2).
        inverse_length_min: Inverse length that becomes the byte 0.
        inverse_length_max: Inverse length that becomes the largest byte.

    Returns:
        The code pixel counts sorted by packed ID and then by inverse length byte
        (structured array of CODE_PIXEL_COUNTS_DTYPE, one record per combination).
    """
    tile_keys: list[np.ndarray] = []
    with rasterio.open(fp=codes_path) as source:
        for col, row in tiles:
            # Encode the tile's pixels as the code tile holds them
            codes: np.ndarray = read_tile_codes(
                source=source, level=level, col=col, row=row
            )
            packed_ids: np.ndarray = pack_code_ids(codes=codes, stage2_bits=stage2_bits)
            inverse_length_bytes: np.ndarray = get_inverse_length_bytes(
                codes=codes,
                inverse_lengths=inverse_lengths,
                inverse_length_min=inverse_length_min,
                inverse_length_max=inverse_length_max,
            )
            # Keep the pixels of the area
            is_in_area: np.ndarray = packed_ids != NO_CODE_ID
            # Join each pixel's packed ID and inverse length byte (8 bits) into one key,
            # since counting single numbers is 30 times faster than counting pairs
            tile_keys.append(
                packed_ids[is_in_area] << 8 | inverse_length_bytes[is_in_area]
            )
    # Count the pixels with each key
    keys, pixel_counts = np.unique(
        ar=np.concatenate(tile_keys, dtype=np.uint32), return_counts=True
    )
    # Split the keys back into the packed ID and the inverse length byte, one record
    # per combination
    code_pixel_counts: np.ndarray = np.empty(
        shape=len(keys), dtype=CODE_PIXEL_COUNTS_DTYPE
    )
    code_pixel_counts["packed_id"] = keys >> 8
    code_pixel_counts["inverse_length_byte"] = keys & 255
    code_pixel_counts["pixel_count"] = pixel_counts
    return code_pixel_counts


# LABELLED PIXELS
def encode_labelled_pixels(
    codes: np.ndarray,
    class_ids: np.ndarray,
    stage2_bits: int,
    inverse_lengths: np.ndarray,
    inverse_length_min: float,
    inverse_length_max: float,
) -> np.ndarray:
    """Encode the labelled pixels as records of their codes and their classes.

    A record holds the pixel's codes as a code tile holds them.

    Args:
        codes: Stage-1 and stage-2 code of each labelled pixel (uint16 array, 2 ×
            pixels).
        class_ids: Class ID of each labelled pixel in every label set, or NO_CLASS (int
            array, pixels × label sets).
        stage2_bits: Number of lowest bits of a packed ID that hold the stage-2 code.
        inverse_lengths: Inverse length of every code pair (float64 array, K1 × K2).
        inverse_length_min: Inverse length that becomes the byte 0.
        inverse_length_max: Inverse length that becomes the largest byte.

    Returns:
        The labelled pixels (structured array of get_labelled_pixels_dtype, one record
        per pixel).
    """
    labelled_pixels: np.ndarray = np.empty(
        shape=codes.shape[1],
        dtype=get_labelled_pixels_dtype(label_set_count=class_ids.shape[1]),
    )
    labelled_pixels["packed_id"] = pack_code_ids(codes=codes, stage2_bits=stage2_bits)
    labelled_pixels["inverse_length_byte"] = get_inverse_length_bytes(
        codes=codes,
        inverse_lengths=inverse_lengths,
        inverse_length_min=inverse_length_min,
        inverse_length_max=inverse_length_max,
    )
    labelled_pixels["class_ids"] = class_ids
    return labelled_pixels


def main() -> None:
    """Write the release of the area named on the command line.

    The stage reads the winner's code tables, code raster and area statistics from the
    area's codebook folder, the winner's split from the area's metrics, the class table
    and the evaluation classes from the area's labels folder, the label sets that the
    area config names, and the signature's alphas from params.yaml. It writes the
    codebook, the area statistics, the code tiles of every pyramid level, the code
    pixel counts, the area cloud, the class scores, the labels with each class's score
    range, mean, signature and score scale, the labelled pixels and the release
    metadata to the area's release folder.
    """
    # Read the area config from the command line
    config, _ = load_area_from_command_line(
        parser=argparse.ArgumentParser(description="Write one area's release files.")
    )
    codebook_dir: Path = CODEBOOK_DIR / config.id
    out_dir: Path = RELEASE_DIR / config.id
    out_dir.mkdir(parents=True, exist_ok=True)
    params: Params = load_params(overrides=config.overrides)

    # Read the winning codebook, the stage-1 means and the stage-2 codes in ID order
    # (K × 64)
    stage1_means: np.ndarray = pd.read_parquet(
        path=codebook_dir / STAGE1_CODES_FILE, columns=EMBEDDING_BANDS
    ).to_numpy()
    stage2_codes: np.ndarray = pd.read_parquet(
        path=codebook_dir / STAGE2_CODES_FILE, columns=EMBEDDING_BANDS
    ).to_numpy()
    # Read the winner's split of the ID bits, which a pixel's packed ID follows
    stage2_bits: int = json.loads(
        s=(EVALUATION_DIR / config.id / METRICS_FILE).read_text(encoding="utf-8")
    )["stage2_bits"]

    # Write the codebook
    write_codebook(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        path=out_dir / CODEBOOK_BIN_FILE,
    )

    # Write the area's mean and covariance
    with np.load(file=codebook_dir / AREA_STATISTICS_FILE) as area_statistics:
        area_mean: np.ndarray = area_statistics["area_mean"]
        covariance: np.ndarray = area_statistics["covariance"]
    write_area_statistics(
        area_mean=area_mean,
        covariance=covariance,
        path=out_dir / AREA_STATISTICS_BIN_FILE,
    )

    # Read the classes and their means in class ID order (classes × 64)
    classes: pd.DataFrame = pd.read_parquet(path=LABELS_DIR / config.id / CLASSES_FILE)
    class_means: np.ndarray = classes[EMBEDDING_BANDS].to_numpy()

    # Calculate the inverse length of every code pair. Its smallest and largest value
    # set the range of the code tiles' alpha byte
    inverse_lengths: np.ndarray = get_inverse_lengths(
        stage1_means=stage1_means, stage2_codes=stage2_codes
    )
    inverse_length_min: float = float(inverse_lengths.min())
    inverse_length_max: float = float(inverse_lengths.max())

    # Write the code tiles of every pyramid level, from full resolution (level 0) up
    with rasterio.open(fp=codebook_dir / CODES_FILE) as source:
        level_count: int = get_level_count(width=source.width, height=source.height)
    tiles: list[list[tuple[int, int]]] = [
        write_code_tiles(
            codes_path=codebook_dir / CODES_FILE,
            level=level,
            stage2_bits=stage2_bits,
            inverse_lengths=inverse_lengths,
            inverse_length_min=inverse_length_min,
            inverse_length_max=inverse_length_max,
            out_dir=out_dir / CODE_TILES_DIR,
        )
        for level in range(level_count)
    ]

    # Count the area's pixels at the finest level whose tiles fit the budget
    code_pixel_counts_level: int = choose_code_pixel_counts_level(tiles=tiles)
    code_pixel_counts: np.ndarray = count_code_pixels(
        codes_path=codebook_dir / CODES_FILE,
        level=code_pixel_counts_level,
        tiles=tiles[code_pixel_counts_level],
        stage2_bits=stage2_bits,
        inverse_lengths=inverse_lengths,
        inverse_length_min=inverse_length_min,
        inverse_length_max=inverse_length_max,
    )
    (out_dir / CODE_PIXEL_COUNTS_FILE).write_bytes(data=code_pixel_counts.tobytes())

    # Count the area's pixels of each code pair, each with the pair's exact inverse
    # length
    counted_stage1_codes, counted_stage2_codes = split_code_ids(
        packed_ids=code_pixel_counts["packed_id"], stage2_bits=stage2_bits
    )
    counted_pairs: CodePairs = count_code_pairs(
        stage1_codes=counted_stage1_codes,
        stage2_codes=counted_stage2_codes,
        inverse_lengths=inverse_lengths[counted_stage1_codes, counted_stage2_codes],
        pixel_counts=code_pixel_counts["pixel_count"].astype(dtype=np.int64),
        stage2_count=len(stage2_codes),
    )
    # Fit the cloud axes to the area's pixels and write every code's position along
    # them. The fitted axes are the area's own principal axes, so they need no
    # reference axes to point the way every cloud of the API points.
    area_pca: PCA = fit_pca(
        stage1_means=stage1_means, stage2_codes=stage2_codes, pairs=counted_pairs
    )
    area_cloud: CloudPositions = get_cloud_positions(
        pca=area_pca,
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        pairs=counted_pairs,
    )
    (out_dir / AREA_CLOUD_FILE).write_bytes(data=area_cloud.code_positions.tobytes())

    # Find each class's signature from its mean, as the labels stage finds it
    class_signatures: np.ndarray = get_signature(
        selection_mean=class_means,
        area_mean=area_mean,
        signature_matrix=get_signature_matrix(
            covariance=covariance, alpha=params.signature.class_alpha
        ),
    )
    # Find each class's score range over the counted pixels
    classes["score_min"], classes["score_max"] = get_class_score_ranges(
        class_signatures=class_signatures,
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        inverse_lengths=inverse_lengths,
        code_pixel_counts=code_pixel_counts,
        stage2_bits=stage2_bits,
    )
    # Write each class's own search as the web page receives it, and keep each class's
    # signature and score scale for the labels
    stage1_score_bound: float = get_score_bound(codes=stage1_means)
    stage2_score_bound: float = get_score_bound(codes=stage2_codes)
    write_class_scores(
        class_signatures=class_signatures,
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        stage1_score_bound=stage1_score_bound,
        stage2_score_bound=stage2_score_bound,
        out_dir=out_dir / CLASS_SCORES_DIR,
    )
    classes["signature"] = list(class_signatures)
    classes["score_scale"] = [
        get_search_scale(
            stage1_means=stage1_means,
            stage2_codes=stage2_codes,
            stage1_score_bound=stage1_score_bound,
            stage2_score_bound=stage2_score_bound,
            query_vector=class_signature,
        )
        for class_signature in class_signatures
    ]
    # Write the label sets and classes as JSON. The label sets are named by their YAML
    # file, as in the labels stage
    labels: ReleaseLabels = build_release_labels(
        classes=classes,
        label_sets={path.stem: load_label_set(path=path) for path in config.labels},
    )
    (out_dir / RELEASE_LABELS_FILE).write_text(
        data=labels.model_dump_json(), encoding="utf-8"
    )

    # Draw the labelled pixels from the evaluation pixels, which no class mean includes,
    # or keep all of them in an area with fewer
    evaluation_classes: pd.DataFrame = pd.read_parquet(
        path=LABELS_DIR / config.id / EVALUATION_CLASSES_FILE
    )
    labelled: pd.DataFrame = evaluation_classes.sample(
        n=min(LABELLED_PIXELS_COUNT, len(evaluation_classes)), random_state=RELEASE_SEED
    )
    # Write their codes as the code tiles hold them, and their class IDs with one per
    # label set in the labels file's order
    labelled_pixels: np.ndarray = encode_labelled_pixels(
        codes=labelled[["stage1_code", "stage2_code"]].to_numpy().T,
        class_ids=labelled[
            [label_set.id for label_set in labels.label_sets]
        ].to_numpy(),
        stage2_bits=stage2_bits,
        inverse_lengths=inverse_lengths,
        inverse_length_min=inverse_length_min,
        inverse_length_max=inverse_length_max,
    )
    (out_dir / LABELLED_PIXELS_FILE).write_bytes(data=labelled_pixels.tobytes())

    # Write the metadata as compact JSON, since it lists every tile of every level
    metadata: ReleaseMetadata = build_metadata(
        codes_path=codebook_dir / CODES_FILE,
        stage1_codes=len(stage1_means),
        stage2_codes=len(stage2_codes),
        stage2_bits=stage2_bits,
        tiles=tiles,
        inverse_length_min=inverse_length_min,
        inverse_length_max=inverse_length_max,
        stage1_score_bound=stage1_score_bound,
        stage2_score_bound=stage2_score_bound,
        class_signature_alpha=params.signature.class_alpha,
        ground_signature_alpha=params.signature.ground_alpha,
        code_pixel_counts_level=code_pixel_counts_level,
        size_bytes=get_release_size(release_dir=out_dir),
        cloud_centre=area_cloud.centre.tolist(),
    )
    (out_dir / RELEASE_METADATA_FILE).write_text(
        data=metadata.model_dump_json(), encoding="utf-8"
    )
    print(
        f"Wrote the metadata, a codebook of {metadata.stage1_codes} stage-1 and "
        f"{metadata.stage2_codes} stage-2 codes, {len(labels.classes)} classes and "
        f"{sum(map(len, tiles))} code tiles on {level_count} levels to {out_dir}, "
        f"{metadata.size_bytes / 1e6:.0f} MB in all",
        flush=True,
    )


if __name__ == "__main__":
    main()
