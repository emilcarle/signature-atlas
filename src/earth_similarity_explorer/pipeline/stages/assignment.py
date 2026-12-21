"""The assignment stage that gives every pixel its codes in the winning codebook.

The stage chooses the winner among the runs of the sweep. It gives every pixel of the
area the pair of codes whose approximation is most similar to the pixel. An HNSW graph
finds each pixel's stage-1 candidates, and every candidate gets its exact stage-2 code.
Last, the stage writes the area statistics, which every search's signature starts from.

Terms:
    HNSW graph: An index that finds similar vectors quickly without comparing every
        pair.
    code grid: The codes of the pixels of a raster as a uint16 array (2 × rows ×
        columns). The first band holds the stage-1 codes and the second band holds the
        stage-2 codes. Pixels outside the area hold CODES_NODATA in both bands.

Terms of the codebook are defined in pipeline.codebook, those of the scoring in
pipeline.scoring, those of the sweep in pipeline.stages.training and those of the
release in shared.release.

Run from the project root with
    uv run python -m earth_similarity_explorer.pipeline.stages.assignment <area id>
"""

import argparse
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Polygon

from earth_similarity_explorer.pipeline.boundary import (
    define_tile_extent,
    define_utm_epsg,
    load_boundary,
)
from earth_similarity_explorer.pipeline.codebook import (
    Codebook,
    find_pixel_codes,
    load_codebook,
)
from earth_similarity_explorer.pipeline.config import load_area_from_command_line
from earth_similarity_explorer.pipeline.embeddings import (
    decode_tile,
    get_inside_mask,
    list_tile_dirs,
    read_tile,
)
from earth_similarity_explorer.pipeline.params import Params, load_params
from earth_similarity_explorer.pipeline.scoring import (
    get_best_model,
)
from earth_similarity_explorer.settings import (
    AREA_STATISTICS_CHUNK_PAIRS,
    AREA_STATISTICS_FILE,
    CODEBOOK_DIR,
    CODES_BANDS,
    CODES_FILE,
    CODES_GEOTIFF_OPTIONS,
    CODES_NODATA,
    EMBEDDING_BANDS,
    EMBEDDING_PIXEL_SIZE_M,
    HNSW_BUILD_CANDIDATES,
    HNSW_LINKS,
    HNSW_SEARCH_CANDIDATES,
    RUN_CODEBOOKS_DIR,
    RUNS_FILE,
    STAGE1_CODES_FILE,
    STAGE2_CODES_FILE,
    TRAINING_DIR,
)


# PIXEL CODES
def build_stage1_graph(stage1_codes: np.ndarray) -> Any:
    """Build an HNSW graph that finds stage-1 codes by cosine similarity.

    Args:
        stage1_codes: Stage-1 codes (float32 array, K1 × 64).

    Returns:
        FAISS HNSW index over the stage-1 codes.
    """
    # Link the codes by cosine similarity (the inner product of unit vectors)
    graph: Any = faiss.IndexHNSWFlat(
        stage1_codes.shape[1], HNSW_LINKS, faiss.METRIC_INNER_PRODUCT
    )
    graph.hnsw.efConstruction = HNSW_BUILD_CANDIDATES
    graph.add(x=np.ascontiguousarray(a=stage1_codes, dtype=np.float32))
    graph.hnsw.efSearch = HNSW_SEARCH_CANDIDATES
    return graph


def find_tile_codes(
    stored: np.ndarray, codebook: Codebook, stage1_graph: Any
) -> np.ndarray:
    """Find the stage-1 code and the stage-2 code of every pixel of one export tile.

    Args:
        stored: Stored values of the tile (int8 array, 64 × rows × columns).
        codebook: The winning codebook (Codebook).
        stage1_graph: HNSW graph over the stage-1 codes from build_stage1_graph.

    Returns:
        The tile's code grid (uint16 array, 2 × rows × columns).
    """
    # Find the codes of the pixels inside the area, in row-major order
    stage1_ids, stage2_ids = find_pixel_codes(
        vectors=decode_tile(stored=stored), codebook=codebook, stage1_graph=stage1_graph
    )
    # Place them on the tile's raster, which keeps the no-data value outside the area
    inside: np.ndarray = get_inside_mask(stored=stored)
    codes: np.ndarray = np.full(
        shape=(2, *inside.shape), fill_value=CODES_NODATA, dtype=np.uint16
    )
    codes[0][inside] = stage1_ids
    codes[1][inside] = stage2_ids
    return codes


# CODE TABLES
def build_code_tables(
    codebook: Codebook, codes: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the table of the stage-1 codes and the table of the stage-2 codes.

    A row's position is its code's ID. A code's pixel count is the number of pixels
    inside the area that have this code.

    Args:
        codebook: The winning codebook (Codebook).
        codes: The area's code grid (uint16 array, 2 × rows × columns).

    Returns:
        stage1_table: Table with one row per stage-1 code and the columns pixel_count
            (int64), homogeneity (float32) and A00 to A63 (float32 values of the code's
            mean). The homogeneity is the length of the code's mean. It is 1 when all
            training pixels of the code are alike and lower when they differ.
        stage2_table: Table with one row per stage-2 code and the columns pixel_count
            (int64) and A00 to A63 (float32 values of the code).
    """
    # Count the pixels of each code in the area's code raster
    inside: np.ndarray = codes[0] != CODES_NODATA
    stage1_counts: np.ndarray = np.bincount(
        codes[0][inside], minlength=len(codebook.stage1_means)
    )
    stage2_counts: np.ndarray = np.bincount(
        codes[1][inside], minlength=len(codebook.stage2_codes)
    )
    # The length of a stage-1 mean is 1 when all its training pixels are alike and
    # lower when they differ (its homogeneity)
    homogeneity: np.ndarray = np.linalg.norm(x=codebook.stage1_means, axis=1)
    # One column per band (A00 to A63) for the stage-1 means and the stage-2 offsets
    stage1_table: pd.DataFrame = pd.DataFrame(
        data={
            "pixel_count": stage1_counts,
            "homogeneity": homogeneity,
            **{
                band: codebook.stage1_means[:, i]
                for i, band in enumerate(iterable=EMBEDDING_BANDS)
            },
        }
    )
    stage2_table: pd.DataFrame = pd.DataFrame(
        data={
            "pixel_count": stage2_counts,
            **{
                band: codebook.stage2_codes[:, i]
                for i, band in enumerate(iterable=EMBEDDING_BANDS)
            },
        }
    )
    return stage1_table, stage2_table


# AREA STATISTICS
def get_area_statistics(
    codes: np.ndarray, codebook: Codebook
) -> tuple[np.ndarray, np.ndarray]:
    """Get the mean and covariance of the approximations of all the area's pixels.

    Args:
        codes: The area's code grid (uint16 array, 2 × rows × columns).
        codebook: The winning codebook (Codebook).

    Returns:
        area_mean: Mean of the pixels' approximations (float64 array, 64).
        covariance: Covariance of the pixels' approximations (float64 array, 64 × 64).
    """
    # Number each code pair as stage-1 code × K2 + stage-2 code and count its pixels
    # inside the area (K1 × K2 counts)
    inside: np.ndarray = codes[0] != CODES_NODATA
    stage2_count: int = len(codebook.stage2_codes)
    pixels_per_pair: np.ndarray = np.bincount(
        codes[0][inside].astype(np.int64) * stage2_count + codes[1][inside],
        minlength=len(codebook.stage1_means) * stage2_count,
    )
    # Keep the pairs that at least one pixel uses
    pair_numbers: np.ndarray = np.flatnonzero(pixels_per_pair)
    # Add up the approximations and their outer products, weighted by each pair's
    # pixels, for AREA_STATISTICS_CHUNK_PAIRS pairs at a time
    approximation_sum: np.ndarray = np.zeros(shape=len(EMBEDDING_BANDS))
    outer_product_sum: np.ndarray = np.zeros(
        shape=(len(EMBEDDING_BANDS), len(EMBEDDING_BANDS))
    )
    for start in range(0, len(pair_numbers), AREA_STATISTICS_CHUNK_PAIRS):
        chunk: np.ndarray = pair_numbers[start : start + AREA_STATISTICS_CHUNK_PAIRS]
        # Split each pair number back into its stage-1 code and stage-2 code
        stage1_ids, stage2_ids = np.divmod(chunk, stage2_count)
        # Add each pair's stage-2 code to its stage-1 mean and scale the sum to unit
        # length (float64, pairs × 64)
        approximations: np.ndarray = codebook.stage1_means[stage1_ids].astype(
            np.float64
        ) + codebook.stage2_codes[stage2_ids].astype(np.float64)
        approximations /= np.linalg.norm(x=approximations, axis=1, keepdims=True)
        weights: np.ndarray = pixels_per_pair[chunk].astype(np.float64)
        approximation_sum += weights @ approximations
        outer_product_sum += (approximations * weights[:, None]).T @ approximations
    # Calculate the mean (64) and the covariance (64 × 64) from the sums over all pixels
    pixel_count: int = int(pixels_per_pair.sum())
    area_mean: np.ndarray = approximation_sum / pixel_count
    covariance: np.ndarray = outer_product_sum / pixel_count - np.outer(
        a=area_mean, b=area_mean
    )
    return area_mean, covariance


# CODE RASTER
def write_codes(codes: np.ndarray, transform: Any, crs: Any, path: Path) -> None:
    """Write the area's code grid as a GeoTIFF.

    Args:
        codes: The area's code grid (uint16 array, 2 × rows × columns).
        transform: Transform from pixel column and row to UTM metres (rasterio Affine).
        crs: The area's UTM zone as an EPSG code (str).
        path: GeoTIFF to write with the band names CODES_BANDS and the no-data value
            CODES_NODATA.
    """
    with rasterio.open(
        fp=path,
        mode="w",
        driver="GTiff",
        width=codes.shape[2],
        height=codes.shape[1],
        count=codes.shape[0],
        dtype="uint16",
        crs=crs,
        transform=transform,
        nodata=CODES_NODATA,
        **CODES_GEOTIFF_OPTIONS,
    ) as destination:
        destination.write(codes)
        destination.descriptions = CODES_BANDS


def main() -> None:
    """Choose the winner of the area named on the command line and assign its pixels.

    The stage gives every pixel of the area its codes, tile by tile. It writes three
    kinds of files to the area's codebook folder. These are the code raster (GeoTIFF),
    the two code tables (Parquet) and the area statistics (NumPy archive with the arrays
    area_mean and covariance).
    """
    # Read the area config from the command line
    config, _ = load_area_from_command_line(
        parser=argparse.ArgumentParser(
            description="Choose one area's winning codebook and assign its pixels."
        )
    )
    area_id: str = config.id
    params: Params = load_params(overrides=config.overrides)
    out_dir: Path = CODEBOOK_DIR / area_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Choose the winner among the training runs and load its codebook
    runs: pd.DataFrame = pd.read_csv(
        filepath_or_buffer=TRAINING_DIR / area_id / RUNS_FILE
    )
    winner: pd.Series = get_best_model(runs=runs)
    codebook: Codebook = load_codebook(
        path=TRAINING_DIR / area_id / RUN_CODEBOOKS_DIR / f"{winner['run']}.npz"
    )
    stage1_graph: Any = build_stage1_graph(stage1_codes=codebook.stage1_codes)
    print(
        f"Winner {winner['run']} with relative approximation error "
        f"{winner['relative_approximation_error']:.3f}",
        flush=True,
    )

    # Get the area's UTM zone and the extent of its tiles as the export defined them
    boundary: Polygon | MultiPolygon = load_boundary(path=config.boundary)
    crs: str = define_utm_epsg(boundary=boundary)
    west, south, east, north = define_tile_extent(
        boundary=boundary, crs=crs, tile_size_m=params.export.tile_size_m
    )
    # Create the area's code raster over that extent, with no-data where no tile has
    # pixels
    transform: Any = from_origin(
        west=west,
        north=north,
        xsize=EMBEDDING_PIXEL_SIZE_M,
        ysize=EMBEDDING_PIXEL_SIZE_M,
    )
    width: int = (east - west) // EMBEDDING_PIXEL_SIZE_M
    height: int = (north - south) // EMBEDDING_PIXEL_SIZE_M
    codes: np.ndarray = np.full(
        shape=(2, height, width), fill_value=CODES_NODATA, dtype=np.uint16
    )
    # Give each tile's pixels their codes and place them by the offset of the tile's
    # north-west corner (in pixels)
    for tile_dir in list_tile_dirs(area_id=area_id):
        start: float = time.perf_counter()
        stored, tile_transform = read_tile(tile_dir=tile_dir)
        tile_codes: np.ndarray = find_tile_codes(
            stored=stored, codebook=codebook, stage1_graph=stage1_graph
        )
        row: int = round((transform.f - tile_transform.f) / EMBEDDING_PIXEL_SIZE_M)
        col: int = round((tile_transform.c - transform.c) / EMBEDDING_PIXEL_SIZE_M)
        codes[:, row : row + stored.shape[1], col : col + stored.shape[2]] = tile_codes
        print(f"{tile_dir.name} in {time.perf_counter() - start:.1f} s", flush=True)

    path: Path = out_dir / CODES_FILE
    write_codes(codes=codes, transform=transform, crs=crs, path=path)
    print(f"Wrote {width} × {height} pixels to {path}", flush=True)

    # Write the codebook as two tables, without pandas' index because the row number is
    # the ID
    stage1_table, stage2_table = build_code_tables(codebook=codebook, codes=codes)
    stage1_table.to_parquet(path=out_dir / STAGE1_CODES_FILE, index=False)
    stage2_table.to_parquet(path=out_dir / STAGE2_CODES_FILE, index=False)
    print(
        f"Wrote {len(stage1_table)} stage-1 and {len(stage2_table)} stage-2 codes "
        f"to {out_dir}",
        flush=True,
    )

    # Write the mean and covariance of the approximations of all the area's pixels
    area_mean, covariance = get_area_statistics(codes=codes, codebook=codebook)
    np.savez(
        file=out_dir / AREA_STATISTICS_FILE, area_mean=area_mean, covariance=covariance
    )
    print(
        f"Wrote the area statistics, with a mean variance per band of "
        f"{np.trace(a=covariance) / len(covariance):.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
