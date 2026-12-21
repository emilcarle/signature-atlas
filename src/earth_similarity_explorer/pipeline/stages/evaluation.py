"""The evaluation stage that scores the winner of the sweep.

The stage chooses the winner again from the runs table. It takes the winner's settings
and its errors in the rarity bands as the sweep measured them. It adds the scan
codebook's error in each band, the explained variance of the code raster's
approximations and the HNSW agreement. The release stage reads the winner's split from
these metrics.

The stage then scores the label classes. Each class's mean approximation gives two
queries, its signature and its cosine query. Both rank the evaluation pixels in a raw
search and in a codebook search, whose best F1, class retrieval ratio and overlap shares
the stage compares. Both searches are also scored with the signature at every alpha
of a small grid.

Last, the stage scores how well a single place finds its class. Each class gets pixel
queries and patch queries around evaluation pixels drawn at random. Each query ranks the
scored pixels in a codebook search, by cosine similarity and by the signature at every
alpha of a second grid.

Terms:
    HNSW agreement: The share of the evaluation pixels whose stage-1 code in the code
        raster is the one that exact search over the stage-1 codes finds.
    cosine query: A class's mean approximation scaled to unit length. A pixel's score
        is the cosine similarity of the pixel and the class's mean.
    similarity: How a class's query is built, either signature or cosine.
    pixel query: The approximation of one evaluation pixel of a class.
    patch query: The mean approximation of a class's pixels in a square window around
        one evaluation pixel of the class.
    scored pixels: The evaluation pixels that the pixel and patch queries rank. The
        query pixels come from the other evaluation pixels.
    area-weighted F1: The mean of the classes' best F1s, in which each class counts by
        its share of the evaluation pixels.

Terms of the codebook are defined in pipeline.codebook, those of the scoring in
pipeline.scoring, those of the pixels in pipeline.embeddings, those of the label sets in
pipeline.label_sets, those of the sampling
in pipeline.stages.sampling, those of the sweep in pipeline.stages.training, those of
the code raster and the signature in shared.release and those of the classes in
pipeline.stages.labels.

Run from the project root with
    uv run python -m earth_similarity_explorer.pipeline.stages.evaluation <area id>
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from earth_similarity_explorer.pipeline.codebook import (
    Codebook,
    find_pixel_codes,
    get_pixel_errors,
    load_codebook,
)
from earth_similarity_explorer.pipeline.config import load_area_from_command_line
from earth_similarity_explorer.pipeline.embeddings import (
    decode_vectors,
    get_inside_mask,
    get_pixel_offsets,
    get_tile_window,
    list_tile_dirs,
    read_tile,
)
from earth_similarity_explorer.pipeline.label_sets import (
    LabelSet,
    load_label_set,
    read_window_classes,
)
from earth_similarity_explorer.pipeline.params import Params, load_params
from earth_similarity_explorer.pipeline.scoring import (
    get_best_model,
    get_class_quality,
    get_class_retrieval_interval,
    get_explained_variance,
    get_overlap_shares,
    get_rarity_bands,
)
from earth_similarity_explorer.settings import (
    AREA_STATISTICS_FILE,
    CLASS_SCORES_FILE,
    CLASSES_FILE,
    CODEBOOK_DIR,
    CODES_FILE,
    CODES_NODATA,
    EMBEDDING_BANDS,
    EVALUATION_CLASSES_FILE,
    EVALUATION_DIR,
    EVALUATION_PIXELS_FILE,
    EVALUATION_SEED,
    LABELS_DIR,
    METRICS_FILE,
    QUERY_SCORES_FILE,
    RUN_CODEBOOKS_DIR,
    RUNS_FILE,
    SAMPLES_DIR,
    TRAINING_DIR,
)
from earth_similarity_explorer.shared.release import get_signature, get_signature_matrix


# CODE RASTER
def read_pixel_codes(
    pixel_ids: np.ndarray, tile_dirs: list[Path], offsets: np.ndarray, codes_path: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Read the codes that the code raster gives the pixels with the given IDs.

    Each export tile is read once and only if it holds one of the pixels.

    Args:
        pixel_ids: IDs of the pixels in any order (int64 array, pixels).
        tile_dirs: Folders of the area's export tiles in the order of list_tile_dirs.
        offsets: First pixel ID of each tile and the area's pixel count from
            get_pixel_offsets (int64 array, tiles + 1).
        codes_path: The area's code raster (GeoTIFF).

    Returns:
        stage1_ids: Stage-1 code of each pixel in the order of pixel_ids (int64 array,
            pixels).
        stage2_ids: Stage-2 code of each pixel in the same order (int64 array, pixels).
    """
    codes: np.ndarray = np.empty(shape=(2, len(pixel_ids)), dtype=np.int64)
    # Sort the IDs, so the pixels of each tile form one run
    order: np.ndarray = np.argsort(a=pixel_ids)
    sorted_ids: np.ndarray = pixel_ids[order]
    with rasterio.open(fp=codes_path) as source:
        for tile, tile_dir in enumerate(tile_dirs):
            # Find the run of this tile's pixels and skip tiles without any
            start, stop = np.searchsorted(
                a=sorted_ids, v=[offsets[tile], offsets[tile + 1]]
            )
            if start == stop:
                continue
            # Read the first band alone, which is enough to find the pixels inside
            stored, tile_transform = read_tile(tile_dir=tile_dir, indexes=[1])
            # Read the tile's part of the code raster
            window: Window = get_tile_window(
                area_transform=source.transform,
                tile_transform=tile_transform,
                tile_shape=stored.shape[1:],
            )
            # Keep the codes of the pixels inside the area, in pixel ID order (2 ×
            # the tile's pixels)
            tile_codes: np.ndarray = source.read(window=window)[
                :, get_inside_mask(stored=stored)
            ]
            # Subtract the tile's first ID to index its inside pixels
            local: np.ndarray = sorted_ids[start:stop] - offsets[tile]
            codes[:, order[start:stop]] = tile_codes[:, local]
    return codes[0], codes[1]


# CLASS SEARCHES
def get_class_search_scores(
    queries: np.ndarray,
    vectors: np.ndarray,
    approximations: np.ndarray,
    class_masks: np.ndarray,
) -> pd.DataFrame:
    """Score how well the raw and the codebook search find each class from its query.

    Each search retrieves the pixels at or above the threshold of its own best F1.

    Args:
        queries: Query of each class (float64 array, classes × 64).
        vectors: Unit vectors of the evaluation pixels (float32 array, pixels × 64).
        approximations: Approximation of each evaluation pixel (float32 array, pixels ×
            64).
        class_masks: Whether each evaluation pixel belongs to each class (bool array,
            classes × pixels).

    Returns:
        Table with one row per class and the columns raw_best_f1, codebook_best_f1,
        class_retrieval_ratio, same_share, raw_only_share and codebook_only_share
        (float64).
    """
    class_rows: list[dict[str, float]] = []
    for query, is_class in zip(queries, class_masks, strict=True):
        # Score the evaluation pixels by the query, the raw search by their unit vectors
        # and the codebook search by their approximations
        raw_scores: np.ndarray = vectors @ query
        codebook_scores: np.ndarray = approximations @ query
        # Find each search's best F1 and the threshold where it is reached
        raw_best_f1, _, _, raw_threshold = get_class_quality(
            scores=raw_scores, is_class=is_class
        )
        codebook_best_f1, _, _, codebook_threshold = get_class_quality(
            scores=codebook_scores, is_class=is_class
        )
        class_rows.append(
            {
                "raw_best_f1": raw_best_f1,
                "codebook_best_f1": codebook_best_f1,
                # Divide the codebook search's best F1 by the raw search's, capped at 1
                "class_retrieval_ratio": min(codebook_best_f1 / raw_best_f1, 1),
                # Compare the pixels that both searches retrieve at their thresholds
                **get_overlap_shares(
                    raw_retrieved=raw_scores >= raw_threshold,
                    codebook_retrieved=codebook_scores >= codebook_threshold,
                ),
            }
        )
    return pd.DataFrame(data=class_rows)


def get_label_set_metrics(
    class_search_scores: pd.DataFrame,
    resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Summarize how well both searches find the classes of one label set.

    Args:
        class_search_scores: Scores of the classes of one label set with one
            similarity from get_class_search_scores (table with one row per class).
        resamples: Number of resamples for the confidence interval of C.
        confidence: Share of the resampled scores inside the interval (0 to 1).
        rng: Random generator that draws the resamples (numpy Generator).

    Returns:
        The label set's metrics as a dict with the keys median_raw_best_f1,
        median_codebook_best_f1, class_retrieval_score, class_retrieval_low and
        class_retrieval_high.
    """
    ratios: np.ndarray = class_search_scores["class_retrieval_ratio"].to_numpy()
    low, high = get_class_retrieval_interval(
        class_retrieval_ratios=ratios,
        resamples=resamples,
        confidence=confidence,
        rng=rng,
    )
    return {
        "median_raw_best_f1": float(class_search_scores["raw_best_f1"].median()),
        "median_codebook_best_f1": float(
            class_search_scores["codebook_best_f1"].median()
        ),
        "class_retrieval_score": float(ratios.mean()),
        "class_retrieval_low": low,
        "class_retrieval_high": high,
    }


# PIXEL AND PATCH QUERIES
def draw_query_pixels(
    class_masks: np.ndarray,
    is_scored: np.ndarray,
    queries_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the query pixels of every class from the evaluation pixels not scored.

    A class gets query pixels only if the scored pixels and the other evaluation pixels
    each hold at least queries_per_class of its pixels.

    Args:
        class_masks: Whether each evaluation pixel belongs to each class (bool array,
            classes × pixels).
        is_scored: Whether each evaluation pixel is a scored pixel (bool array, pixels).
        queries_per_class: Number of query pixels per class.
        rng: Random generator that draws the query pixels (numpy Generator).

    Returns:
        query_class_ids: Class ID of each query pixel (int64 array, query pixels).
        query_pixels: Position of each query pixel among the evaluation pixels (int64
            array, query pixels).
    """
    query_class_ids: list[np.ndarray] = []
    query_pixels: list[np.ndarray] = []
    for class_id, is_class in enumerate(class_masks):
        candidates: np.ndarray = np.flatnonzero(is_class & ~is_scored)
        # Skip a class with too few pixels to draw its queries from or to score them
        if min(len(candidates), int(np.sum(is_class & is_scored))) < queries_per_class:
            continue
        query_pixels.append(
            rng.choice(a=candidates, size=queries_per_class, replace=False)
        )
        query_class_ids.append(np.full(shape=queries_per_class, fill_value=class_id))
    return np.concatenate(query_class_ids), np.concatenate(query_pixels)


def find_pixel_positions(
    pixel_ids: np.ndarray,
    tile_dirs: list[Path],
    offsets: np.ndarray,
    area_transform: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the row and column at which each pixel lies in the code raster.

    Args:
        pixel_ids: IDs of the pixels in any order (int64 array, pixels).
        tile_dirs: Folders of the area's export tiles in the order of list_tile_dirs.
        offsets: First pixel ID of each tile and the area's pixel count from
            get_pixel_offsets (int64 array, tiles + 1).
        area_transform: Transform of the code raster (rasterio Affine).

    Returns:
        rows: Row of each pixel in the order of pixel_ids (int64 array, pixels).
        cols: Column of each pixel in the same order (int64 array, pixels).
    """
    rows: np.ndarray = np.empty(shape=len(pixel_ids), dtype=np.int64)
    cols: np.ndarray = np.empty(shape=len(pixel_ids), dtype=np.int64)
    for tile, tile_dir in enumerate(tile_dirs):
        # Find the pixels of this tile and skip tiles without any
        is_in_tile: np.ndarray = (pixel_ids >= offsets[tile]) & (
            pixel_ids < offsets[tile + 1]
        )
        if not is_in_tile.any():
            continue
        # Read the first band alone, which is enough to find the pixels inside
        stored, tile_transform = read_tile(tile_dir=tile_dir, indexes=[1])
        window: Window = get_tile_window(
            area_transform=area_transform,
            tile_transform=tile_transform,
            tile_shape=stored.shape[1:],
        )
        # List the row and column of the tile's inside pixels row by row, which is
        # their pixel ID order, and pick each pixel's entry by its ID within the tile
        inside_rows, inside_cols = np.nonzero(get_inside_mask(stored=stored))
        local: np.ndarray = pixel_ids[is_in_tile] - offsets[tile]
        # Shift the positions by the tile's place in the code raster
        rows[is_in_tile] = window.row_off + inside_rows[local]
        cols[is_in_tile] = window.col_off + inside_cols[local]
    return rows, cols


def read_patch_query(
    source: Any,
    label_set_path: Path,
    label_set: LabelSet,
    class_index: int,
    row: int,
    col: int,
    radius: int,
    codebook: Codebook,
) -> np.ndarray:
    """Read the patch query of a class around one pixel of the class.

    The window's pixels beyond the code raster's edges or outside the area don't count.

    Args:
        source: The open code raster (rasterio dataset).
        label_set_path: YAML file of the class's label set.
        label_set: The class's label set (LabelSet).
        class_index: The class's class index in its label set.
        row: Row of the pixel in the code raster.
        col: Column of the pixel in the code raster.
        radius: Pixels from the pixel to each edge of the square window.
        codebook: The codebook that the code raster's codes belong to (Codebook).

    Returns:
        The patch query (float64 array, 64).
    """
    # Read the codes of the square window around the pixel, with CODES_NODATA beyond
    # the raster's edges (2 × side × side)
    window: Window = Window.from_slices(
        rows=(row - radius, row + radius + 1),
        cols=(col - radius, col + radius + 1),
        boundless=True,
    )
    stage1_ids, stage2_ids = source.read(
        window=window, boundless=True, fill_value=CODES_NODATA
    )
    # Find the class of every pixel of the window in the label set's map
    window_classes: np.ndarray = read_window_classes(
        path=label_set_path,
        label_set=label_set,
        crs=source.crs.to_string(),
        transform=source.window_transform(window),
        shape=stage1_ids.shape,
    )
    # Keep the window's pixels of the class that lie inside the area
    is_patch: np.ndarray = (window_classes == class_index) & (
        stage1_ids != CODES_NODATA
    )
    # Add each kept pixel's stage-2 code to its stage-1 mean and scale the sum to unit
    # length (pixels × 64)
    approximations: np.ndarray = (
        codebook.stage1_means[stage1_ids[is_patch]]
        + codebook.stage2_codes[stage2_ids[is_patch]]
    )
    approximations /= np.linalg.norm(x=approximations, axis=1, keepdims=True)
    # Average the approximations in float64 (64)
    return approximations.mean(axis=0, dtype=np.float64)


def get_query_best_f1s(
    queries: np.ndarray,
    query_class_ids: np.ndarray,
    approximations: np.ndarray,
    class_masks: np.ndarray,
) -> np.ndarray:
    """Find the best F1 of the codebook search from each query for the query's class.

    Args:
        queries: Query of each search (float64 array, queries × 64).
        query_class_ids: Class ID of each query (int64 array, queries).
        approximations: Approximation of each scored pixel (float32 array, pixels × 64).
        class_masks: Whether each scored pixel belongs to each class (bool array,
            classes × pixels).

    Returns:
        The best F1 of each query (float64 array, queries).
    """
    return np.array(
        object=[
            get_class_quality(
                scores=approximations @ query, is_class=class_masks[class_id]
            )[0]
            for query, class_id in zip(queries, query_class_ids, strict=True)
        ]
    )


def get_query_metrics(query_scores: pd.DataFrame) -> dict[str, dict[str, dict]]:
    """Summarize how well the pixel and patch queries of one label set find the classes.

    Args:
        query_scores: Rows of one label set in the query scores table that main writes.

    Returns:
        The metrics as a dict from the kind of query (pixel or patch) to a dict from the
        similarity (cosine or the signature's alpha) to a dict with the keys
        median_best_f1 and area_weighted_best_f1.
    """
    metrics: dict[str, dict[str, dict]] = {}
    for (query, similarity, alpha), scores in query_scores.groupby(
        by=["query", "similarity", "alpha"], dropna=False, sort=False
    ):
        # Name a signature by its alpha, as the alpha grid of the class searches does
        key: str = "cosine" if similarity == "cosine" else f"{alpha:g}"
        metrics.setdefault(str(query), {})[key] = {
            "median_best_f1": float(scores["median_best_f1"].median()),
            "area_weighted_best_f1": float(
                np.average(a=scores["median_best_f1"], weights=scores["class_share"])
            ),
        }
    return metrics


# EVALUATION STAGE
def main() -> None:
    """Score the winner of the area named on the command line.

    The stage writes the winner's settings and scores to the area's evaluation folder as
    JSON (a DVC metrics file). The key labels holds the metrics of each label set. The
    stage also writes the class scores table (Parquet) with one row per class and
    similarity. Its columns are class_id (int64), label_set, name and similarity (str),
    approximation_error (float64) and the columns of get_class_search_scores. Last, it
    writes the query scores table (Parquet) with one row per class, kind of query and
    similarity. Its columns are class_id (int64), label_set, name, query (pixel or
    patch) and similarity (cosine or signature) (str), alpha (float64, NaN for cosine),
    median_best_f1 (float64, the median over the class's queries) and class_share
    (float64, the class's share of the evaluation pixels).
    """
    # Read the area config from the command line, and the area's parameters
    config, _ = load_area_from_command_line(
        parser=argparse.ArgumentParser(description="Score one area's winning codebook.")
    )
    area_id: str = config.id
    params: Params = load_params(overrides=config.overrides)
    out_dir: Path = EVALUATION_DIR / area_id
    out_dir.mkdir(parents=True, exist_ok=True)
    start: float = time.perf_counter()

    # Choose the winner among the training runs, as the assignment stage did, and load
    # its codebook
    winner: pd.Series = get_best_model(
        runs=pd.read_csv(filepath_or_buffer=TRAINING_DIR / area_id / RUNS_FILE)
    )
    codebook: Codebook = load_codebook(
        path=TRAINING_DIR / area_id / RUN_CODEBOOKS_DIR / f"{winner['run']}.npz"
    )

    # Read the evaluation pixels in pixel ID order, the order of the evaluation classes
    evaluation: pd.DataFrame = pd.read_parquet(
        path=SAMPLES_DIR / area_id / EVALUATION_PIXELS_FILE,
        columns=["pixel_id", "rarity", *EMBEDDING_BANDS],
    ).sort_values(by="pixel_id", ignore_index=True)
    vectors: np.ndarray = decode_vectors(stored=evaluation[EMBEDDING_BANDS].to_numpy())
    # Find each evaluation pixel's stage-1 code by exact search, and read the codes that
    # the HNSW graph gave it in the code raster
    exact_ids, _ = find_pixel_codes(vectors=vectors, codebook=codebook)
    tile_dirs: list[Path] = list_tile_dirs(area_id=area_id)
    offsets: np.ndarray = get_pixel_offsets(tile_dirs=tile_dirs)
    served_stage1_ids, served_stage2_ids = read_pixel_codes(
        pixel_ids=evaluation["pixel_id"].to_numpy(),
        tile_dirs=tile_dirs,
        offsets=offsets,
        codes_path=CODEBOOK_DIR / area_id / CODES_FILE,
    )
    hnsw_agreement: float = float(np.mean(served_stage1_ids == exact_ids))
    # Average the scan codebook's error per rarity band (a pixel's rarity is its error
    # to the nearest scan code), the yardstick of the relative error
    scan_errors: pd.Series = (
        evaluation["rarity"]
        .groupby(
            by=get_rarity_bands(
                rarity=evaluation["rarity"].to_numpy(),
                band_percentiles=params.evaluation.band_percentiles,
            )
        )
        .mean()
    )

    # Read the classes and the evaluation pixels' class ID in each label set
    classes: pd.DataFrame = pd.read_parquet(
        path=LABELS_DIR / area_id / CLASSES_FILE,
        columns=["label_set", "code", "name", *EMBEDDING_BANDS],
    )
    evaluation_classes: pd.DataFrame = pd.read_parquet(
        path=LABELS_DIR / area_id / EVALUATION_CLASSES_FILE
    )
    # Mark the evaluation pixels of each class in its label set (classes × pixels)
    class_masks: np.ndarray = np.stack(
        arrays=[
            evaluation_classes[label_set].to_numpy() == class_id
            for class_id, label_set in enumerate(iterable=classes["label_set"])
        ]
    )
    # Add each evaluation pixel's stage-2 code to its stage-1 mean and scale the sum to
    # unit length, as the app approximates the pixel (float32, pixels × 64)
    approximations: np.ndarray = (
        codebook.stage1_means[served_stage1_ids]
        + codebook.stage2_codes[served_stage2_ids]
    )
    approximations /= np.linalg.norm(x=approximations, axis=1, keepdims=True)
    # Calculate the share of the evaluation pixels' variance that the approximations
    # explain
    explained_variance: float = get_explained_variance(
        vectors=vectors, approximations=approximations
    )
    # Average the approximation error of each class's evaluation pixels
    pixel_errors: np.ndarray = get_pixel_errors(
        vectors=vectors,
        stage1_ids=served_stage1_ids,
        stage2_ids=served_stage2_ids,
        codebook=codebook,
    )
    class_info: pd.DataFrame = pd.DataFrame(
        data={
            "class_id": np.arange(len(classes)),
            "label_set": classes["label_set"],
            "name": classes["name"],
            "approximation_error": [
                float(pixel_errors[is_class].mean()) for is_class in class_masks
            ],
        }
    )

    # Build each class's queries from its mean approximation, the signature as the API
    # builds it and the cosine query (classes × 64)
    class_means: np.ndarray = classes[EMBEDDING_BANDS].to_numpy()
    with np.load(file=CODEBOOK_DIR / area_id / AREA_STATISTICS_FILE) as statistics:
        area_mean: np.ndarray = statistics["area_mean"]
        covariance: np.ndarray = statistics["covariance"]
    queries: dict[str, np.ndarray] = {
        "signature": get_signature(
            selection_mean=class_means,
            area_mean=area_mean,
            signature_matrix=get_signature_matrix(
                covariance=covariance, alpha=params.signature.class_alpha
            ),
        ),
        "cosine": class_means / np.linalg.norm(x=class_means, axis=1, keepdims=True),
    }
    # Score both searches for every class with each similarity's queries
    class_scores: pd.DataFrame = pd.concat(
        objs=[
            pd.concat(
                objs=[
                    class_info.assign(similarity=similarity),
                    get_class_search_scores(
                        queries=class_queries,
                        vectors=vectors,
                        approximations=approximations,
                        class_masks=class_masks,
                    ),
                ],
                axis=1,
            )
            for similarity, class_queries in queries.items()
        ],
        ignore_index=True,
    )
    # Score both searches for every class with the signature at each alpha of the grid
    alpha_grid_scores: dict[str, pd.DataFrame] = {
        f"{alpha:g}": get_class_search_scores(
            queries=get_signature(
                selection_mean=class_means,
                area_mean=area_mean,
                signature_matrix=get_signature_matrix(
                    covariance=covariance, alpha=alpha
                ),
            ),
            vectors=vectors,
            approximations=approximations,
            class_masks=class_masks,
        )
        for alpha in params.evaluation.signature_alphas
    }

    # Choose the scored pixels at random and draw the query pixels of every class from
    # the other evaluation pixels
    query_rng: np.random.Generator = np.random.default_rng(seed=EVALUATION_SEED)
    is_scored: np.ndarray = np.zeros(shape=len(evaluation), dtype=bool)
    is_scored[
        query_rng.permutation(len(evaluation))[: params.evaluation.scored_pixels]
    ] = True
    query_class_ids, query_pixels = draw_query_pixels(
        class_masks=class_masks,
        is_scored=is_scored,
        queries_per_class=params.evaluation.queries_per_class,
        rng=query_rng,
    )
    # Find each class's class index in its label set, which the label set's map holds
    label_sets: dict[str, tuple[Path, LabelSet]] = {
        path.stem: (path, load_label_set(path=path)) for path in config.labels
    }
    class_indices: list[int] = [
        [
            str(label_class.code) for label_class in label_sets[label_set][1].classes
        ].index(str(code))
        for label_set, code in zip(classes["label_set"], classes["code"], strict=True)
    ]
    # Read each query pixel's patch query around the pixel's place in the code raster
    with rasterio.open(fp=CODEBOOK_DIR / area_id / CODES_FILE) as source:
        rows, cols = find_pixel_positions(
            pixel_ids=evaluation["pixel_id"].to_numpy()[query_pixels],
            tile_dirs=tile_dirs,
            offsets=offsets,
            area_transform=source.transform,
        )
        patch_queries: np.ndarray = np.stack(
            arrays=[
                read_patch_query(
                    source=source,
                    label_set_path=label_sets[classes["label_set"].iloc[class_id]][0],
                    label_set=label_sets[classes["label_set"].iloc[class_id]][1],
                    class_index=class_indices[class_id],
                    row=int(row),
                    col=int(col),
                    radius=params.evaluation.patch_radius_px,
                    codebook=codebook,
                )
                for class_id, row, col in zip(query_class_ids, rows, cols, strict=True)
            ]
        )
    # Score every pixel query and patch query against the scored pixels by cosine
    # similarity and by the signature at each alpha of the query grid
    scored_approximations: np.ndarray = approximations[is_scored]
    scored_class_masks: np.ndarray = class_masks[:, is_scored]
    query_tables: list[pd.DataFrame] = []
    for query, query_means in {
        "pixel": approximations[query_pixels].astype(dtype=np.float64),
        "patch": patch_queries,
    }.items():
        similarity_queries: dict[tuple[str, float], np.ndarray] = {
            ("cosine", np.nan): query_means
            / np.linalg.norm(x=query_means, axis=1, keepdims=True),
            **{
                ("signature", alpha): get_signature(
                    selection_mean=query_means,
                    area_mean=area_mean,
                    signature_matrix=get_signature_matrix(
                        covariance=covariance, alpha=alpha
                    ),
                )
                for alpha in params.evaluation.query_alphas
            },
        }
        for (similarity, alpha), query_vectors in similarity_queries.items():
            query_tables.append(
                pd.DataFrame(
                    data={
                        "class_id": query_class_ids,
                        "query": query,
                        "similarity": similarity,
                        "alpha": alpha,
                        "best_f1": get_query_best_f1s(
                            queries=query_vectors,
                            query_class_ids=query_class_ids,
                            approximations=scored_approximations,
                            class_masks=scored_class_masks,
                        ),
                    }
                )
            )
        print(f"Scored the {query} queries", flush=True)
    # Take the median best F1 of each class's queries, and add the class's label set,
    # name and share of the evaluation pixels
    query_scores: pd.DataFrame = (
        pd.concat(objs=query_tables, ignore_index=True)
        .groupby(by=["class_id", "query", "similarity", "alpha"], dropna=False)[
            "best_f1"
        ]
        .median()
        .rename("median_best_f1")
        .reset_index()
    )
    query_scores = class_info[["class_id", "label_set", "name"]].merge(
        right=query_scores.assign(
            class_share=class_masks.mean(axis=1)[query_scores["class_id"]]
        ),
        on="class_id",
    )

    # Summarize each label set's classes per similarity
    rng: np.random.Generator = np.random.default_rng(seed=EVALUATION_SEED)
    label_metrics: dict[str, dict[str, object]] = {}
    for label_set, label_set_scores in class_scores.groupby(by="label_set", sort=False):
        label_set_metrics: dict[str, object] = {}
        for similarity, search_scores in label_set_scores.groupby(
            by="similarity", sort=False
        ):
            search_metrics: dict[str, float] = get_label_set_metrics(
                class_search_scores=search_scores,
                resamples=params.evaluation.bootstrap_resamples,
                confidence=params.evaluation.confidence,
                rng=rng,
            )
            label_set_metrics[str(similarity)] = search_metrics
            print(
                f"{label_set} {similarity}: median best F1 raw "
                f"{search_metrics['median_raw_best_f1']:.3f}, codebook "
                f"{search_metrics['median_codebook_best_f1']:.3f}, C "
                f"{search_metrics['class_retrieval_score']:.3f} "
                f"({search_metrics['class_retrieval_low']:.3f} to "
                f"{search_metrics['class_retrieval_high']:.3f})",
                flush=True,
            )
        # Summarize the label set's classes with the signature at each alpha of the grid
        is_in_label_set: np.ndarray = (classes["label_set"] == label_set).to_numpy()
        alpha_grid_metrics: dict[str, dict[str, float]] = {
            alpha: get_label_set_metrics(
                class_search_scores=grid_scores[is_in_label_set],
                resamples=params.evaluation.bootstrap_resamples,
                confidence=params.evaluation.confidence,
                rng=rng,
            )
            for alpha, grid_scores in alpha_grid_scores.items()
        }
        label_set_metrics["alpha_grid"] = alpha_grid_metrics
        # Summarize the label set's pixel and patch queries at every similarity
        query_metrics: dict[str, dict[str, dict]] = get_query_metrics(
            query_scores=query_scores[query_scores["label_set"] == label_set]
        )
        label_set_metrics["queries"] = query_metrics
        for query, similarity_metrics in query_metrics.items():
            print(
                f"{label_set} {query} queries, median and area-weighted best F1: "
                + ", ".join(
                    f"{similarity} {metrics['median_best_f1']:.3f} "
                    f"{metrics['area_weighted_best_f1']:.3f}"
                    for similarity, metrics in similarity_metrics.items()
                ),
                flush=True,
            )
        print(
            f"{label_set} alpha grid: "
            + ", ".join(
                f"{alpha} F1 {grid_metrics['median_codebook_best_f1']:.3f} C "
                f"{grid_metrics['class_retrieval_score']:.3f}"
                for alpha, grid_metrics in alpha_grid_metrics.items()
            ),
            flush=True,
        )
        label_metrics[str(label_set)] = label_set_metrics

    # Write the winner's settings and scores as the area's metrics, without the
    # training times, which change with every run and stay in the runs table. pandas
    # turns the numpy values of the winner's row into JSON values
    metrics: dict[str, object] = json.loads(
        s=pd.concat(
            objs=[
                winner.drop(labels=["training_seconds", "scoring_seconds"]),
                pd.Series(
                    data={
                        "explained_variance": explained_variance,
                        "hnsw_agreement": hnsw_agreement,
                        **{
                            f"scan_error_{band}": float(error)
                            for band, error in scan_errors.items()
                        },
                    }
                ),
            ]
        ).to_json()
    )
    metrics["labels"] = label_metrics
    (out_dir / METRICS_FILE).write_text(
        data=json.dumps(obj=metrics, indent=2), encoding="utf-8"
    )
    # Write the class scores without pandas' index, which carries no meaning
    class_scores.to_parquet(path=out_dir / CLASS_SCORES_FILE, index=False)
    query_scores.to_parquet(path=out_dir / QUERY_SCORES_FILE, index=False)
    print(
        f"Winner {winner['run']} with relative approximation error "
        f"{winner['relative_approximation_error']:.3f}, explained variance "
        f"{explained_variance:.2%}, HNSW agreement "
        f"{hnsw_agreement:.2%}. Scored {len(classes)} classes in "
        f"{time.perf_counter() - start:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
