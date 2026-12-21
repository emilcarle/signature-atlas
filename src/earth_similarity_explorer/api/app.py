"""Search API that scores an area's codes against a selection.

At start-up the API loads the pinned release of every area. It answers a selection of
cells, polygons, similar parts and classes with the score of every code and the
thresholds of the similarity slider. It answers a request for the cloud of a view,
with or without the query of a search, with the cloud position of every code. It
answers a request for a class with the score of every code in the class's
own search, and a request for the information on a pixel with the pixel's most probable
classes and its signature.

Terms of the release are defined in shared.release, those of the query and the scores
in shared.search, those of the ground share in api.search, those of the slider and the
class marks in api.thresholds, those of the selection in api.selection, those of the
cloud in shared.cloud, those of the cloud classes in api.cloud and those of the class
probabilities in api.classes.

Run from the project root with
    uv run uvicorn earth_similarity_explorer.api.app:app
"""

import json
import math
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import numpy as np
import obstore
import shapely
from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from obstore.store import ObjectStore, from_url
from pydantic import BaseModel, ConfigDict, Field
from shapely.geometry.base import BaseGeometry

from earth_similarity_explorer.api.classes import (
    find_most_probable_classes,
    get_class_probabilities,
    get_class_similarities,
)
from earth_similarity_explorer.api.cloud import get_class_positions
from earth_similarity_explorer.api.search import (
    decode_scores,
    get_selection_alpha,
    get_selection_mean,
)
from earth_similarity_explorer.api.selection import (
    HighlightQuery,
    Selection,
    SelectionPolygons,
    build_ground_parts,
    choose_selection_level,
    find_selected_pixels,
    get_part_weights,
)
from earth_similarity_explorer.api.thresholds import (
    LabelledPixels,
    PixelCounts,
    find_class_marks,
    get_combination_code_weights,
    get_combination_similarities,
    get_slider_thresholds,
    read_code_pixel_counts,
    read_labelled_pixels,
)
from earth_similarity_explorer.api.tiles import decode_inverse_lengths, split_code_ids
from earth_similarity_explorer.settings import (
    AREA_STATISTICS_BIN_FILE,
    AREA_STATISTICS_DTYPE,
    BODY_HASH_HEADER,
    CLASS_MEANS_BIN_FILE,
    CLASS_MEANS_DTYPE,
    CLASS_SCALE_HEADER,
    CLASS_SIGNATURE_HEADER,
    CLOUD_CENTRE_HEADER,
    CLOUD_EXPLAINED_VARIANCE_HEADER,
    CLOUD_MIN_PAIRS,
    CLOUD_SIMILARITY_UNIT_HEADER,
    CODEBOOK_BIN_FILE,
    CODEBOOK_DTYPE,
    EMBEDDING_BANDS,
    IMMUTABLE_CACHE_CONTROL,
    INVERSE_LENGTH_BYTE_MAX,
    PINNED_RELEASES,
    QUERY_HEADER,
    RELEASE_LABELS_FILE,
    RELEASE_METADATA_FILE,
    SELECTION_ALPHA_HEADER,
    SELECTION_LEVEL_HEADER,
    SELECTION_MAX_BODY_BYTES,
    SELECTION_PARTS_HEADER,
    SIGNATURE_MIN_DIFFERENCE,
    SITE_ORIGIN,
    SLIDER_DTYPE,
    SLIDER_MARKS_HEADER,
    ApiSettings,
)
from earth_similarity_explorer.shared.cloud import (
    PCA,
    CloudPositions,
    CodePairs,
    count_code_pairs,
    draw_pixel_sample,
    fit_pca,
    get_cloud_axes,
    get_cloud_positions,
)
from earth_similarity_explorer.shared.release import (
    ReleaseLabels,
    ReleaseMetadata,
    get_signature,
    get_signature_matrix,
)
from earth_similarity_explorer.shared.search import (
    encode_code_scores,
    get_search_scale,
)


# RESPONSE MODELS
class ReleaseSummary(BaseModel):
    """Name, codebook size and label sets of one area's loaded release.

    Attributes:
        release: Name of the pinned release.
        stage1_codes: Number of stage-1 codes (K1).
        stage2_codes: Number of stage-2 codes (K2).
        label_sets: Ids of the release's label sets in the order of its labels file
            (list of str).
    """

    release: str
    stage1_codes: int
    stage2_codes: int
    label_sets: list[str]


class Health(BaseModel):
    """Status of the API and the release of each loaded area.

    Attributes:
        status: The text ok while the API runs.
        areas: Release of each loaded area (dict from area ID to ReleaseSummary).
    """

    status: str
    areas: dict[str, ReleaseSummary]


class PixelClass(BaseModel):
    """A class with its class probability and class similarity for a pixel.

    Attributes:
        key: The class's key.
        probability: The class probability, rounded to three decimals.
        similarity: The class similarity, rounded to three decimals.
    """

    key: str
    probability: float
    similarity: float


class PixelInfo(BaseModel):
    """Information on a pixel, which depends only on its codes and inverse length.

    Attributes:
        classes: Every class of the release, most probable first (list of
            PixelClass).
        signature: Signature of the pixel as a selection of its own, rounded to four
            decimals (list of 64 floats), or None for a pixel near the area's mean.
    """

    classes: list[PixelClass]
    signature: list[float] | None


# REQUEST MODELS
class CloudView(BaseModel):
    """The view whose pixels make a cloud, and the query of the search it follows.

    All values are finite.

    Attributes:
        view: Polygons of the view, which select the cloud's pixels
            (SelectionPolygons).
        query: Query of the search as its response's header QUERY_HEADER gives it (list
            of 64 floats). None for a cloud without a search.
    """

    # Reject NaN and infinite values, which JSON parsing in Python lets through
    model_config = ConfigDict(allow_inf_nan=False)

    view: SelectionPolygons
    query: list[float] | None = Field(
        default=None, min_length=len(EMBEDDING_BANDS), max_length=len(EMBEDDING_BANDS)
    )


# LOADING
@dataclass(frozen=True)
class LoadedArea:
    """Everything the API keeps in memory for one area.

    Attributes:
        release: Storage of the area's release folder (obstore ObjectStore).
        metadata: Metadata of the release (ReleaseMetadata).
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        area_mean: Mean of the area's approximations (float64 array, 64).
        covariance: Covariance of the area's approximations (float64 array, 64 × 64).
        combinations: Pixel counts of the area per combination of codes and inverse
            length (PixelCounts).
        labels: Label sets and classes of the release (ReleaseLabels).
        class_means: Mean of each class's unit approximations (float64 array,
            classes × 64).
        class_signatures: Signature of each class's mean (float64 array, classes × 64).
        labelled_pixels: The release's labelled pixels with their classes
            (LabelledPixels).
        global_axes: Principal axes of the area's approximations, which every
            selection's cloud axes point along (float64 array, 3 × 64).
    """

    release: ObjectStore
    metadata: ReleaseMetadata
    stage1_means: np.ndarray
    stage2_codes: np.ndarray
    area_mean: np.ndarray
    covariance: np.ndarray
    combinations: PixelCounts
    labels: ReleaseLabels
    class_means: np.ndarray
    class_signatures: np.ndarray
    labelled_pixels: LabelledPixels
    global_axes: np.ndarray


def load_area(release: ObjectStore) -> LoadedArea:
    """Load an area's release into memory.

    The metadata, the labels, the codebook, the area statistics, the class means, the
    code pixel counts and the labelled pixels come from their files. The area's
    principal axes are computed from the area's covariance. The class signatures are
    computed from the class means with the class alpha.

    Args:
        release: Storage of the area's release folder (obstore ObjectStore).

    Returns:
        Everything the API keeps in memory for the area (LoadedArea).

    Raises:
        pydantic.ValidationError: The metadata file or the labels file misses a field or
            holds an invalid or unknown field.
        ValueError: The codebook file doesn't hold exactly K1 + K2 codes, the area
            statistics file doesn't hold one mean and one covariance, the class means
            file doesn't hold one mean per class, or a file of the code pixel counts or
            the labelled pixels doesn't hold whole records.
    """
    # Read and check the metadata, which gives the number of codes in each stage
    metadata: ReleaseMetadata = ReleaseMetadata.model_validate_json(
        json_data=bytes(obstore.get(store=release, path=RELEASE_METADATA_FILE).bytes())
    )
    # Read the codebook's float32 values as one code per row ((K1 + K2) × 64)
    # The reshape fails if the file doesn't hold exactly K1 + K2 codes
    codebook: np.ndarray = np.reshape(
        np.frombuffer(
            buffer=obstore.get(store=release, path=CODEBOOK_BIN_FILE).bytes(),
            dtype=CODEBOOK_DTYPE,
        ),
        shape=(metadata.stage1_codes + metadata.stage2_codes, len(EMBEDDING_BANDS)),
    )
    # Split the stage-1 means (first K1 rows) from the stage-2 codes (the rest)
    stage1_means: np.ndarray = codebook[: metadata.stage1_codes]
    stage2_codes: np.ndarray = codebook[metadata.stage1_codes :]
    # Read the area's mean (first row) and covariance (the 64 rows below it)
    area_statistics: np.ndarray = np.reshape(
        np.frombuffer(
            buffer=obstore.get(store=release, path=AREA_STATISTICS_BIN_FILE).bytes(),
            dtype=AREA_STATISTICS_DTYPE,
        ),
        shape=(1 + len(EMBEDDING_BANDS), len(EMBEDDING_BANDS)),
    )
    # Calculate the signature matrix of the classes from the area's covariance (64 × 64)
    class_signature_matrix: np.ndarray = get_signature_matrix(
        covariance=area_statistics[1:], alpha=metadata.class_signature_alpha
    )
    # Read and check the labels, which give the number of classes in the class means
    # and the number of label sets of the labelled pixels' classes
    labels: ReleaseLabels = ReleaseLabels.model_validate_json(
        json_data=bytes(obstore.get(store=release, path=RELEASE_LABELS_FILE).bytes())
    )
    # Read the class means as one class per row (classes × 64)
    # The reshape fails if the file doesn't hold exactly one mean per class
    class_means: np.ndarray = np.reshape(
        np.frombuffer(
            buffer=obstore.get(store=release, path=CLASS_MEANS_BIN_FILE).bytes(),
            dtype=CLASS_MEANS_DTYPE,
        ),
        shape=(len(labels.classes), len(EMBEDDING_BANDS)),
    ).astype(dtype=np.float64)
    # Find the area's principal axes without reference axes, so each axis points along
    # its largest component
    global_axes, _ = get_cloud_axes(covariance=area_statistics[1:])
    return LoadedArea(
        release=release,
        metadata=metadata,
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        area_mean=area_statistics[0],
        covariance=area_statistics[1:],
        combinations=read_code_pixel_counts(release=release, metadata=metadata),
        labels=labels,
        class_means=class_means,
        # Find every class's signature at once, as the labels stage found it
        class_signatures=get_signature(
            selection_mean=class_means,
            area_mean=area_statistics[0],
            signature_matrix=class_signature_matrix,
        ),
        labelled_pixels=read_labelled_pixels(
            release=release,
            metadata=metadata,
            label_set_count=len(labels.label_sets),
        ),
        global_axes=global_axes,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the pinned release of every area before the first request.

    Args:
        app: The API. It keeps the loaded areas in app.state.areas (dict from area ID to
            LoadedArea).
    """
    # The address of a release folder on disk or in a bucket, with the area and the
    # release left open
    release_url: str = ApiSettings().release_url
    # Load each area from the folder of its pinned release
    areas: dict[str, LoadedArea] = {
        area_id: load_area(
            release=from_url(url=release_url.format(area=area_id, release=release))
        )
        for area_id, release in PINNED_RELEASES.items()
    }
    app.state.areas = areas
    # The API answers requests while the lifespan waits
    yield


app: FastAPI = FastAPI(title="The Signature Atlas", lifespan=lifespan)
# Let the web page call the API from its own origin, send the body hash and read the
# headers of the responses. Content-Type is always allowed.
app.add_middleware(
    middleware_class=CORSMiddleware,
    allow_origins=[SITE_ORIGIN],
    allow_methods=["GET", "POST"],
    allow_headers=[BODY_HASH_HEADER],
    expose_headers=[
        SELECTION_LEVEL_HEADER,
        SELECTION_PARTS_HEADER,
        SELECTION_ALPHA_HEADER,
        SLIDER_MARKS_HEADER,
        QUERY_HEADER,
        CLASS_SCALE_HEADER,
        CLASS_SIGNATURE_HEADER,
        CLOUD_EXPLAINED_VARIANCE_HEADER,
        CLOUD_CENTRE_HEADER,
        CLOUD_SIMILARITY_UNIT_HEADER,
    ],
)


def get_area(area: str) -> LoadedArea:
    """Return the loaded area with an area ID.

    Args:
        area: ID of the area.

    Returns:
        The loaded area (LoadedArea).

    Raises:
        HTTPException: 404 if the API has no area with that ID.
    """
    loaded: LoadedArea | None = app.state.areas.get(area)
    if loaded is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown area: {area}"
        )
    return loaded


def check_release(area: str, release: str) -> None:
    """Refuse a request for a release of an area that the API doesn't serve.

    Args:
        area: ID of a loaded area.
        release: Name of the release that the request is for.

    Raises:
        HTTPException: 404 if the release isn't the area's pinned release.
    """
    if release != PINNED_RELEASES[area]:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown release of {area}: {release}",
        )


def read_ground(
    loaded: LoadedArea, selection: Selection
) -> tuple[int, list[PixelCounts]]:
    """Read the pixels of each ground part of a selection from the code tiles.

    The ground parts are the polygons in their order, then the cells together. Each
    pixel counts the full-resolution pixels that it stands for, 4^L at pyramid level L.

    Args:
        loaded: The area that the selection lies in (LoadedArea).
        selection: The selection (Selection).

    Returns:
        level: Pyramid level at which the pixels were read.
        ground_pixels: Pixels of each ground part, one combination per pixel (list of
            PixelCounts).

    Raises:
        HTTPException: 422 if a cell lies outside the grid of its pyramid level.
    """
    # Refuse cells at a level that the pyramid lacks or beyond the code raster's edge.
    # A level L has the code raster's width and height divided by 2^L as its grid.
    metadata: ReleaseMetadata = loaded.metadata
    for level, col, row in selection.cells:
        if (
            level >= len(metadata.tiles)
            or col >= math.ceil(metadata.width / 2**level)
            or row >= math.ceil(metadata.height / 2**level)
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"No cell at level {level}, column {col}, row {row}",
            )
    # Read the pixels of all ground parts at the finest level within the budgets
    ground_parts: list[BaseGeometry] = build_ground_parts(
        metadata=metadata, selection=selection
    )
    level: int = choose_selection_level(
        metadata=metadata, geometry=shapely.union_all(geometries=ground_parts)
    )
    stage1_codes, stage2_codes, inverse_lengths, is_inside = find_selected_pixels(
        release=loaded.release, metadata=metadata, geometries=ground_parts, level=level
    )
    # Keep each part's pixels. A pixel at level L stands for 2^L × 2^L full-resolution
    # pixels.
    return level, [
        PixelCounts(
            stage1_codes=stage1_codes[is_inside_part],
            stage2_codes=stage2_codes[is_inside_part],
            inverse_lengths=inverse_lengths[is_inside_part],
            pixel_counts=np.full(
                shape=is_inside_part.sum(), fill_value=4**level, dtype=np.int64
            ),
        )
        for is_inside_part in is_inside
    ]


def read_highlights(loaded: LoadedArea, selection: Selection) -> list[PixelCounts]:
    """Find the area's pixels that each similar part of a selection highlights.

    The pixels come from the code pixel counts, so no code tile is read.

    Args:
        loaded: The area that the selection lies in (LoadedArea).
        selection: The selection (Selection).

    Returns:
        Pixels of each similar part counted per combination, in full-resolution pixels
        (list of PixelCounts).
    """
    area_pixels: PixelCounts = loaded.combinations
    highlight_pixels: list[PixelCounts] = []
    for highlight in selection.similar:
        is_lit: np.ndarray = is_highlighted(
            loaded=loaded, highlight=highlight, combinations=area_pixels
        )
        # The code pixel counts count pixels at level P, each standing for 4^P
        # full-resolution pixels
        highlight_pixels.append(
            PixelCounts(
                stage1_codes=area_pixels.stage1_codes[is_lit],
                stage2_codes=area_pixels.stage2_codes[is_lit],
                inverse_lengths=area_pixels.inverse_lengths[is_lit],
                pixel_counts=area_pixels.pixel_counts[is_lit]
                * 4**loaded.metadata.code_pixel_counts_level,
            )
        )
    return highlight_pixels


def read_selection(
    loaded: LoadedArea, selection: Selection
) -> tuple[int, list[str], list[PixelCounts]]:
    """Find the pixels of each ground part and similar part of a selection.

    The parts come in this order: the polygons, the cells together and the similar
    parts. A pixel counts in every part that holds it. Each pixel counts the
    full-resolution pixels that it stands for, so pixels from different pyramid levels
    weigh alike.

    Args:
        loaded: The area that the selection lies in (LoadedArea).
        selection: The selection (Selection).

    Returns:
        level: Pyramid level at which the ground was read. For a selection without
            ground pixels, the pyramid level of the code pixel counts.
        part_kinds: Kind of each part, named after the field of the selection that
            holds it (list of str).
        part_pixels: Pixels of each part counted per combination, in full-resolution
            pixels (list of PixelCounts).

    Raises:
        HTTPException: 422 if a cell lies outside the grid of its pyramid level.
    """
    ground_level, ground_pixels = read_ground(loaded=loaded, selection=selection)
    highlight_pixels: list[PixelCounts] = read_highlights(
        loaded=loaded, selection=selection
    )
    # Name the kind of each part. The ground parts after the polygons are the cells.
    polygon_count: int = (
        0 if selection.polygons is None else len(selection.polygons.coordinates)
    )
    part_kinds: list[str] = (
        ["polygons"] * polygon_count
        + ["cells"] * (len(ground_pixels) - polygon_count)
        + ["similar"] * len(selection.similar)
    )
    has_ground_pixels: bool = any(
        pixels.pixel_counts.sum() > 0 for pixels in ground_pixels
    )
    level: int = (
        ground_level if has_ground_pixels else loaded.metadata.code_pixel_counts_level
    )
    return level, part_kinds, ground_pixels + highlight_pixels


def get_part_mean(loaded: LoadedArea, part_pixels: PixelCounts) -> np.ndarray:
    """Return the mean of the approximations of a part's pixels.

    Args:
        loaded: The area that the part lies in (LoadedArea).
        part_pixels: The part's pixels counted per combination (PixelCounts).

    Returns:
        The part's mean (float64 array, 64).
    """
    # Sum the inverse lengths of the part's pixels per code of each stage (K1 and K2)
    stage1_weights, stage2_weights = get_combination_code_weights(
        combinations=part_pixels,
        stage1_count=loaded.metadata.stage1_codes,
        stage2_count=loaded.metadata.stage2_codes,
    )
    return get_selection_mean(
        stage1_means=loaded.stage1_means,
        stage2_codes=loaded.stage2_codes,
        stage1_weights=stage1_weights,
        stage2_weights=stage2_weights,
        pixel_count=int(part_pixels.pixel_counts.sum()),
    )


def is_distinct_from_area(loaded: LoadedArea, selection_mean: np.ndarray) -> bool:
    """Check whether a selection's mean lies far enough from the area's mean.

    A selection whose mean lies within SIGNATURE_MIN_DIFFERENCE of the area's mean has
    a signature that points in a random direction.

    Args:
        loaded: The area that the selection lies in (LoadedArea).
        selection_mean: Mean of the selected pixels' approximations (float64 array,
            64).

    Returns:
        Whether the selection's mean lies at least SIGNATURE_MIN_DIFFERENCE from the
        area's mean.
    """
    return bool(
        np.linalg.norm(x=selection_mean - loaded.area_mean) >= SIGNATURE_MIN_DIFFERENCE
    )


def get_selection_signature(
    loaded: LoadedArea, selection_mean: np.ndarray, alpha: float
) -> np.ndarray:
    """Get the signature of a selection from the mean of its pixels' approximations.

    Args:
        loaded: The area that the selection lies in (LoadedArea).
        selection_mean: Mean of the selected pixels' approximations (float64 array,
            64).
        alpha: Alpha of the signature matrix.

    Returns:
        The selection's signature (float64 array, 64).
    """
    return get_signature(
        selection_mean=selection_mean,
        area_mean=loaded.area_mean,
        signature_matrix=get_signature_matrix(
            covariance=loaded.covariance, alpha=alpha
        ),
    )


def get_page_similarities(
    loaded: LoadedArea,
    combinations: PixelCounts,
    encoded_stage1_scores: bytes,
    encoded_stage2_scores: bytes,
) -> np.ndarray:
    """Return the similarity of pixels as the page finds it from the scores.

    Args:
        loaded: The searched area (LoadedArea).
        combinations: Pixels of the area counted per combination of codes and inverse
            length, such as the code pixel counts or the labelled pixels (PixelCounts).
        encoded_stage1_scores: Score level of each stage-1 code (bytes, one
            little-endian uint16 per code).
        encoded_stage2_scores: Score level of each stage-2 code (bytes, one
            little-endian uint16 per code).

    Returns:
        Similarity of each combination's pixels (float64 array, combinations).
    """
    # Decode the score levels the way the page does, so a threshold highlights the same
    # pixels here and on the page
    return get_combination_similarities(
        combinations=combinations,
        stage1_scores=decode_scores(
            encoded_scores=encoded_stage1_scores,
            score_bound=loaded.metadata.stage1_score_bound,
        ),
        stage2_scores=decode_scores(
            encoded_scores=encoded_stage2_scores,
            score_bound=loaded.metadata.stage2_score_bound,
        ),
    )


def find_class_id(loaded: LoadedArea, key: str) -> int | None:
    """Return the class ID of the class with a key.

    Args:
        loaded: The area of the class (LoadedArea).
        key: The class's key.

    Returns:
        The class ID, or None if the release has no class with the key.
    """
    # A class's ID is its position in the labels file
    class_ids: dict[str, int] = {
        release_class.key: class_id
        for class_id, release_class in enumerate(loaded.labels.classes)
    }
    return class_ids.get(key)


def find_class_ids(loaded: LoadedArea, keys: list[str]) -> list[int]:
    """Return the class IDs of the classes with some keys, in the order of the keys.

    Args:
        loaded: The area of the classes (LoadedArea).
        keys: The classes' keys (list of str).

    Returns:
        The class ID of each key (list of int).

    Raises:
        HTTPException: 422 if the release has no class with one of the keys.
    """
    class_ids: list[int] = []
    for key in keys:
        class_id: int | None = find_class_id(loaded=loaded, key=key)
        if class_id is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown class: {key}",
            )
        class_ids.append(class_id)
    return class_ids


def is_highlighted(
    loaded: LoadedArea, highlight: HighlightQuery, combinations: PixelCounts
) -> np.ndarray:
    """Return whether a highlight holds the pixels of each combination.

    A pixel is highlighted when its similarity, as the page decodes it from the
    scores, lies at or above the threshold.

    Args:
        loaded: The searched area (LoadedArea).
        highlight: Query and threshold of the highlight (HighlightQuery).
        combinations: Pixels counted per combination of codes and inverse length
            (PixelCounts).

    Returns:
        Whether the highlight holds each combination's pixels (bool array,
        combinations).
    """
    encoded_stage1_scores, encoded_stage2_scores = encode_code_scores(
        stage1_means=loaded.stage1_means,
        stage2_codes=loaded.stage2_codes,
        stage1_score_bound=loaded.metadata.stage1_score_bound,
        stage2_score_bound=loaded.metadata.stage2_score_bound,
        query_vector=np.array(object=highlight.query),
    )
    return (
        get_page_similarities(
            loaded=loaded,
            combinations=combinations,
            encoded_stage1_scores=encoded_stage1_scores,
            encoded_stage2_scores=encoded_stage2_scores,
        )
        >= highlight.threshold
    )


def build_score_response(
    loaded: LoadedArea, query_vector: np.ndarray, selected_class_ids: list[int]
) -> Response:
    """Score every code against a query and return the scores as a binary response.

    Args:
        loaded: The area to search (LoadedArea).
        query_vector: Query of any length (float array, 64).
        selected_class_ids: Class IDs of the classes that the selection holds, which
            always get a mark (list of int).

    Returns:
        HTTP response of the type application/octet-stream. Its body holds three parts
        one after the other.
            - The score level of every stage-1 code and then of every stage-2 code
              (little-endian uint16 each).
            - The threshold of every slider position from position 0 up (little-endian
              float32 each).
            - The share of the area that each threshold highlights (little-endian
              float32 each).
        The header SLIDER_MARKS_HEADER holds the search's class marks as a JSON list.
        Each mark gives the class's key, the mark's slider position and the class's F1
        there. The header QUERY_HEADER lists the 64 values of the query, separated by
        commas, each written so that it reads back as exactly the same number.
    """
    encoded_stage1_scores, encoded_stage2_scores = encode_code_scores(
        stage1_means=loaded.stage1_means,
        stage2_codes=loaded.stage2_codes,
        stage1_score_bound=loaded.metadata.stage1_score_bound,
        stage2_score_bound=loaded.metadata.stage2_score_bound,
        query_vector=query_vector,
    )
    # Step the slider through the similarities that the page decodes, so each threshold
    # highlights on the page the share it was found for
    thresholds, highlighted_shares = get_slider_thresholds(
        similarities=get_page_similarities(
            loaded=loaded,
            combinations=loaded.combinations,
            encoded_stage1_scores=encoded_stage1_scores,
            encoded_stage2_scores=encoded_stage2_scores,
        ),
        pixel_counts=loaded.combinations.pixel_counts,
    )
    # Light the labelled pixels with the slider's thresholds to find the class marks
    marked_class_ids, mark_positions, mark_f1s = find_class_marks(
        similarities=get_page_similarities(
            loaded=loaded,
            combinations=loaded.labelled_pixels.pixels,
            encoded_stage1_scores=encoded_stage1_scores,
            encoded_stage2_scores=encoded_stage2_scores,
        ),
        class_ids=loaded.labelled_pixels.class_ids,
        class_count=len(loaded.labels.classes),
        thresholds=thresholds,
        selected_class_ids=selected_class_ids,
    )
    # Name each mark's class by its key, which stays the same across releases
    class_marks: list[dict[str, str | int | float]] = [
        {
            "key": loaded.labels.classes[class_id].key,
            "position": int(position),
            "f1": round(float(f1), ndigits=3),
        }
        for class_id, position, f1 in zip(
            marked_class_ids, mark_positions, mark_f1s, strict=True
        )
    ]
    # Send the scores, then the thresholds, then the shares, with the class marks and
    # the query in headers. Python writes a float as the shortest text that reads back
    # as the same number.
    return Response(
        content=encoded_stage1_scores
        + encoded_stage2_scores
        + thresholds.astype(dtype=SLIDER_DTYPE).tobytes()
        + highlighted_shares.astype(dtype=SLIDER_DTYPE).tobytes(),
        media_type="application/octet-stream",
        headers={
            SLIDER_MARKS_HEADER: json.dumps(obj=class_marks, separators=(",", ":")),
            QUERY_HEADER: ",".join(str(float(value)) for value in query_vector),
        },
    )


def get_cloud_classes(
    loaded: LoadedArea,
    pairs: CodePairs,
    pca: PCA,
    cloud_positions: CloudPositions,
) -> list[dict[str, str | float | list[float]]]:
    """Return every class of the release with its share and place in a cloud.

    Every class competes to be a pixel's most probable class. The classes come with the
    largest share first, and classes that no pixel favours come last.

    Args:
        loaded: The area that the pixels lie in (LoadedArea).
        pairs: The cloud's code pairs and their pixel counts (CodePairs).
        pca: The cloud's axes (PCA).
        cloud_positions: The cloud's radius and centre (CloudPositions).

    Returns:
        Each class's key, its share of the pixels whose most probable class it is, and
        its place in the cloud (list of dicts). The share and place are rounded to four
        decimals.
    """
    # Find the most probable class of a sample of the pixels, since scoring every pair
    # under every class takes about half a second for a large view
    sample: CodePairs = draw_pixel_sample(pairs=pairs)
    most_probable: np.ndarray = find_most_probable_classes(
        class_signatures=loaded.class_signatures,
        classes=loaded.labels.classes,
        stage1_means=loaded.stage1_means,
        stage2_codes=loaded.stage2_codes,
        pairs=sample,
    )
    # Calculate the share of the sampled pixels whose most probable class is each class
    class_shares: np.ndarray = (
        np.bincount(
            most_probable,
            weights=sample.pixel_counts,
            minlength=len(loaded.labels.classes),
        )
        / sample.pixel_counts.sum()
    )
    class_positions: np.ndarray = get_class_positions(
        class_means=loaded.class_means, pca=pca, cloud_positions=cloud_positions
    )
    # Order the classes by share, the largest first (the lower class ID first among
    # equal shares)
    ranked_ids: np.ndarray = np.argsort(a=-class_shares, kind="stable")
    # Four decimals, a hundredth of a percent and a ten-thousandth of a radius
    return [
        {
            "key": loaded.labels.classes[class_id].key,
            "share": round(float(class_shares[class_id]), ndigits=4),
            "position": class_positions[class_id].round(4).tolist(),
        }
        for class_id in ranked_ids
    ]


def build_cloud_response(
    loaded: LoadedArea,
    pairs: CodePairs,
    level: int,
    query_vector: np.ndarray | None,
) -> Response:
    """Place every code in the cloud of selected pixels and return a binary response.

    With a query, the first cloud axis is the query, and the other two are the largest
    principal axes of the selected pixels once the query's direction is removed. Without
    a query, the three are the largest principal axes. Each principal axis points the
    same way as the area's own axis of the same rank.

    Args:
        loaded: The area that the pixels lie in (LoadedArea).
        pairs: The selected pixels' code pairs and their pixel counts (CodePairs).
        level: Pyramid level at which the pixels were read.
        query_vector: Query of the search that the cloud follows (float64 unit vector,
            64), or None.

    Returns:
        HTTP response of the type application/octet-stream. Its body holds the cloud
        position of every stage-1 code and then of every stage-2 code (three
        little-endian float32 values x, y and z per code). Every class follows in a
        JSON list in UTF-8, the largest share first. Each gives the class's key, the
        share of the pixels whose most probable class it is, and the class's place in
        the cloud. The headers name the following, each list separated by commas.
            - SELECTION_LEVEL_HEADER: the pyramid level at which the pixels were read.
            - CLOUD_EXPLAINED_VARIANCE_HEADER: the share of the pixels' variance along
              each axis, rounded to four decimals.
            - CLOUD_CENTRE_HEADER: the cloud's centre along each axis, divided by the
              cloud radius.
            - CLOUD_SIMILARITY_UNIT_HEADER: only with a query, the similarity as the
              page decodes it per unit along the first axis.
        The page places a pixel at its inverse length times the sum of its two codes'
        positions, minus the centre. Each value is written so that it reads back as
        exactly the same number.

    Raises:
        HTTPException: 422 if the pixels hold fewer than CLOUD_MIN_PAIRS different code
            pairs.
    """
    # Refuse pixels with too few different pairs, whose axes are degenerate
    if len(pairs.pixel_counts) < CLOUD_MIN_PAIRS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"The selection holds fewer than {CLOUD_MIN_PAIRS} different code pairs",
        )

    # Fit the pixels' axes, pointing along the global axes so that the cloud of the
    # same pixels always looks the same
    pca: PCA = fit_pca(
        stage1_means=loaded.stage1_means,
        stage2_codes=loaded.stage2_codes,
        pairs=pairs,
        reference_axes=loaded.global_axes,
        query=query_vector,
    )
    cloud_positions: CloudPositions = get_cloud_positions(
        pca=pca,
        stage1_means=loaded.stage1_means,
        stage2_codes=loaded.stage2_codes,
        pairs=pairs,
    )
    headers: dict[str, str] = {
        SELECTION_LEVEL_HEADER: str(level),
        # Four decimals, a hundredth of a percent
        CLOUD_EXPLAINED_VARIANCE_HEADER: ",".join(
            f"{share:.4f}" for share in pca.explained_variance
        ),
        CLOUD_CENTRE_HEADER: ",".join(
            str(float(value)) for value in cloud_positions.centre
        ),
    }
    # With a query, give the page's similarity per unit along the first axis, so the
    # page can place the slider's threshold in the cloud. The page's similarity is the
    # score stretched by the search's score scale.
    if query_vector is not None:
        headers[CLOUD_SIMILARITY_UNIT_HEADER] = str(
            get_search_scale(
                stage1_means=loaded.stage1_means,
                stage2_codes=loaded.stage2_codes,
                stage1_score_bound=loaded.metadata.stage1_score_bound,
                stage2_score_bound=loaded.metadata.stage2_score_bound,
                query_vector=query_vector,
            )
            * cloud_positions.radius
        )
    # Append the cloud classes to the positions, since a header limits how many classes
    # fit
    cloud_classes: str = json.dumps(
        obj=get_cloud_classes(
            loaded=loaded, pairs=pairs, pca=pca, cloud_positions=cloud_positions
        ),
        separators=(",", ":"),
    )
    return Response(
        content=cloud_positions.code_positions.tobytes()
        + cloud_classes.encode(encoding="utf-8"),
        media_type="application/octet-stream",
        headers=headers,
    )


# ENDPOINTS
@app.get(path="/health")
def health() -> Health:
    """Report that the API runs, and the release and label sets of each loaded area.

    \f

    Returns:
        Status of the API and the release of each loaded area (Health).
    """
    return Health(
        status="ok",
        areas={
            area: ReleaseSummary(
                release=PINNED_RELEASES[area],
                stage1_codes=loaded.metadata.stage1_codes,
                stage2_codes=loaded.metadata.stage2_codes,
                label_sets=[label_set.id for label_set in loaded.labels.label_sets],
            )
            for area, loaded in app.state.areas.items()
        },
    )


# Refuse larger bodies with 413 while they arrive, before they are parsed
@app.post(path="/areas/{area}/similar", max_body_size=SELECTION_MAX_BODY_BYTES)
def similar_to_selection(area: str, selection: Selection) -> Response:
    """Score every code of an area against the selected pixels.

    The query is the signature of the weighted mean of the parts' means. A class part's
    mean is the class's mean. Each kind of part weighs alike, and so does each part
    within its kind. The alpha follows the selection's ground share. The API refuses a
    request body larger than SELECTION_MAX_BODY_BYTES with 413.

    \f

    Args:
        area: ID of a loaded area.
        selection: The selection (Selection).

    Returns:
        The binary response of build_score_response. Its header SELECTION_LEVEL_HEADER
        names the pyramid level at which the ground was read, or the level of the code
        pixel counts for a selection without ground pixels. The header
        SELECTION_PARTS_HEADER holds a JSON object with one list per field of the
        selection. Each list gives every part of that kind in the selection's order
        with its full-resolution pixels and its part weight. A class part's pixels are
        the class's pixels in the area. The header
        SELECTION_ALPHA_HEADER holds the alpha of the signature.

    Raises:
        HTTPException: 404 if the area isn't loaded, and 422 if a cell lies outside the
            grid of its pyramid level, a class is unknown, or the selection holds no
            pixel of the area or hardly differs from the whole area.
    """
    loaded: LoadedArea = get_area(area=area)
    level, pixel_part_kinds, part_pixels = read_selection(
        loaded=loaded, selection=selection
    )
    class_ids: list[int] = find_class_ids(loaded=loaded, keys=selection.classes)
    # Add the class parts after the other parts. A class part counts the class's pixels
    # in the area.
    part_kinds: list[str] = pixel_part_kinds + ["classes"] * len(class_ids)
    pixel_totals: list[int] = [
        int(pixels.pixel_counts.sum()) for pixels in part_pixels
    ] + [loaded.labels.classes[class_id].pixels for class_id in class_ids]
    # Refuse a selection without a pixel of the area, which has no mean
    if sum(pixel_totals) == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The selection holds no pixel of the area",
        )
    # Weigh each kind of part alike, and each part within its kind alike
    part_weights: np.ndarray = get_part_weights(
        part_kinds=part_kinds, part_pixels=pixel_totals
    )
    # Calculate the mean of each part with pixels. A class part's mean is the class's
    # mean.
    part_means: list[np.ndarray] = [
        get_part_mean(loaded=loaded, part_pixels=pixels)
        for pixels in part_pixels
        if pixels.pixel_counts.sum() > 0
    ] + [loaded.class_means[class_id] for class_id in class_ids]
    # Calculate the weighted mean (by part weight) of the means of the parts with pixels
    selection_mean: np.ndarray = np.average(
        a=part_means,
        axis=0,
        weights=part_weights[np.array(object=pixel_totals) > 0],
    )
    # Refuse a selection that hardly differs from the whole area, whose signature would
    # point in a random direction
    if not is_distinct_from_area(loaded=loaded, selection_mean=selection_mean):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The selection hardly differs from the whole area",
        )
    # Find the alpha between the class alpha and the ground alpha that the weights of
    # the polygons and the cells give
    alpha: float = get_selection_alpha(
        ground_share=float(
            part_weights[
                np.isin(element=part_kinds, test_elements=["polygons", "cells"])
            ].sum()
        ),
        class_alpha=loaded.metadata.class_signature_alpha,
        ground_alpha=loaded.metadata.ground_signature_alpha,
    )
    # Score every code against the selection's signature
    response: Response = build_score_response(
        loaded=loaded,
        query_vector=get_selection_signature(
            loaded=loaded, selection_mean=selection_mean, alpha=alpha
        ),
        selected_class_ids=class_ids,
    )
    # List each part's pixels and part weight under its kind, in the selection's order
    parts: dict[str, list[dict[str, int | float]]] = {
        kind: [
            {"pixels": pixel_total, "weight": round(float(part_weight), ndigits=4)}
            for part_kind, pixel_total, part_weight in zip(
                part_kinds, pixel_totals, part_weights, strict=True
            )
            if part_kind == kind
        ]
        for kind in Selection.model_fields
    }
    response.headers[SELECTION_LEVEL_HEADER] = str(level)
    response.headers[SELECTION_PARTS_HEADER] = json.dumps(
        obj=parts, separators=(",", ":")
    )
    response.headers[SELECTION_ALPHA_HEADER] = str(alpha)
    return response


@app.post(path="/areas/{area}/cloud", max_body_size=SELECTION_MAX_BODY_BYTES)
def cloud(area: str, cloud_view: CloudView) -> Response:
    """Place every code of an area in the point cloud of the pixels in view.

    With the query of a search, the cloud's first axis is the similarity to the query.
    The API refuses a request body larger than SELECTION_MAX_BODY_BYTES with 413.

    \f

    Args:
        area: ID of a loaded area.
        cloud_view: Polygons of the view and the query of the search that the cloud
            follows, if any (CloudView).

    Returns:
        The binary response of build_cloud_response.

    Raises:
        HTTPException: 404 if the area isn't loaded, and 422 if the view holds fewer
            than CLOUD_MIN_PAIRS different code pairs of the area.
    """
    loaded: LoadedArea = get_area(area=area)
    # Read the view's pixels at the finest level within the budgets
    view: BaseGeometry = cloud_view.view.geometry
    level: int = choose_selection_level(metadata=loaded.metadata, geometry=view)
    stage1_codes, stage2_codes, inverse_lengths, _ = find_selected_pixels(
        release=loaded.release, metadata=loaded.metadata, geometries=[view], level=level
    )
    # Scale the query to unit length, since the cloud axes are unit vectors
    query_vector: np.ndarray | None = None
    if cloud_view.query is not None:
        query_vector = np.array(object=cloud_view.query)
        query_vector = query_vector / np.linalg.norm(x=query_vector)
    # Count the selected pixels of each code pair, one pixel per row
    return build_cloud_response(
        loaded=loaded,
        pairs=count_code_pairs(
            stage1_codes=stage1_codes,
            stage2_codes=stage2_codes,
            inverse_lengths=inverse_lengths,
            pixel_counts=np.ones(shape=len(stage1_codes), dtype=np.int64),
            stage2_count=loaded.metadata.stage2_codes,
        ),
        level=level,
        query_vector=query_vector,
    )


@app.get(path="/areas/{area}/classes/{key}")
def class_scores(area: str, key: str, release: str) -> Response:
    """Score every code of an area in a class's own search.

    The class's own search ranks the area's pixels by the class's signature. The answer
    may be cached for good, since it depends only on the class and the release.

    \f

    Args:
        area: ID of a loaded area.
        key: Key of one of the release's classes.
        release: Name of the area's pinned release.

    Returns:
        HTTP response of the type application/octet-stream. Its body holds the score
        level of every stage-1 code and then of every stage-2 code (little-endian
        uint16 each). The header CLASS_SCALE_HEADER holds the search's score scale,
        which turns a similarity that the page decodes back into a score under the
        class's signature. The header CLASS_SIGNATURE_HEADER lists the 64 values of the
        class's signature, separated by commas. Both are written so that they read back
        as exactly the same number.

    Raises:
        HTTPException: 404 if the area isn't loaded, the release isn't the pinned one or
            the release has no class with the key.
    """
    loaded: LoadedArea = get_area(area=area)
    check_release(area=area, release=release)
    class_id: int | None = find_class_id(loaded=loaded, key=key)
    if class_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown class: {key}"
        )
    # Score every code against the class's signature
    signature: np.ndarray = loaded.class_signatures[class_id]
    encoded_stage1_scores, encoded_stage2_scores = encode_code_scores(
        stage1_means=loaded.stage1_means,
        stage2_codes=loaded.stage2_codes,
        stage1_score_bound=loaded.metadata.stage1_score_bound,
        stage2_score_bound=loaded.metadata.stage2_score_bound,
        query_vector=signature,
    )
    return Response(
        content=encoded_stage1_scores + encoded_stage2_scores,
        media_type="application/octet-stream",
        headers={
            CLASS_SCALE_HEADER: str(
                get_search_scale(
                    stage1_means=loaded.stage1_means,
                    stage2_codes=loaded.stage2_codes,
                    stage1_score_bound=loaded.metadata.stage1_score_bound,
                    stage2_score_bound=loaded.metadata.stage2_score_bound,
                    query_vector=signature,
                )
            ),
            CLASS_SIGNATURE_HEADER: ",".join(str(float(value)) for value in signature),
            "Cache-Control": IMMUTABLE_CACHE_CONTROL,
        },
    )


@app.get(path="/areas/{area}/pixel-info")
def pixel_info(
    area: str,
    release: str,
    packed_id: Annotated[int, Query(ge=0)],
    inverse_length_byte: Annotated[int, Query(ge=0, le=INVERSE_LENGTH_BYTE_MAX)],
    response: Response,
) -> PixelInfo:
    """Give the information on a pixel of an area, such as how likely each class is.

    The pixel is given by its packed ID and inverse length byte, as a code tile holds
    them. The answer may be cached for good, since it depends only on the pixel's codes,
    its inverse length and the release.

    \f

    Args:
        area: ID of a loaded area.
        release: Name of the area's pinned release.
        packed_id: Packed ID of the pixel.
        inverse_length_byte: Inverse length byte of the pixel.
        response: The response, whose headers the function sets.

    Returns:
        The information on the pixel (PixelInfo).

    Raises:
        HTTPException: 404 if the area isn't loaded or the release isn't the pinned
            one, and 422 if the packed ID holds no code pair of the area.
    """
    loaded: LoadedArea = get_area(area=area)
    check_release(area=area, release=release)
    # Split the packed ID into the pixel's two codes
    stage1_code, stage2_code = split_code_ids(
        packed_ids=np.array(object=packed_id), stage2_bits=loaded.metadata.stage2_bits
    )
    # Refuse codes beyond the codebook, which also covers NO_CODE_ID
    if (
        stage1_code >= loaded.metadata.stage1_codes
        or stage2_code >= loaded.metadata.stage2_codes
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The packed ID holds no code pair of the area",
        )
    # Calculate the pixel's approximation from its two codes and its inverse length (64)
    approximation: np.ndarray = (
        loaded.stage1_means[stage1_code] + loaded.stage2_codes[stage2_code]
    ) * decode_inverse_lengths(
        inverse_length_bytes=np.array(object=inverse_length_byte),
        metadata=loaded.metadata,
    )
    # Score the pixel under every class's signature (classes)
    scores: np.ndarray = loaded.class_signatures @ approximation
    probabilities: np.ndarray = get_class_probabilities(
        scores=scores, classes=loaded.labels.classes
    )
    similarities: np.ndarray = get_class_similarities(
        scores=scores, classes=loaded.labels.classes
    )
    # Sort the classes, most probable first (the lower class ID first among equal
    # probabilities)
    most_probable: np.ndarray = np.argsort(a=-probabilities, kind="stable")
    # Find the signature of a selection of this one pixel, which takes the ground alpha
    # like a click. A pixel near the area's mean has no signature.
    signature: list[float] | None = (
        [
            round(float(value), ndigits=4)
            for value in get_selection_signature(
                loaded=loaded,
                selection_mean=approximation,
                alpha=loaded.metadata.ground_signature_alpha,
            )
        ]
        if is_distinct_from_area(loaded=loaded, selection_mean=approximation)
        else None
    )
    response.headers["Cache-Control"] = IMMUTABLE_CACHE_CONTROL
    return PixelInfo(
        classes=[
            PixelClass(
                key=loaded.labels.classes[class_id].key,
                probability=round(float(probabilities[class_id]), ndigits=3),
                similarity=round(float(similarities[class_id]), ndigits=3),
            )
            for class_id in most_probable
        ],
        signature=signature,
    )
