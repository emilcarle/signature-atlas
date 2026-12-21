"""Tests of the fixture area's release against its export (pipeline.stages.release).

They run on the release that the pipeline builds from the fixture's export and query
the release through the search API (api.app). They are skipped where the release
hasn't been built.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
from fastapi.testclient import TestClient
from httpx import Response
from obstore.store import LocalStore
from scipy.stats import spearmanr

from earth_similarity_explorer.api import app as app_module
from earth_similarity_explorer.api.app import LoadedArea, app, load_area
from earth_similarity_explorer.api.search import decode_scores
from earth_similarity_explorer.api.thresholds import (
    PixelCounts,
    get_combination_similarities,
)
from earth_similarity_explorer.api.tiles import decode_inverse_lengths, read_code_tiles
from earth_similarity_explorer.pipeline.codebook import Codebook, get_pixel_errors
from earth_similarity_explorer.pipeline.embeddings import (
    decode_tile,
    find_polygon_ids,
    get_inside_mask,
    list_tile_dirs,
    read_tile,
)
from earth_similarity_explorer.pipeline.stages.release import get_inverse_lengths
from earth_similarity_explorer.settings import (
    AREA_CLOUD_FILE,
    CLASS_SCORES_DIR,
    CLASSES_FILE,
    CLOUD_CENTRE_HEADER,
    CLOUD_SIMILARITY_UNIT_HEADER,
    CODEBOOK_DIR,
    CODES_FILE,
    EMBEDDING_BANDS,
    INVERSE_LENGTH_BYTE_MAX,
    LABELS_DIR,
    NO_CODE_ID,
    POSITION_DTYPE,
    QUERY_HEADER,
    RELEASE_DIR,
    RELEASE_LABELS_FILE,
    RELEASE_METADATA_FILE,
    SCORE_DTYPE,
    SELECTION_LEVEL_HEADER,
    STAGE1_CODES_FILE,
    STAGE2_CODES_FILE,
)
from earth_similarity_explorer.shared.release import (
    ReleaseLabels,
    ReleaseMetadata,
    get_signature,
    get_signature_matrix,
    split_code_ids,
)
from earth_similarity_explorer.shared.search import (
    encode_code_scores,
    get_search_scale,
)

AREA_ID: str = "schlehdorf"

pytestmark = pytest.mark.skipif(
    condition=not (RELEASE_DIR / AREA_ID / RELEASE_METADATA_FILE).exists(),
    reason="the fixture's release has not been built",
)


@dataclass(frozen=True)
class AreaPixels:
    """Every pixel of the area in pixel ID order as the release and the export hold it.

    Attributes:
        codes: Each pixel's codes and inverse length from the release's code tiles as
            one combination per pixel (PixelCounts).
        vectors: Unit vector of each pixel from the export (float32 array, pixels × 64).
        rows: Row of each pixel in the code raster (int64 array, pixels).
        cols: Column of each pixel in the code raster (int64 array, pixels).
    """

    codes: PixelCounts
    vectors: np.ndarray
    rows: np.ndarray
    cols: np.ndarray


# HELPER FUNCTIONS
def get_pixel_scores(
    response: Response, metadata: ReleaseMetadata, pixels: AreaPixels
) -> np.ndarray:
    """Return each pixel's similarity to a search's query as the web page computes it.

    A pixel's similarity is the sum of its two codes' decoded scores times its inverse
    length.

    Args:
        response: Search response of the API whose body starts with one uint16 score per
            stage-1 code and then one per stage-2 code (Response).
        metadata: Metadata of the release (ReleaseMetadata).
        pixels: Every pixel of the area (AreaPixels).

    Returns:
        Similarity of each pixel to the query (float64 array, pixels).
    """
    # The response starts with one score per stage-1 code, then one per stage-2 code
    stage2_start: int = metadata.stage1_codes * np.dtype(SCORE_DTYPE).itemsize
    stage2_end: int = (
        stage2_start + metadata.stage2_codes * np.dtype(SCORE_DTYPE).itemsize
    )
    return get_combination_similarities(
        combinations=pixels.codes,
        stage1_scores=decode_scores(
            encoded_scores=response.content[:stage2_start],
            score_bound=metadata.stage1_score_bound,
        ),
        stage2_scores=decode_scores(
            encoded_scores=response.content[stage2_start:stage2_end],
            score_bound=metadata.stage2_score_bound,
        ),
    )


def get_unit_approximations(loaded: LoadedArea, pixels: AreaPixels) -> np.ndarray:
    """Return each pixel's unit approximation as the release's code tiles give it.

    The approximation's length comes from the pixel's inverse length byte, as the API
    and the web page read it.

    Args:
        loaded: The fixture's release (LoadedArea).
        pixels: Every pixel of the area (AreaPixels).

    Returns:
        Unit approximation of each pixel (float64 array, pixels × 64).
    """
    approximations: np.ndarray = (
        loaded.stage1_means[pixels.codes.stage1_codes]
        + loaded.stage2_codes[pixels.codes.stage2_codes]
    ).astype(np.float64)
    return approximations * pixels.codes.inverse_lengths[:, None]


def read_query(response: Response) -> np.ndarray:
    """Read the query of a search from its response's header QUERY_HEADER.

    Args:
        response: Search response of the API (Response).

    Returns:
        The search's query (float64 array, 64).
    """
    return np.array(
        object=[float(value) for value in response.headers[QUERY_HEADER].split(",")]
    )


# FIXTURES
@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Start the API on the fixture area's release and yield a test client.

    Yields:
        Test client of the running API (TestClient).
    """
    # Serve only the fixture area, whose release the pipeline built in data/release.
    # The default release address leaves out the release name.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            target=app_module, name="PINNED_RELEASES", value={AREA_ID: "unpublished"}
        )
        with TestClient(app=app) as test_client:
            yield test_client


@pytest.fixture(scope="module")
def loaded() -> LoadedArea:
    """Load the fixture's release as the API does.

    Returns:
        The fixture's release with its codebook and metadata (LoadedArea).
    """
    return load_area(release=LocalStore(prefix=RELEASE_DIR / AREA_ID))


@pytest.fixture(scope="module")
def pixels(loaded: LoadedArea) -> AreaPixels:
    """Read each pixel's codes from the release and its vector from the export.

    The full-resolution code tiles are joined into the code raster. Each export tile's
    window is cut out of the code raster, so codes and vectors line up in pixel ID
    order. The code tiles must mark exactly the export's pixels as inside the area.

    Returns:
        Every pixel of the area in pixel ID order (AreaPixels).
    """
    metadata: ReleaseMetadata = loaded.metadata
    # Assemble the full-resolution code tiles into the code raster, outside the area
    # where no tile was written
    packed_ids: np.ndarray = np.full(
        shape=(metadata.height, metadata.width),
        fill_value=NO_CODE_ID,
        dtype=np.uint32,
    )
    inverse_length_bytes: np.ndarray = np.zeros_like(a=packed_ids, dtype=np.uint8)
    size: int = metadata.tile_size_px
    for (col, row), tile in zip(
        metadata.tiles[0],
        read_code_tiles(release=loaded.release, level=0, tiles=metadata.tiles[0]),
        strict=True,
    ):
        window: tuple[slice, slice] = np.s_[
            row * size : (row + 1) * size, col * size : (col + 1) * size
        ]
        packed_ids[window], inverse_length_bytes[window] = tile

    tile_ids: list[np.ndarray] = []
    tile_bytes: list[np.ndarray] = []
    tile_vectors: list[np.ndarray] = []
    tile_rows: list[np.ndarray] = []
    tile_cols: list[np.ndarray] = []
    for tile_dir in list_tile_dirs(area_id=AREA_ID):
        stored, transform = read_tile(tile_dir=tile_dir)
        # Cut the export tile's window out of the code raster, from the tile's top-left
        # corner
        first_row: int = round((metadata.north - transform.f) / metadata.pixel_size_m)
        first_col: int = round((transform.c - metadata.west) / metadata.pixel_size_m)
        window = np.s_[
            first_row : first_row + stored.shape[1],
            first_col : first_col + stored.shape[2],
        ]
        # Keep the pixels inside the area, row by row as the pixel IDs count
        is_inside: np.ndarray = get_inside_mask(stored=stored)
        tile_ids.append(packed_ids[window][is_inside])
        tile_bytes.append(inverse_length_bytes[window][is_inside])
        tile_vectors.append(decode_tile(stored=stored))
        # Each pixel's place in the code raster, in the same order as its codes
        inside_rows, inside_cols = np.nonzero(is_inside)
        tile_rows.append(first_row + inside_rows)
        tile_cols.append(first_col + inside_cols)
    area_ids: np.ndarray = np.concatenate(tile_ids)
    # The code tiles mark exactly the export's pixels as inside the area
    assert not np.any(area_ids == NO_CODE_ID)
    assert len(area_ids) == np.count_nonzero(packed_ids != NO_CODE_ID)

    stage1_codes, stage2_codes = split_code_ids(
        packed_ids=area_ids, stage2_bits=metadata.stage2_bits
    )
    return AreaPixels(
        codes=PixelCounts(
            stage1_codes=stage1_codes,
            stage2_codes=stage2_codes,
            inverse_lengths=decode_inverse_lengths(
                inverse_length_bytes=np.concatenate(tile_bytes), metadata=metadata
            ),
            pixel_counts=np.ones_like(a=area_ids),
        ),
        vectors=np.concatenate(tile_vectors),
        rows=np.concatenate(tile_rows),
        cols=np.concatenate(tile_cols),
    )


@pytest.fixture(scope="module")
def approximation_errors(loaded: LoadedArea, pixels: AreaPixels) -> np.ndarray:
    """Return how far each pixel's approximation in the release lies from the pixel.

    A pixel's error is 1 minus the cosine similarity of the pixel and its approximation.
    The assignment stage measures the error the same way.

    Returns:
        Error of each pixel (float array, pixels).
    """
    return get_pixel_errors(
        vectors=pixels.vectors,
        stage1_ids=pixels.codes.stage1_codes,
        stage2_ids=pixels.codes.stage2_codes,
        # A release holds no stage-1 codes, and the error doesn't use them
        codebook=Codebook(
            stage1_codes=np.empty(shape=(0, len(EMBEDDING_BANDS))),
            stage1_means=loaded.stage1_means,
            stage2_codes=loaded.stage2_codes,
        ),
    )


# TESTS
def test_release_approximates_the_pixels(approximation_errors: np.ndarray) -> None:
    """The release's approximations lie on average within 0.02 of their pixels."""
    assert approximation_errors.mean() <= 0.02


def test_release_holds_the_assigned_codebook(
    pixels: AreaPixels, approximation_errors: np.ndarray
) -> None:
    """The release approximates each pixel as the assignment stage's codes do."""
    # Read each pixel's codes from the code raster and the codebook from the code
    # tables, as the assignment stage wrote them
    with rasterio.open(fp=CODEBOOK_DIR / AREA_ID / CODES_FILE) as source:
        codes: np.ndarray = source.read()
    assigned_errors: np.ndarray = get_pixel_errors(
        vectors=pixels.vectors,
        stage1_ids=codes[0][pixels.rows, pixels.cols],
        stage2_ids=codes[1][pixels.rows, pixels.cols],
        codebook=Codebook(
            stage1_codes=np.empty(shape=(0, len(EMBEDDING_BANDS))),
            stage1_means=pd.read_parquet(
                path=CODEBOOK_DIR / AREA_ID / STAGE1_CODES_FILE, columns=EMBEDDING_BANDS
            ).to_numpy(),
            stage2_codes=pd.read_parquet(
                path=CODEBOOK_DIR / AREA_ID / STAGE2_CODES_FILE, columns=EMBEDDING_BANDS
            ).to_numpy(),
        ),
    )

    np.testing.assert_allclose(actual=approximation_errors, desired=assigned_errors)


def test_labels_file_holds_the_classes_with_their_exact_means() -> None:
    """Each class of the labels file reads back with the labels stage's exact mean."""
    labels: ReleaseLabels = ReleaseLabels.model_validate_json(
        json_data=(RELEASE_DIR / AREA_ID / RELEASE_LABELS_FILE).read_text(
            encoding="utf-8"
        )
    )
    classes: pd.DataFrame = pd.read_parquet(path=LABELS_DIR / AREA_ID / CLASSES_FILE)

    # The labels file names the class table's classes in the same order
    assert [label_class.key for label_class in labels.classes] == [
        f"{label_set}:{code}"
        for label_set, code in zip(classes["label_set"], classes["code"], strict=True)
    ]
    # The JSON numbers read back as exactly the float64 means the thresholds were set
    # with
    np.testing.assert_array_equal(
        actual=[label_class.mean for label_class in labels.classes],
        desired=classes[EMBEDDING_BANDS].to_numpy(),
    )


def test_class_signatures_scores_and_scales_follow_from_the_class_means(
    loaded: LoadedArea,
) -> None:
    """Each class's stored signature, scores and score scale follow from its mean."""
    # Each class's signature from its mean and the area's statistics in the release
    signatures: np.ndarray = get_signature(
        selection_mean=loaded.class_means,
        area_mean=loaded.area_mean,
        signature_matrix=get_signature_matrix(
            covariance=loaded.covariance, alpha=loaded.metadata.class_signature_alpha
        ),
    )

    np.testing.assert_array_equal(actual=loaded.class_signatures, desired=signatures)
    for class_id, release_class in enumerate(loaded.labels.classes):
        # The class's own search, scored as the API scores a search
        codebook: dict[str, np.ndarray | float] = {
            "stage1_means": loaded.stage1_means,
            "stage2_codes": loaded.stage2_codes,
            "stage1_score_bound": loaded.metadata.stage1_score_bound,
            "stage2_score_bound": loaded.metadata.stage2_score_bound,
            "query_vector": signatures[class_id],
        }
        encoded_stage1_scores, encoded_stage2_scores = encode_code_scores(**codebook)
        assert (
            RELEASE_DIR / AREA_ID / CLASS_SCORES_DIR / f"{class_id}.bin"
        ).read_bytes() == encoded_stage1_scores + encoded_stage2_scores
        assert release_class.score_scale == get_search_scale(**codebook)


def test_area_cloud_centres_the_counted_pixels_with_the_widest_spread_first(
    loaded: LoadedArea,
) -> None:
    """The area cloud centres the counted pixels within ±1, the widest axis first."""
    positions: np.ndarray = np.fromfile(
        file=RELEASE_DIR / AREA_ID / AREA_CLOUD_FILE, dtype=POSITION_DTYPE
    ).reshape(-1, len(loaded.metadata.cloud_centre))
    counted: PixelCounts = loaded.combinations

    # Place each combination's pixels at the exact inverse length of their code pair,
    # with which the release fitted the cloud, times the sum of their two codes'
    # positions, minus the centre. The page rounds the inverse length to a byte, which
    # can move a large group of pixels that lies at the radius a hair beyond 1.
    inverse_lengths: np.ndarray = get_inverse_lengths(
        stage1_means=loaded.stage1_means, stage2_codes=loaded.stage2_codes
    )[counted.stage1_codes, counted.stage2_codes]
    places: np.ndarray = (
        inverse_lengths[:, np.newaxis]
        * (
            positions[counted.stage1_codes]
            + positions[loaded.metadata.stage1_codes + counted.stage2_codes]
        )
        - loaded.metadata.cloud_centre
    )
    mean: np.ndarray = np.average(a=places, axis=0, weights=counted.pixel_counts)
    variances: np.ndarray = np.average(
        a=(places - mean) ** 2, axis=0, weights=counted.pixel_counts
    )
    # Share of the pixels within ±1 along each axis, where float32 rounding can put a
    # pixel at the radius a hair beyond 1
    within: np.ndarray = np.average(
        a=np.abs(places) <= 1 + 1e-6, axis=0, weights=counted.pixel_counts
    )

    assert positions.shape[0] == (
        loaded.metadata.stage1_codes + loaded.metadata.stage2_codes
    )
    # The centre is the mean of a sample of the pixels, so the pixels' mean lies near 0
    np.testing.assert_allclose(actual=mean, desired=0, atol=0.01)
    # The radius is the CLOUD_RADIUS_PERCENTILE percentile of the pixels' distances
    # along all three axes together, so nearly all of these distances lie within ±1
    assert within.mean() >= 0.998
    # The first axis is the area's largest principal axis, the third its smallest
    assert variances[0] > variances[1] > variances[2]


def test_inverse_length_byte_matches_the_approximation(
    loaded: LoadedArea, pixels: AreaPixels
) -> None:
    """Each decoded inverse length is within half a byte step of the exact one."""
    inverse_lengths: np.ndarray = get_inverse_lengths(
        stage1_means=loaded.stage1_means, stage2_codes=loaded.stage2_codes
    )[pixels.codes.stage1_codes, pixels.codes.stage2_codes]
    byte_step: float = (
        loaded.metadata.inverse_length_max - loaded.metadata.inverse_length_min
    ) / INVERSE_LENGTH_BYTE_MAX

    # A little more than half a step, for the float32 codebook
    differences: np.ndarray = np.abs(pixels.codes.inverse_lengths - inverse_lengths)
    assert differences.max() <= byte_step / 2 + 1e-6


def test_code_pixel_counts_count_the_pixels_of_their_level(loaded: LoadedArea) -> None:
    """The API's code pixel counts are those of the code tiles at their level."""
    metadata: ReleaseMetadata = loaded.metadata
    level: int = metadata.code_pixel_counts_level
    # Keep the packed ID and the inverse length byte of each pixel inside the area
    tile_ids: list[np.ndarray] = []
    tile_bytes: list[np.ndarray] = []
    for packed_ids, inverse_length_bytes in read_code_tiles(
        release=loaded.release, level=level, tiles=metadata.tiles[level]
    ):
        is_in_area: np.ndarray = packed_ids != NO_CODE_ID
        tile_ids.append(packed_ids[is_in_area])
        tile_bytes.append(inverse_length_bytes[is_in_area])
    # Count the pixels of each different packed ID and byte, sorted by ID and then byte
    combinations, pixel_counts = np.unique(
        ar=np.stack(arrays=[np.concatenate(tile_ids), np.concatenate(tile_bytes)]),
        axis=1,
        return_counts=True,
    )
    stage1_codes, stage2_codes = split_code_ids(
        packed_ids=combinations[0], stage2_bits=metadata.stage2_bits
    )

    np.testing.assert_array_equal(
        actual=loaded.combinations.stage1_codes, desired=stage1_codes
    )
    np.testing.assert_array_equal(
        actual=loaded.combinations.stage2_codes, desired=stage2_codes
    )
    np.testing.assert_array_equal(
        actual=loaded.combinations.inverse_lengths,
        desired=decode_inverse_lengths(
            inverse_length_bytes=combinations[1], metadata=metadata
        ),
    )
    np.testing.assert_array_equal(
        actual=loaded.combinations.pixel_counts, desired=pixel_counts
    )


def test_click_scores_follow_the_codebook(
    client: TestClient, loaded: LoadedArea, pixels: AreaPixels
) -> None:
    """Over ten clicks, scores rank the pixels as their unit approximations do."""
    clicked: np.ndarray = np.random.default_rng(seed=0).choice(
        a=len(pixels.vectors), size=10, replace=False
    )
    approximations: np.ndarray = get_unit_approximations(loaded=loaded, pixels=pixels)

    rank_correlations: list[float] = []
    # Send each clicked pixel as a cell at level 0, as the web page sends a click
    for col, row in zip(pixels.cols[clicked], pixels.rows[clicked], strict=True):
        response: Response = client.post(
            url=f"/areas/{AREA_ID}/similar",
            json={"cells": [[0, int(col), int(row)]]},
        )
        api_scores: np.ndarray = get_pixel_scores(
            response=response, metadata=loaded.metadata, pixels=pixels
        )
        exact_scores: np.ndarray = approximations @ read_query(response=response)
        rank_correlations.append(float(spearmanr(a=api_scores, b=exact_scores)[0]))

    # The score levels and the inverse length byte only swap pixels of nearly equal
    # scores
    assert min(rank_correlations) >= 0.999, rank_correlations


def test_selection_query_is_the_signature_of_its_pixels(
    client: TestClient, loaded: LoadedArea, pixels: AreaPixels
) -> None:
    """A km² selection is scored by the signature of its pixels' mean."""
    # A square on the shore of Kochelsee in UTM metres, whose edges fall between pixel
    # centres
    square: shapely.Polygon = shapely.box(
        xmin=674000, ymin=5280000, xmax=675000, ymax=5281000
    )
    # Mark the pixels whose centres lie in the square, as the API selects them
    is_selected: np.ndarray = (
        find_polygon_ids(polygons=[square], tile_dirs=list_tile_dirs(area_id=AREA_ID))
        == 0
    )

    response: Response = client.post(
        url=f"/areas/{AREA_ID}/similar",
        json={
            "polygons": {
                "type": "MultiPolygon",
                "coordinates": [[list(square.exterior.coords)]],
            }
        },
    )
    approximations: np.ndarray = get_unit_approximations(loaded=loaded, pixels=pixels)
    api_scores: np.ndarray = get_pixel_scores(
        response=response, metadata=loaded.metadata, pixels=pixels
    )

    # The query is the signature of the selected pixels' mean, with the ground alpha
    # since the square holds ground pixels only. The test adds the float32
    # codes in another order than the API, and the signature matrix enlarges that
    # rounding to about 1e-7
    np.testing.assert_allclose(
        actual=read_query(response=response),
        desired=get_signature(
            selection_mean=approximations[is_selected].mean(axis=0),
            area_mean=loaded.area_mean,
            signature_matrix=get_signature_matrix(
                covariance=loaded.covariance,
                alpha=loaded.metadata.ground_signature_alpha,
            ),
        ),
        atol=1e-5,
    )
    # The scores rank the pixels as their unit approximations do under that query
    rank_correlation: float = float(
        spearmanr(a=api_scores, b=approximations @ read_query(response=response))[0]
    )
    assert rank_correlation >= 0.999


def test_cloud_places_a_selections_pixels_by_their_similarity_on_the_first_axis(
    client: TestClient, loaded: LoadedArea, pixels: AreaPixels
) -> None:
    """With its search's query, a km² cloud places each pixel by its page similarity."""
    # The square of the selection test, read at full resolution
    square: shapely.Polygon = shapely.box(
        xmin=674000, ymin=5280000, xmax=675000, ymax=5281000
    )
    is_selected: np.ndarray = (
        find_polygon_ids(polygons=[square], tile_dirs=list_tile_dirs(area_id=AREA_ID))
        == 0
    )
    polygons: dict = {
        "type": "MultiPolygon",
        "coordinates": [[list(square.exterior.coords)]],
    }
    search: Response = client.post(
        url=f"/areas/{AREA_ID}/similar", json={"polygons": polygons}
    )

    response: Response = client.post(
        url=f"/areas/{AREA_ID}/cloud",
        json={
            "view": polygons,
            "query": read_query(response=search).tolist(),
        },
    )

    # Place each selected pixel as the page will, at its inverse length times the sum
    # of its two codes' positions, minus the centre. The positions come first in the
    # body, three values per code, and the cloud classes follow.
    positions: np.ndarray = np.frombuffer(
        buffer=response.content,
        dtype=POSITION_DTYPE,
        count=3 * (loaded.metadata.stage1_codes + loaded.metadata.stage2_codes),
    ).reshape(-1, 3)
    centre: np.ndarray = np.array(
        object=response.headers[CLOUD_CENTRE_HEADER].split(","), dtype=float
    )
    codes: PixelCounts = pixels.codes
    places: np.ndarray = (
        codes.inverse_lengths[is_selected, np.newaxis]
        * (
            positions[codes.stage1_codes[is_selected]]
            + positions[loaded.metadata.stage1_codes + codes.stage2_codes[is_selected]]
        )
        - centre
    )
    similarities: np.ndarray = get_pixel_scores(
        response=search, metadata=loaded.metadata, pixels=pixels
    )[is_selected]
    unit: float = float(response.headers[CLOUD_SIMILARITY_UNIT_HEADER])
    assert response.headers[SELECTION_LEVEL_HEADER] == "0"
    # Along the first axis each pixel lies at its similarity, so the slider's threshold
    # is a plane across it. The 16-bit scores leave a difference of about 2e-5.
    np.testing.assert_allclose(
        actual=places[:, 0], desired=similarities / unit - centre[0], atol=1e-4
    )
    # The centre is the pixels' mean. The radius that the three axes share holds nearly
    # all pixels within ±1. Pixels that share a code pair can lie exactly at the radius,
    # where float32 rounding puts them a hair beyond 1.
    np.testing.assert_allclose(actual=places.mean(axis=0), desired=0, atol=1e-6)
    assert np.mean(np.abs(places) <= 1 + 1e-6) >= 0.998
