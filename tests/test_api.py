"""Tests of the search API (api.app)."""

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import shapely
from fastapi.testclient import TestClient
from httpx import Response

from earth_similarity_explorer.api import app as app_module
from earth_similarity_explorer.api.search import decode_scores
from earth_similarity_explorer.pipeline.stages.release import (
    encode_code_tile,
    pack_code_ids,
)
from earth_similarity_explorer.settings import (
    AREA_STATISTICS_BIN_FILE,
    AREA_STATISTICS_DTYPE,
    BODY_HASH_HEADER,
    CLASS_SCALE_HEADER,
    CLASS_SIGNATURE_HEADER,
    CLOUD_CENTRE_HEADER,
    CLOUD_EXPLAINED_VARIANCE_HEADER,
    CLOUD_SIMILARITY_UNIT_HEADER,
    CODE_PIXEL_COUNTS_DTYPE,
    CODE_PIXEL_COUNTS_FILE,
    CODE_TILES_DIR,
    CODEBOOK_BIN_FILE,
    CODEBOOK_DTYPE,
    CODES_NODATA,
    EMBEDDING_BANDS,
    IMMUTABLE_CACHE_CONTROL,
    LABELLED_PIXELS_FILE,
    NO_CODE_ID,
    POSITION_DTYPE,
    QUERY_HEADER,
    RELEASE_LABELS_FILE,
    RELEASE_METADATA_FILE,
    SCORE_DTYPE,
    SELECTION_ALPHA_HEADER,
    SELECTION_LEVEL_HEADER,
    SELECTION_MAX_BODY_BYTES,
    SELECTION_MAX_CELLS,
    SELECTION_MAX_CLASSES,
    SELECTION_MAX_POLYGONS,
    SELECTION_MAX_SIMILAR,
    SELECTION_PARTS_HEADER,
    SITE_ORIGIN,
    SLIDER_DTYPE,
    SLIDER_MARKS_HEADER,
    SLIDER_STEPS,
)
from earth_similarity_explorer.shared.release import (
    ReleaseClass,
    ReleaseLabels,
    ReleaseLabelSet,
    ReleaseMetadata,
    get_labelled_pixels_dtype,
)

# The top row of the test area's tile, which selects the pixels (0, 0) and (1, 1)
TOP_ROW: dict = {
    "type": "MultiPolygon",
    "coordinates": [[[[0, 10], [20, 10], [20, 20], [0, 20], [0, 10]]]],
}
# The whole tile, which selects the area's three pixels
WHOLE_TILE: dict = {
    "type": "MultiPolygon",
    "coordinates": [[[[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]]]],
}
# The right column of the tile, which selects the pixels (1, 1) and (2, 0)
RIGHT_COLUMN: dict = {
    "type": "MultiPolygon",
    "coordinates": [[[[10, 0], [20, 0], [20, 20], [10, 20], [10, 0]]]],
}
# The query of the top row's search, which points north-east
NORTH_EAST: list[float] = [2**-0.5, 2**-0.5] + [0.0] * 62

# The inverse length that the fixture's inverse length byte 12 stands for
INVERSE_LENGTH: float = 0.9 + 12 / 255 * 0.2


# HELPER FUNCTIONS
def read_cloud_body(response: Response) -> tuple[np.ndarray, list[dict]]:
    """Split the body of a cloud of the test area into code positions and classes.

    Args:
        response: Response to a cloud request for the test area.

    Returns:
        positions: Cloud position of each of the area's 5 codes (float32 array, codes ×
            3).
        cloud_classes: The cloud classes as the API lists them (list of dicts).
    """
    # The 3 stage-1 and 2 stage-2 codes take three float32 values each
    position_bytes: int = 5 * 3 * np.dtype(POSITION_DTYPE).itemsize
    positions: np.ndarray = np.frombuffer(
        buffer=response.content[:position_bytes], dtype=POSITION_DTYPE
    ).reshape(5, 3)
    cloud_classes: list[dict] = json.loads(s=response.content[position_bytes:])
    return positions, cloud_classes


def read_query(response: Response) -> np.ndarray:
    """Read the query of a search from its response's header.

    Args:
        response: Response to a search.

    Returns:
        The search's query (float64 array, 64).
    """
    return np.array(object=response.headers[QUERY_HEADER].split(","), dtype=float)


# FIXTURES
@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Start the API on a tiny area named test and yield a test client of the API.

    The area has 3 stage-1 means that point east, north and west. Its 2 short stage-2
    codes point east and north. All of them lie in the bands A00 and A01. The only code
    tile has 2 × 2 pixels of 10 m with these code pairs (stage-1 code, stage-2 code)
    and · for the pixel outside the area.

                 x 0–10   10–20
        y 10–20  (0, 0)   (1, 1)
        y 0–10     ·      (2, 0)

    Every pixel has the inverse length byte 12, and the code pixel counts count the
    tile's pixels at level 0. The area's three pixels are also its labelled pixels. In
    the one label set, class 0 (key test-set:W) holds the pixel (2, 0) and class 1 (key
    test-set:R) the other two. The mean of class W points west and the mean of class R
    points north-east. The probability of W rises from 0 to 1 between the scores -1 and
    1, and that of R stays at 0.5. The threshold of W is 0 and that of R is 0.5. The
    area statistics have the mean 0 and the covariance
    I, so a selection's signature points along the selection's mean. The API serves
    the area's release v1, which lies in tmp_path/test/v1.

    Yields:
        Test client of the running API (TestClient).
    """
    # Stage-1 means that point east, north and west, and two short stage-2 codes that
    # point east and north
    codebook: np.ndarray = np.zeros(shape=(5, len(EMBEDDING_BANDS)), dtype=np.float32)
    codebook[:, :2] = [[1, 0], [0, 1], [-1, 0], [0.1, 0], [0, 0.1]]
    metadata: ReleaseMetadata = ReleaseMetadata(
        epsg=32632,
        west=0.0,
        north=20.0,
        pixel_size_m=10.0,
        width=2,
        height=2,
        stage1_codes=3,
        stage2_codes=2,
        stage2_bits=1,
        tile_size_px=2,
        tiles=[[(0, 0)]],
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
    release_dir: Path = tmp_path / "test" / "v1"
    release_dir.mkdir(parents=True)
    (release_dir / CODEBOOK_BIN_FILE).write_bytes(
        data=codebook.astype(dtype=CODEBOOK_DTYPE).tobytes()
    )
    (release_dir / RELEASE_METADATA_FILE).write_text(
        data=metadata.model_dump_json(), encoding="utf-8"
    )
    # The area's mean (a row of zeros) above its covariance (I, 64 × 64)
    (release_dir / AREA_STATISTICS_BIN_FILE).write_bytes(
        data=np.vstack(
            [np.zeros(shape=len(EMBEDDING_BANDS)), np.eye(N=len(EMBEDDING_BANDS))]
        )
        .astype(dtype=AREA_STATISTICS_DTYPE)
        .tobytes()
    )
    # The codes (2 bands × 2 × 2) of the only tile, with the same inverse length byte
    # for every pixel
    level_dir: Path = release_dir / CODE_TILES_DIR / "0"
    level_dir.mkdir(parents=True)
    (level_dir / "0_0.png").write_bytes(
        data=encode_code_tile(
            packed_ids=pack_code_ids(
                codes=np.array(
                    object=[[[0, 1], [CODES_NODATA, 2]], [[0, 1], [CODES_NODATA, 0]]],
                    dtype=np.uint16,
                ),
                stage2_bits=1,
            ),
            inverse_length_bytes=np.full(shape=(2, 2), fill_value=12, dtype=np.uint8),
        )
    )

    # The pixels counted per packed ID and inverse length byte. The pairs (0, 0), (1, 1)
    # and (2, 0) have the packed IDs 0, 3 and 4 with one stage-2 bit.
    (release_dir / CODE_PIXEL_COUNTS_FILE).write_bytes(
        data=np.array(
            object=[(0, 12, 1), (3, 12, 1), (4, 12, 1)], dtype=CODE_PIXEL_COUNTS_DTYPE
        ).tobytes()
    )

    # One label set with the classes W (class ID 0) and R (class ID 1)
    labels: ReleaseLabels = ReleaseLabels(
        label_sets=[
            ReleaseLabelSet(
                id="test-set",
                name="Test",
                source="Test map",
                producer="Tests",
                url="https://example.org",
                license="CC BY 4.0",
                attribution="Tests",
                changes="None",
            )
        ],
        classes=[
            ReleaseClass(
                key=f"test-set:{code}",
                label_set="test-set",
                name=code,
                pixels=pixels,
                best_f1=1.0,
                threshold=threshold,
                score_min=-1.0,
                score_max=1.0,
                curve_scores=curve_scores,
                curve_probabilities=curve_probabilities,
                mean=[*direction, *[0.0] * (len(EMBEDDING_BANDS) - 2)],
                # With the area's mean at 0 and its covariance I, a class's signature
                # is its mean scaled to unit length. The API doesn't read the score
                # scale.
                signature=[
                    *(np.array(object=direction) / np.linalg.norm(x=direction)),
                    *[0.0] * (len(EMBEDDING_BANDS) - 2),
                ],
                score_scale=1.0,
            )
            # The probability of W rises from 0 to 1 between the scores -1 and 1, and
            # that of R stays at 0.5. Both classes score from -1 to 1 in the area. W's
            # mean points west and R's north-east.
            for code, pixels, threshold, curve_scores, curve_probabilities, direction in [
                ("W", 1, 0.0, [-1.0, 1.0], [0.0, 1.0], [-1.0, 0.0]),
                ("R", 2, 0.5, [0.0], [0.5], [1.0, 1.0]),
            ]
        ],
    )
    (release_dir / RELEASE_LABELS_FILE).write_text(
        data=labels.model_dump_json(), encoding="utf-8"
    )
    # The area's three pixels as labelled pixels with their class IDs in the one label
    # set
    (release_dir / LABELLED_PIXELS_FILE).write_bytes(
        data=np.array(
            object=[(0, 12, [1]), (3, 12, [1]), (4, 12, [0])],
            dtype=get_labelled_pixels_dtype(label_set_count=1),
        ).tobytes()
    )

    # The lifespan loads the pinned release of the test area from tmp_path instead of
    # the pinned releases from data/release
    monkeypatch.setattr(target=app_module, name="PINNED_RELEASES", value={"test": "v1"})
    monkeypatch.setenv(
        name="RELEASE_URL", value=f"{tmp_path.as_uri()}/{{area}}/{{release}}"
    )
    # Entering the with block runs the lifespan, leaving it shuts the API down
    with TestClient(app=app_module.app) as test_client:
        yield test_client


# TESTS
def test_health_lists_each_loaded_area_with_its_release_codebook_and_label_sets(
    client: TestClient,
) -> None:
    """The health check reports every area's pinned release, codebook and label sets."""
    response: Response = client.get(url="/health")

    assert response.json() == {
        "status": "ok",
        "areas": {
            "test": {
                "release": "v1",
                "stage1_codes": 3,
                "stage2_codes": 2,
                "label_sets": ["test-set"],
            }
        },
    }


def test_the_site_may_send_searches_with_the_body_hash_and_read_their_headers(
    client: TestClient,
) -> None:
    """The site's origin may post the body hash and read the API's response headers."""
    # The browser first asks whether the site may post JSON with the body hash
    preflight: Response = client.options(
        url="/areas/test/similar",
        headers={
            "Origin": SITE_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": f"content-type, {BODY_HASH_HEADER}",
        },
    )
    # The browser then lets the page read the headers that the answer exposes
    response: Response = client.post(
        url="/areas/test/similar",
        headers={"Origin": SITE_ORIGIN},
        json={
            "polygons": {
                "type": "MultiPolygon",
                "coordinates": [[[[10, 0], [20, 0], [20, 10], [10, 10], [10, 0]]]],
            }
        },
    )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == SITE_ORIGIN
    assert response.headers["access-control-allow-origin"] == SITE_ORIGIN
    assert set(response.headers["access-control-expose-headers"].split(", ")) == {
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
    }


def test_similar_returns_the_stage1_then_the_stage2_scores_as_16_bit_integers(
    client: TestClient,
) -> None:
    """A search returns one uint16 score per stage-1 code and then per stage-2 code."""
    # The bottom-right pixel's pair (west plus a short east) points west, so the stage-1
    # means score −1, 0 and 1 (bound 1) and the stage-2 codes −0.1 and 0 (bound 0.1)
    response: Response = client.post(
        url="/areas/test/similar",
        json={
            "polygons": {
                "type": "MultiPolygon",
                "coordinates": [[[[10, 0], [20, 0], [20, 10], [10, 10], [10, 0]]]],
            }
        },
    )

    assert response.headers["content-type"] == "application/octet-stream"
    levels: np.ndarray = np.frombuffer(
        buffer=response.content, dtype=SCORE_DTYPE, count=5
    )
    assert levels.tolist() == [0, 32768, 65535, 0, 32768]


def test_similar_ends_with_the_slider_thresholds_and_their_shares_of_the_area(
    client: TestClient,
) -> None:
    """The scores are followed by the float32 slider thresholds and their shares."""
    # The same pixel as above. With the inverse length 0.9094 (byte 12) the area's three
    # pixels (0, 0), (1, 1) and (2, 0) have the similarities (−1 − 0.1) · 0.9094, 0 and
    # (1 − 0.1) · 0.9094, so a third of the area lies at the top.
    response: Response = client.post(
        url="/areas/test/similar",
        json={
            "polygons": {
                "type": "MultiPolygon",
                "coordinates": [[[[10, 0], [20, 0], [20, 10], [10, 10], [10, 0]]]],
            }
        },
    )

    # The table follows the 5 scores of 2 bytes each
    table: np.ndarray = np.frombuffer(
        buffer=response.content, dtype=SLIDER_DTYPE, offset=10
    )
    assert len(table) == 2 * (SLIDER_STEPS + 1)
    thresholds, highlighted_shares = np.split(ary=table, indices_or_sections=2)
    # The first position highlights the whole area from the lowest similarity, the last
    # the most similar third
    np.testing.assert_allclose(
        actual=thresholds[[0, -1]], desired=[-1.1 * 0.9094, 0.9 * 0.9094], atol=1e-4
    )
    np.testing.assert_allclose(
        actual=highlighted_shares[[0, -1]], desired=[1, 1 / 3], rtol=1e-6
    )


def test_similar_names_the_classes_it_finds_better_than_chance_in_a_header(
    client: TestClient,
) -> None:
    """A search's class marks give each class's key, slider position and F1."""
    # The same pixel as above, the most similar pixel and the only one of class W. The
    # middle pixel's similarity 0 lies 1.1 / 2.0 of the way from the lowest to the
    # highest similarity, at position 550 of 1,000. Position 551 is the first to light
    # only the top third, where class W has the F1 1. Class R is found best by lighting
    # the whole area, which is no better than chance.
    response: Response = client.post(
        url="/areas/test/similar",
        json={
            "polygons": {
                "type": "MultiPolygon",
                "coordinates": [[[[10, 0], [20, 0], [20, 10], [10, 10], [10, 0]]]],
            }
        },
    )

    assert json.loads(s=response.headers[SLIDER_MARKS_HEADER]) == [
        {"key": "test-set:W", "position": 551, "f1": 1.0}
    ]


def test_similar_to_selection_scores_the_codes_against_the_mean_of_its_pixels(
    client: TestClient,
) -> None:
    """A selection is scored by its pixels' mean and names the level it was read at."""
    # The top row selects an east pixel (1.1, 0) and a north pixel (0, 1.1), whose mean
    # points north-east. The stage-1 means then score 0.707, 0.707 and −0.707 (bound 1),
    # the stage-2 codes 0.0707 and 0.0707 (bound 0.1). The score scale √2 stretches
    # both stages to their bounds, so the levels are the highest and the lowest
    response: Response = client.post(
        url="/areas/test/similar", json={"polygons": TOP_ROW}
    )

    assert response.headers[SELECTION_LEVEL_HEADER] == "0"
    levels: np.ndarray = np.frombuffer(
        buffer=response.content, dtype=SCORE_DTYPE, count=5
    )
    assert levels.tolist() == [65535, 65535, 0, 65535, 65535]


def test_similar_part_scores_the_codes_against_the_mean_of_the_highlighted_pixels(
    client: TestClient,
) -> None:
    """A similar part is scored by the mean of the pixels its search highlights."""
    # The top row's search has the query north-east and the score scale √2, which
    # scores the top row's pixels (1.1, 0) and (0, 1.1) at about 1.1 and the bottom
    # pixel (−0.9, 0) at about −0.9. The threshold 0 therefore highlights the top row,
    # whose mean is scored as above.
    response: Response = client.post(
        url="/areas/test/similar",
        json={"similar": [{"query": NORTH_EAST, "threshold": 0.0}]},
    )

    levels: np.ndarray = np.frombuffer(
        buffer=response.content, dtype=SCORE_DTYPE, count=5
    )
    assert levels.tolist() == [65535, 65535, 0, 65535, 65535]
    # Without ground pixels the level is that of the code pixel counts
    assert response.headers[SELECTION_LEVEL_HEADER] == "0"


def test_similar_scores_the_codes_against_the_weighted_mean_of_the_part_means(
    client: TestClient,
) -> None:
    """A selection's mean weighs each part's mean by its part weight."""
    # The cell (0, 0) is the east pixel (1.1, 0). The polygon holds the east and the
    # north pixel, whose mean is (0.55, 0.55). Cells and polygons weigh a half each, so
    # the mean (0.825, 0.275) points along (3, 1). Counted once per pixel, it would
    # point north-east.
    response: Response = client.post(
        url="/areas/test/similar", json={"cells": [[0, 0, 0]], "polygons": TOP_ROW}
    )

    np.testing.assert_allclose(
        actual=read_query(response=response)[:2],
        desired=np.array(object=[3, 1]) / 10**0.5,
    )


@pytest.mark.parametrize(
    argnames=("selection", "expected_parts"),
    argvalues=[
        # Two polygons share the polygons' weight, and the pixel (0, 0) counts in both
        (
            {
                "polygons": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        TOP_ROW["coordinates"][0],
                        RIGHT_COLUMN["coordinates"][0],
                    ],
                }
            },
            {
                "polygons": [
                    {"pixels": 2, "weight": 0.5},
                    {"pixels": 2, "weight": 0.5},
                ],
                "cells": [],
            },
        ),
        # Cells, a polygon and a class weigh a third each. R covers 2 pixels of the area
        (
            {"cells": [[0, 1, 1]], "polygons": TOP_ROW, "classes": ["test-set:R"]},
            {
                "polygons": [{"pixels": 2, "weight": 0.3333}],
                "cells": [{"pixels": 1, "weight": 0.3333}],
                "classes": [{"pixels": 2, "weight": 0.3333}],
            },
        ),
        # A polygon beyond the raster has no pixels and weighs nothing
        (
            {
                "cells": [[0, 0, 0]],
                "polygons": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        [[[100, 100], [200, 100], [200, 200], [100, 200], [100, 100]]]
                    ],
                },
            },
            {
                "polygons": [{"pixels": 0, "weight": 0.0}],
                "cells": [{"pixels": 1, "weight": 1.0}],
            },
        ),
    ],
    ids=["two-polygons", "three-kinds", "empty-polygon"],
)
def test_similar_lists_the_pixels_and_part_weight_of_each_part_by_kind(
    client: TestClient, selection: dict, expected_parts: dict
) -> None:
    """The parts header gives each part's pixels and weight under its kind, in order."""
    response: Response = client.post(url="/areas/test/similar", json=selection)

    assert json.loads(s=response.headers[SELECTION_PARTS_HEADER]) == {
        "cells": [],
        "polygons": [],
        "similar": [],
        "classes": [],
        **expected_parts,
    }


def test_class_part_adds_the_class_mean(client: TestClient) -> None:
    """A class part adds its class's mean, not the pixels its own search highlights."""
    # The cell (1, 0) is the north pixel, at about (0, 1.0) after its inverse length.
    # The class W adds its mean (−1, 0). Both weigh a half, so the mean points
    # north-west. The pixels that W's own search highlights lie nearer the area's mean
    # than W's mean does, and their mean would turn the query towards north.
    response: Response = client.post(
        url="/areas/test/similar",
        json={"cells": [[0, 1, 0]], "classes": ["test-set:W"]},
    )

    np.testing.assert_allclose(
        actual=read_query(response=response)[:2],
        desired=np.array(object=[-1, 1]) / 2**0.5,
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    argnames=("selection", "expected_alpha"),
    argvalues=[
        # Ground parts only take the ground alpha
        ({"polygons": TOP_ROW}, 3.0),
        # A class part only takes the class alpha
        ({"classes": ["test-set:R"]}, 0.003),
        # A polygon and a class weigh a half each
        ({"polygons": TOP_ROW, "classes": ["test-set:R"]}, (0.003 * 3.0) ** 0.5),
    ],
    ids=["ground-only", "class-only", "ground-and-class"],
)
def test_alpha_moves_from_the_class_alpha_to_the_ground_alpha_by_the_ground_weight(
    client: TestClient, selection: dict, expected_alpha: float
) -> None:
    """The alpha header follows the part weights of the polygons and cells."""
    response: Response = client.post(url="/areas/test/similar", json=selection)

    assert float(response.headers[SELECTION_ALPHA_HEADER]) == pytest.approx(
        expected=expected_alpha
    )


def test_selected_pixels_count_the_full_resolution_pixels_they_stand_for(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pixels of a coarser level count as many full-resolution pixels as they cover."""
    # Code pixel counts at level 1 make each of the two top-row pixels that the similar
    # part highlights stand for 4 pixels. The clicked west pixel at level 0 stands for
    # 1.
    loaded: app_module.LoadedArea = app_module.app.state.areas["test"]
    monkeypatch.setitem(
        app_module.app.state.areas,
        "test",
        dataclasses.replace(
            loaded,
            metadata=loaded.metadata.model_copy(update={"code_pixel_counts_level": 1}),
        ),
    )

    response: Response = client.post(
        url="/areas/test/similar",
        json={
            "cells": [[0, 1, 1]],
            "similar": [{"query": NORTH_EAST, "threshold": 0.0}],
        },
    )

    parts: dict = json.loads(s=response.headers[SELECTION_PARTS_HEADER])
    assert parts["cells"][0]["pixels"] == 1
    assert parts["similar"][0]["pixels"] == 8
    # The level is that of the ground, which holds the clicked pixel
    assert response.headers[SELECTION_LEVEL_HEADER] == "0"


@pytest.mark.parametrize(
    argnames=("url", "body", "status_code"),
    argvalues=[
        # An area without a release
        ("/areas/nowhere/similar", {"polygons": TOP_ROW}, 404),
        # Nothing selected
        ("/areas/test/similar", {}, 422),
        # A polygon beyond the raster, which reaches into no tile
        (
            "/areas/test/similar",
            {
                "polygons": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        [[[100, 100], [200, 100], [200, 200], [100, 200], [100, 100]]]
                    ],
                }
            },
            422,
        ),
        # A cell on the tile's only pixel outside the area
        ("/areas/test/similar", {"cells": [[0, 0, 1]]}, 422),
        # Cells at a level that the pyramid lacks and beyond the raster's edge
        ("/areas/test/similar", {"cells": [[1, 0, 0]]}, 422),
        ("/areas/test/similar", {"cells": [[0, 2, 0]]}, 422),
        # A similar part above the largest similarity of any pixel, about 1.1 times 1.1
        (
            "/areas/test/similar",
            {"similar": [{"query": NORTH_EAST, "threshold": 2.0}]},
            422,
        ),
        # A class that the release lacks
        ("/areas/test/similar", {"classes": ["test-set:X"]}, 422),
    ],
)
def test_similar_rejects_selections_without_pixels_or_with_unknown_parts(
    client: TestClient, url: str, body: dict, status_code: int
) -> None:
    """A selection without pixels of a loaded area or with unknown parts is refused."""
    response: Response = client.post(url=url, json=body)

    assert response.status_code == status_code


@pytest.mark.parametrize(
    argnames=("url", "body"),
    argvalues=[
        ("/areas/test/similar", {"polygons": TOP_ROW}),
        # A threshold below every pixel's similarity highlights the whole area
        (
            "/areas/test/similar",
            {"similar": [{"query": NORTH_EAST, "threshold": -2.0}]},
        ),
    ],
)
def test_searches_refuse_selections_that_hardly_differ_from_the_whole_area(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    body: dict,
) -> None:
    """A selection or highlight whose mean lies near the area's mean is refused."""
    # Every selection of the test area lies within this distance of the area's mean
    monkeypatch.setattr(target=app_module, name="SIGNATURE_MIN_DIFFERENCE", value=10.0)

    response: Response = client.post(url=url, json=body)

    assert response.status_code == 422


@pytest.mark.parametrize(
    argnames=("url", "body", "status_code"),
    argvalues=[
        # The largest selection the model accepts holds SELECTION_MAX_POLYGONS circles
        # of 197 vertices around the top row's pixel centres, with coordinates in full
        # precision, SELECTION_MAX_CELLS cells with two-digit levels and seven-digit
        # columns and rows, SELECTION_MAX_SIMILAR similar parts and
        # SELECTION_MAX_CLASSES class keys. The API reads the body and then refuses the
        # cells, which lie beyond the test area.
        (
            "/areas/test/similar",
            json.dumps(
                obj={
                    "cells": [[10, 1_000_000, 1_000_000]] * SELECTION_MAX_CELLS,
                    "polygons": {
                        "type": "MultiPolygon",
                        "coordinates": [
                            [
                                shapely.Point(10, 15)
                                .buffer(distance=7, quad_segs=49)
                                .exterior.coords[:]
                            ]
                        ]
                        * SELECTION_MAX_POLYGONS,
                    },
                    "similar": [{"query": NORTH_EAST, "threshold": 0.123456789}]
                    * SELECTION_MAX_SIMILAR,
                    "classes": ["lbm-de-2024-land-cover:B110"] * SELECTION_MAX_CLASSES,
                }
            ),
            422,
        ),
        # One byte more than the limit, for a search and for a cloud
        ("/areas/test/similar", "x" * (SELECTION_MAX_BODY_BYTES + 1), 413),
        ("/areas/test/cloud", "x" * (SELECTION_MAX_BODY_BYTES + 1), 413),
    ],
)
def test_selections_refuse_bodies_larger_than_any_valid_selection(
    client: TestClient, url: str, body: str, status_code: int
) -> None:
    """A body above the size limit is refused but the largest valid one is read."""
    response: Response = client.post(
        url=url,
        content=body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == status_code


def test_cloud_without_a_query_places_the_selected_pixels_filling_the_radius(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cloud without a query places its pixels at ±1 on its first principal axis."""
    # The top row selects two pairs, below the minimum of real selections
    monkeypatch.setattr(target=app_module, name="CLOUD_MIN_PAIRS", value=2)

    # The pairs (0, 0) at (1.1, 0) and (1, 1) at (0, 1.1) differ only along the
    # diagonal, so the first axis explains all their variance and each pixel lies one
    # radius from the centre along it
    response: Response = client.post(
        url="/areas/test/cloud",
        json={"view": TOP_ROW},
    )

    assert response.headers[SELECTION_LEVEL_HEADER] == "0"
    assert response.headers[CLOUD_EXPLAINED_VARIANCE_HEADER] == "1.0000,0.0000,0.0000"
    assert CLOUD_SIMILARITY_UNIT_HEADER not in response.headers
    # 3 stage-1 positions and then 2 stage-2 positions. Each pixel lies at its inverse
    # length times the sum of its codes' positions, minus the centre.
    positions, _ = read_cloud_body(response=response)
    centre: np.ndarray = np.array(
        object=response.headers[CLOUD_CENTRE_HEADER].split(","), dtype=float
    )
    pixel_places: np.ndarray = (
        INVERSE_LENGTH * (positions[[0, 1]] + positions[[3, 4]]) - centre
    )
    np.testing.assert_allclose(
        actual=np.sort(pixel_places[:, 0]), desired=[-1, 1], atol=1e-6
    )
    np.testing.assert_allclose(actual=pixel_places[:, 1:], desired=0, atol=1e-6)


def test_cloud_with_a_query_places_each_pixel_by_its_similarity_on_the_first_axis(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a query, a pixel's place on the first axis is its similarity on the page."""
    # The tile holds three pairs, below the minimum of real selections
    monkeypatch.setattr(target=app_module, name="CLOUD_MIN_PAIRS", value=2)
    # The top row's search, and the similarity of the tile's pairs (0, 0), (1, 1) and
    # (2, 0) as the page finds it from the scores
    search: Response = client.post(
        url="/areas/test/similar", json={"polygons": TOP_ROW}
    )
    levels: np.ndarray = np.frombuffer(
        buffer=search.content, dtype=SCORE_DTYPE, count=5
    )
    stage1_scores: np.ndarray = decode_scores(
        encoded_scores=levels[:3].tobytes(), score_bound=1.0
    )
    stage2_scores: np.ndarray = decode_scores(
        encoded_scores=levels[3:].tobytes(), score_bound=0.1
    )
    similarities: np.ndarray = INVERSE_LENGTH * (
        stage1_scores[[0, 1, 2]] + stage2_scores[[0, 1, 0]]
    )
    query: list[float] = [
        float(value) for value in search.headers[QUERY_HEADER].split(",")
    ]

    response: Response = client.post(
        url="/areas/test/cloud", json={"view": WHOLE_TILE, "query": query}
    )

    positions, _ = read_cloud_body(response=response)
    centre: np.ndarray = np.array(
        object=response.headers[CLOUD_CENTRE_HEADER].split(","), dtype=float
    )
    unit: float = float(response.headers[CLOUD_SIMILARITY_UNIT_HEADER])
    first_axis_places: np.ndarray = (
        INVERSE_LENGTH * (positions[[0, 1, 2], 0] + positions[[3, 4, 3], 0]) - centre[0]
    )
    # Equal up to the 16-bit scores, a few millionths of the similarity range
    np.testing.assert_allclose(
        actual=first_axis_places, desired=similarities / unit - centre[0], atol=1e-3
    )
    # The centre is the pixels' mean, so their places along the query average to 0
    assert first_axis_places.mean() == pytest.approx(expected=0, abs=1e-6)


@pytest.mark.parametrize(
    argnames=("view", "expected_shares"),
    argvalues=[
        # The pixel (0, 0) favours R. W wins the tie at the pixel (1, 1) as the first
        # class and is most probable at the pixel (2, 0).
        (WHOLE_TILE, [("test-set:W", 0.6667), ("test-set:R", 0.3333)]),
        # No pixel of the right column favours R, so R comes last with no share
        (RIGHT_COLUMN, [("test-set:W", 1.0), ("test-set:R", 0.0)]),
    ],
    ids=["both-classes", "one-class"],
)
def test_cloud_lists_every_class_largest_share_first(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    view: dict,
    expected_shares: list[tuple[str, float]],
) -> None:
    """A cloud lists every class, the largest share first, at the place of its mean."""
    # Both views select fewer pairs than the minimum of real selections
    monkeypatch.setattr(target=app_module, name="CLOUD_MIN_PAIRS", value=2)

    response: Response = client.post(url="/areas/test/cloud", json={"view": view})

    positions, cloud_classes = read_cloud_body(response=response)
    assert [(entry["key"], entry["share"]) for entry in cloud_classes] == (
        expected_shares
    )
    # The mean of W equals the stage-1 mean that points west, so W lies where that code
    # lies, minus the centre
    centre: np.ndarray = np.array(
        object=response.headers[CLOUD_CENTRE_HEADER].split(","), dtype=float
    )
    np.testing.assert_allclose(
        actual=cloud_classes[0]["position"], desired=positions[2] - centre, atol=1e-4
    )


def test_cloud_refuses_selections_with_fewer_code_pairs_than_the_minimum(
    client: TestClient,
) -> None:
    """A cloud of fewer code pairs than the minimum is refused."""
    # The whole tile holds only three pairs
    response: Response = client.post(
        url="/areas/test/cloud",
        json={"view": WHOLE_TILE},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    argnames=("packed_id", "expected_keys", "w_score"),
    argvalues=[
        # The pixel (2, 0) points west, so W comes first
        (4, ["test-set:W", "test-set:R"], 0.9 * INVERSE_LENGTH),
        # The pixel (0, 0) points east, so R comes first
        (0, ["test-set:R", "test-set:W"], -1.1 * INVERSE_LENGTH),
    ],
)
def test_pixel_info_lists_the_classes_by_their_probability_for_the_pixel(
    client: TestClient, packed_id: int, expected_keys: list[str], w_score: float
) -> None:
    """Pixel info ranks the classes by probability and places their scores, for good."""
    response: Response = client.get(
        url="/areas/test/pixel-info",
        params={"release": "v1", "packed_id": packed_id, "inverse_length_byte": 12},
    )

    # W's signature points west, so W's score is the pixel's length towards the west.
    # R's signature points north-east, and the pixel points due east or west, so R's
    # score is minus W's score over √2.
    scores: dict[str, float] = {"test-set:W": w_score, "test-set:R": -w_score / 2**0.5}
    expected_probabilities: dict[str, float] = {
        "test-set:W": round(max(0.0, (w_score + 1) / 2), ndigits=3),
        "test-set:R": 0.5,
    }
    # Each class's similarity places its score between -1 and 1, the class's range
    assert response.json()["classes"] == [
        {
            "key": key,
            "probability": expected_probabilities[key],
            "similarity": round(min(max((scores[key] + 1) / 2, 0.0), 1.0), ndigits=3),
        }
        for key in expected_keys
    ]
    assert response.headers["Cache-Control"] == IMMUTABLE_CACHE_CONTROL


@pytest.mark.parametrize(
    argnames=("url", "params", "expected_status"),
    argvalues=[
        ("/areas/other/pixel-info", {"release": "v1"}, 404),
        ("/areas/test/pixel-info", {"release": "v0"}, 404),
        # The stage-1 code 3 lies beyond the area's 3 stage-1 codes
        ("/areas/test/pixel-info", {"release": "v1", "packed_id": 6}, 422),
        ("/areas/test/pixel-info", {"release": "v1", "packed_id": NO_CODE_ID}, 422),
        ("/areas/test/pixel-info", {"release": "v1", "inverse_length_byte": 256}, 422),
    ],
)
def test_pixel_info_refuses_other_releases_and_pixels_without_codes_of_the_area(
    client: TestClient,
    url: str,
    params: dict[str, str | int],
    expected_status: int,
) -> None:
    """Pixel info answers only for the pinned release and the area's code pairs."""
    response: Response = client.get(
        url=url, params={"packed_id": 0, "inverse_length_byte": 12, **params}
    )

    assert response.status_code == expected_status


def test_pixel_info_gives_the_signature_that_a_click_on_the_pixel_searches(
    client: TestClient,
) -> None:
    """A pixel's signature is the query of a search for the pixel's cell alone."""
    # The packed ID 0 is the pair (0, 0) of the cell at level 0, column 0, row 0
    pixel_info: Response = client.get(
        url="/areas/test/pixel-info",
        params={"release": "v1", "packed_id": 0, "inverse_length_byte": 12},
    )
    search: Response = client.post(
        url="/areas/test/similar", json={"cells": [[0, 0, 0]]}
    )

    np.testing.assert_allclose(
        actual=pixel_info.json()["signature"],
        desired=read_query(response=search),
        atol=1e-4,
    )


def test_pixel_info_gives_no_signature_for_a_pixel_near_the_area_mean(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pixel near the area's mean has no signature but still its classes."""
    # Every pixel of the test area lies within this distance of the area's mean
    monkeypatch.setattr(target=app_module, name="SIGNATURE_MIN_DIFFERENCE", value=10.0)

    response: Response = client.get(
        url="/areas/test/pixel-info",
        params={"release": "v1", "packed_id": 0, "inverse_length_byte": 12},
    )

    assert response.json()["signature"] is None
    assert len(response.json()["classes"]) == 2


def test_class_scores_rank_the_codes_by_the_class_signature_with_its_score_scale(
    client: TestClient,
) -> None:
    """A class sends its signature, its scaled scores and the score scale."""
    response: Response = client.get(
        url="/areas/test/classes/test-set:R", params={"release": "v1"}
    )

    # R's signature points north-east, so its scores reach only 1/√2 of the bounds and
    # the search stretches them by √2
    scores: np.ndarray = np.frombuffer(buffer=response.content, dtype=SCORE_DTYPE)
    np.testing.assert_allclose(
        actual=decode_scores(encoded_scores=scores[:3].tobytes(), score_bound=1.0),
        desired=[1.0, 1.0, -1.0],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        actual=decode_scores(encoded_scores=scores[3:].tobytes(), score_bound=0.1),
        desired=[0.1, 0.1],
        atol=1e-5,
    )
    assert float(response.headers[CLASS_SCALE_HEADER]) == pytest.approx(
        expected=np.sqrt(2)
    )
    # The covariance I keeps R's signature along its mean, north-east
    np.testing.assert_allclose(
        actual=np.array(
            object=response.headers[CLASS_SIGNATURE_HEADER].split(","), dtype=float
        ),
        desired=NORTH_EAST,
        atol=1e-12,
    )
    assert response.headers["Cache-Control"] == IMMUTABLE_CACHE_CONTROL


@pytest.mark.parametrize(
    argnames=("url", "release"),
    argvalues=[
        ("/areas/other/classes/test-set:R", "v1"),
        ("/areas/test/classes/test-set:R", "v0"),
        ("/areas/test/classes/test-set:X", "v1"),
    ],
)
def test_class_scores_refuse_unknown_areas_releases_and_classes(
    client: TestClient, url: str, release: str
) -> None:
    """Class scores exist only for the pinned release's classes."""
    response: Response = client.get(url=url, params={"release": release})

    assert response.status_code == 404
