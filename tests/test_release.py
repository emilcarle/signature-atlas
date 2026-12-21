"""Tests of the release stage (pipeline.stages.release)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from earth_similarity_explorer.pipeline.label_sets import LabelClass, LabelSet
from earth_similarity_explorer.pipeline.stages import release as release_module
from earth_similarity_explorer.pipeline.stages.release import (
    build_release_labels,
    choose_code_pixel_counts_level,
    count_code_pixels,
    encode_labelled_pixels,
    get_class_score_ranges,
    get_inverse_length_bytes,
    get_inverse_lengths,
    get_level_count,
    get_release_size,
    get_score_bound,
    pack_code_ids,
    read_tile_codes,
    write_area_statistics,
    write_codebook,
)
from earth_similarity_explorer.settings import (
    AREA_STATISTICS_BIN_FILE,
    AREA_STATISTICS_DTYPE,
    CODE_PIXEL_COUNTS_DTYPE,
    CODE_PIXEL_COUNTS_FILE,
    CODE_TILE_SIZE_PX,
    CODE_TILES_DIR,
    CODEBOOK_BIN_FILE,
    CODEBOOK_DTYPE,
    CODES_NODATA,
    EMBEDDING_BANDS,
    NO_CLASS,
    NO_CODE_ID,
    RELEASE_METADATA_FILE,
)
from earth_similarity_explorer.shared.release import ReleaseLabels


# HELPER FUNCTIONS
def write_codes(path: Path, codes: np.ndarray) -> None:
    """Write codes as a code raster of 10 m pixels with its top-left corner at (0, 0).

    Args:
        path: Path of the GeoTIFF to write (two uint16 bands with the stage-1 and the
            stage-2 codes in EPSG:32632).
        codes: Stage-1 and stage-2 code of each pixel (uint16 array, 2 × rows ×
            columns).
    """
    with rasterio.open(
        fp=path,
        mode="w",
        driver="GTiff",
        width=codes.shape[2],
        height=codes.shape[1],
        count=2,
        dtype="uint16",
        crs="EPSG:32632",
        transform=from_origin(west=0, north=0, xsize=10, ysize=10),
        nodata=CODES_NODATA,
    ) as destination:
        destination.write(codes)


def write_code_raster(path: Path, size: int) -> np.ndarray:
    """Write a square code raster whose pixels all have different pairs of codes.

    Each pixel's stage-1 code is its row and its stage-2 code is its column.

    Args:
        path: Path of the GeoTIFF to write (two uint16 bands with the stage-1 and the
            stage-2 codes).
        size: Width and height of the raster in pixels.

    Returns:
        The written codes (uint16 array, 2 × size × size).
    """
    # Stage-1 code from the row and stage-2 code from the column, so every pixel's pair
    # tells where it lies
    rows, cols = np.indices(dimensions=(size, size))
    codes: np.ndarray = np.stack(arrays=[rows, cols]).astype(dtype=np.uint16)
    write_codes(path=path, codes=codes)
    return codes


# TESTS
def test_codebook_file_holds_the_stage1_means_then_the_stage2_codes(
    tmp_path: Path,
) -> None:
    """The codebook file holds the stage-1 means and then the stage-2 codes by ID."""
    # Three stage-1 means and two stage-2 codes of 64 values
    rng: np.random.Generator = np.random.default_rng(seed=0)
    stage1_means: np.ndarray = rng.normal(size=(3, 64)).astype(dtype=np.float32)
    stage2_codes: np.ndarray = rng.normal(size=(2, 64)).astype(dtype=np.float32)
    path: Path = tmp_path / "codebook.bin"

    write_codebook(stage1_means=stage1_means, stage2_codes=stage2_codes, path=path)
    stored: np.ndarray = np.fromfile(file=path, dtype=CODEBOOK_DTYPE).reshape(-1, 64)

    np.testing.assert_array_equal(actual=stored[:3], desired=stage1_means)
    np.testing.assert_array_equal(actual=stored[3:], desired=stage2_codes)


def test_release_size_adds_up_every_file_except_the_metadata(tmp_path: Path) -> None:
    """The release size adds up every file and code tile except the metadata."""
    (tmp_path / RELEASE_METADATA_FILE).write_bytes(data=bytes(100000))
    (tmp_path / CODEBOOK_BIN_FILE).write_bytes(data=bytes(100))
    (tmp_path / AREA_STATISTICS_BIN_FILE).write_bytes(data=bytes(1000))
    (tmp_path / CODE_PIXEL_COUNTS_FILE).write_bytes(data=bytes(10000))
    for level, tile_bytes in [(0, 10), (1, 1)]:
        (tmp_path / CODE_TILES_DIR / str(level)).mkdir(parents=True)
        (tmp_path / CODE_TILES_DIR / str(level) / "0_0.png").write_bytes(
            data=bytes(tile_bytes)
        )

    assert get_release_size(release_dir=tmp_path) == 11111


def test_class_keys_join_label_set_and_code_in_class_table_order() -> None:
    """A class's key joins its label set id and code, in the class table's order."""
    label_set: LabelSet = LabelSet(
        name="Test",
        source="Test map",
        producer="Test producer",
        reference_year=2024,
        url="https://example.org",
        license="CC BY 4.0",
        attribution="Test attribution",
        changes="None",
        source_crs="EPSG:32632",
        file="map.gpkg",
        class_column="code",
        classes=[LabelClass(code="B311", name="Broad-leaved trees")],
    )
    classes: pd.DataFrame = pd.DataFrame(
        data={
            "label_set": ["crops", "land-cover"],
            "code": ["1", "B311"],
            "name": ["Maize", "Broad-leaved trees"],
            "pixels": [500, 300],
            "best_f1": [0.8, 0.6],
            "threshold": [0.1, -0.05],
            "score_min": [-0.3, -0.4],
            "score_max": [0.5, 0.6],
            "curve_scores": [np.array([0.0, 0.2]), np.array([-0.1, 0.1])],
            "curve_probabilities": [np.array([0.0, 1.0]), np.array([0.2, 0.9])],
            "score_scale": [1.5, 2.0],
            "signature": [np.full(shape=64, fill_value=0.125)] * 2,
            # A mean of 1 in every band for the first class and of 2 for the second
            **{band: [1.0, 2.0] for band in EMBEDDING_BANDS},
        }
    )

    labels: ReleaseLabels = build_release_labels(
        classes=classes, label_sets={"crops": label_set, "land-cover": label_set}
    )

    assert [label_class.key for label_class in labels.classes] == [
        "crops:1",
        "land-cover:B311",
    ]
    assert [label_set.id for label_set in labels.label_sets] == ["crops", "land-cover"]


def test_area_statistics_file_holds_the_mean_and_then_the_covariance(
    tmp_path: Path,
) -> None:
    """The area statistics file holds the mean and then the covariance row by row."""
    rng: np.random.Generator = np.random.default_rng(seed=0)
    area_mean: np.ndarray = rng.standard_normal(size=64)
    covariance: np.ndarray = rng.standard_normal(size=(64, 64))
    path: Path = tmp_path / AREA_STATISTICS_BIN_FILE

    write_area_statistics(area_mean=area_mean, covariance=covariance, path=path)
    stored: np.ndarray = np.fromfile(file=path, dtype=AREA_STATISTICS_DTYPE).reshape(
        -1, 64
    )

    np.testing.assert_array_equal(actual=stored[0], desired=area_mean)
    np.testing.assert_array_equal(actual=stored[1:], desired=covariance)


def test_inverse_lengths_are_one_over_the_length_of_each_pair() -> None:
    """Every code pair gets 1 over the length of its stage-1 mean plus stage-2 code."""
    rng: np.random.Generator = np.random.default_rng(seed=0)
    stage1_means: np.ndarray = rng.normal(size=(4, 64)).astype(dtype=np.float32)
    stage2_codes: np.ndarray = rng.normal(size=(3, 64)).astype(dtype=np.float32)

    inverse_lengths: np.ndarray = get_inverse_lengths(
        stage1_means=stage1_means, stage2_codes=stage2_codes
    )

    # The length of every sum, built pair by pair
    lengths: np.ndarray = np.linalg.norm(
        x=stage1_means[:, np.newaxis, :].astype(dtype=np.float64)
        + stage2_codes[np.newaxis, :, :],
        axis=2,
    )
    np.testing.assert_allclose(actual=inverse_lengths, desired=1 / lengths)


def test_packed_id_holds_both_codes_and_marks_pixels_outside() -> None:
    """A packed ID holds both codes, and a pixel outside the area gets NO_CODE_ID."""
    # Three pixels in one row (2 bands × 1 × 3), the last one outside the area
    codes: np.ndarray = np.array(
        object=[[[5, 0, CODES_NODATA]], [[3, 31, CODES_NODATA]]], dtype=np.uint16
    )

    packed_ids: np.ndarray = pack_code_ids(codes=codes, stage2_bits=5)

    np.testing.assert_array_equal(
        actual=packed_ids, desired=[[5 * 32 + 3, 31, NO_CODE_ID]]
    )


def test_inverse_length_bytes_span_the_release_range() -> None:
    """Inverse lengths map linearly onto the bytes, and pixels outside get 0."""
    # Two stage-1 codes × one stage-2 code with inverse lengths 0.9 and 1.1, and the
    # code pair (1, 0) also used for a value in between
    inverse_lengths: np.ndarray = np.array(object=[[0.9], [1.1]])
    codes: np.ndarray = np.array(
        object=[[[0, 1, CODES_NODATA]], [[0, 0, CODES_NODATA]]], dtype=np.uint16
    )

    inverse_length_bytes: np.ndarray = get_inverse_length_bytes(
        codes=codes,
        inverse_lengths=inverse_lengths,
        inverse_length_min=0.9,
        inverse_length_max=1.2,
    )

    # (1.1 − 0.9) / (1.2 − 0.9) × INVERSE_LENGTH_BYTE_MAX = 170
    np.testing.assert_array_equal(actual=inverse_length_bytes, desired=[[0, 170, 0]])


def test_labelled_pixels_hold_their_codes_as_a_tile_does_and_their_classes() -> None:
    """A labelled pixel's record holds its codes as a tile does and then its classes."""
    # Two labelled pixels with the code pairs (1, 0) and (0, 1), whose inverse lengths
    # are 1.1 and 1.0, in two label sets. The second pixel has no class in the second.
    inverse_lengths: np.ndarray = np.array(object=[[0.9, 1.0], [1.1, 1.2]])
    codes: np.ndarray = np.array(object=[[1, 0], [0, 1]], dtype=np.uint16)
    class_ids: np.ndarray = np.array(object=[[3, 0], [5, NO_CLASS]])

    labelled_pixels: np.ndarray = encode_labelled_pixels(
        codes=codes,
        class_ids=class_ids,
        stage2_bits=1,
        inverse_lengths=inverse_lengths,
        inverse_length_min=0.9,
        inverse_length_max=1.2,
    )

    # Packed IDs 1 × 2 + 0 and 0 × 2 + 1, and the bytes (1.1 − 0.9) / 0.3 × 255 and
    # (1.0 − 0.9) / 0.3 × 255
    np.testing.assert_array_equal(actual=labelled_pixels["packed_id"], desired=[2, 1])
    np.testing.assert_array_equal(
        actual=labelled_pixels["inverse_length_byte"], desired=[170, 85]
    )
    np.testing.assert_array_equal(
        actual=labelled_pixels["class_ids"], desired=class_ids
    )


def test_score_bound_holds_every_score() -> None:
    """No unit query scores past the bound, and the longest code reaches the bound."""
    # Codes of different lengths, and 1,000 random queries of length 1
    rng: np.random.Generator = np.random.default_rng(seed=0)
    codes: np.ndarray = rng.normal(size=(50, 64)) * rng.uniform(size=(50, 1))
    queries: np.ndarray = rng.normal(size=(1000, 64))
    queries /= np.linalg.norm(x=queries, axis=1, keepdims=True)

    bound: float = get_score_bound(codes=codes)

    assert np.abs(queries @ codes.T).max() <= bound
    longest: np.ndarray = codes[np.argmax(a=np.linalg.norm(x=codes, axis=1))]
    assert np.isclose(a=longest @ (longest / np.linalg.norm(x=longest)), b=bound)


def test_class_score_range_spans_the_scores_of_the_counted_pixels() -> None:
    """A class's range runs from its lowest to its highest score of a counted pixel."""
    # Stage-1 means east and north, stage-2 codes a short east and none, and made-up
    # inverse lengths for each pair (K1 × K2)
    stage1_means: np.ndarray = np.zeros(shape=(2, 64), dtype=np.float32)
    stage1_means[:, :2] = [[1, 0], [0, 1]]
    stage2_codes: np.ndarray = np.zeros(shape=(2, 64), dtype=np.float32)
    stage2_codes[0, 0] = 0.1
    inverse_lengths: np.ndarray = np.array(object=[[0.5, 1.0], [2.0, 1.0]])
    # The pairs (0, 0), (0, 1) and (1, 1) with one stage-2 bit, so the packed IDs 0, 1
    # and 3. The inverse length byte and pixel count don't change a score.
    code_pixel_counts: np.ndarray = np.array(
        object=[(0, 7, 4), (1, 9, 1), (3, 12, 2)], dtype=CODE_PIXEL_COUNTS_DTYPE
    )
    # The signatures of the classes east and west
    class_signatures: np.ndarray = np.zeros(shape=(2, 64))
    class_signatures[:, 0] = [1, -1]

    score_mins, score_maxs = get_class_score_ranges(
        class_signatures=class_signatures,
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        inverse_lengths=inverse_lengths,
        code_pixel_counts=code_pixel_counts,
        stage2_bits=1,
    )

    # The pairs score (1 + 0.1) · 0.5, 1 · 1 and 0 · 1 to the east, the negatives to
    # the west
    np.testing.assert_allclose(actual=score_mins, desired=[0.0, -1.0])
    np.testing.assert_allclose(actual=score_maxs, desired=[1.0, 0.0])


@pytest.mark.parametrize(
    argnames=("width", "height", "level_count"),
    argvalues=[(500, 500, 1), (2000, 4000, 4), (20000, 20000, 7)],
)
def test_levels_halve_the_resolution_until_one_tile_holds_the_raster(
    width: int, height: int, level_count: int
) -> None:
    """The pyramid adds levels until a single code tile covers the whole raster."""
    assert get_level_count(width=width, height=height) == level_count


def test_coarse_tile_keeps_one_real_pixel_per_block(tmp_path: Path) -> None:
    """At level 1 a tile pixel keeps the pixel below and right of its block's centre."""
    codes: np.ndarray = write_code_raster(path=tmp_path / "codes.tif", size=1000)

    with rasterio.open(fp=tmp_path / "codes.tif") as source:
        tile: np.ndarray = read_tile_codes(source=source, level=1, col=0, row=0)

    np.testing.assert_array_equal(actual=tile, desired=codes[:, 1::2, 1::2])


def test_tile_beyond_the_raster_edge_is_outside_the_area(tmp_path: Path) -> None:
    """A tile holds no-data beyond the raster's edge and raster codes elsewhere."""
    codes: np.ndarray = write_code_raster(path=tmp_path / "codes.tif", size=700)

    with rasterio.open(fp=tmp_path / "codes.tif") as source:
        tile: np.ndarray = read_tile_codes(source=source, level=0, col=1, row=1)

    # The raster pixels beyond the first tile fill the tile's first rows and columns
    inside: int = 700 - CODE_TILE_SIZE_PX
    np.testing.assert_array_equal(
        actual=tile[:, :inside, :inside], desired=codes[:, 500:, 500:]
    )
    assert np.all(tile[:, inside:, :] == CODES_NODATA)
    assert np.all(tile[:, :, inside:] == CODES_NODATA)


@pytest.mark.parametrize(
    argnames=("max_tile_pixels", "expected_level"),
    argvalues=[
        # The full-resolution tiles fit exactly
        (4 * CODE_TILE_SIZE_PX**2, 0),
        (4 * CODE_TILE_SIZE_PX**2 - 1, 1),
        (2 * CODE_TILE_SIZE_PX**2, 1),
        (2 * CODE_TILE_SIZE_PX**2 - 1, 2),
        # Below the coarsest level's single tile the coarsest level is still counted
        (1, 2),
    ],
)
def test_counts_level_is_the_finest_whose_tiles_fit_the_budget(
    max_tile_pixels: int, expected_level: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finest level whose tiles fit the budget is counted or else the coarsest."""
    monkeypatch.setattr(
        target=release_module,
        name="CODE_PIXEL_COUNTS_MAX_TILE_PIXELS",
        value=max_tile_pixels,
    )

    # 4, 2 and 1 tiles on the three levels
    level: int = choose_code_pixel_counts_level(
        tiles=[[(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 0)], [(0, 0)]]
    )

    assert level == expected_level


def test_code_pixel_counts_count_the_area_pixels_per_packed_id_and_byte(
    tmp_path: Path,
) -> None:
    """Pixels inside the area are counted per packed ID and inverse length byte."""
    # A raster of 2 × 3 pixels with one pixel outside the area. The pair (0, 1) lies on
    # 3 pixels and the pair (2, 0) on 2.
    write_codes(
        path=tmp_path / "codes.tif",
        codes=np.array(
            object=[[[0, 0, 2], [0, CODES_NODATA, 2]], [[1, 1, 0], [1, 0, 0]]],
            dtype=np.uint16,
        ),
    )
    # The pair (0, 1) has the largest inverse length and the pair (2, 0) the smallest
    inverse_lengths: np.ndarray = np.full(shape=(3, 2), fill_value=1.5)
    inverse_lengths[0, 1] = 2.0
    inverse_lengths[2, 0] = 1.0

    code_pixel_counts: np.ndarray = count_code_pixels(
        codes_path=tmp_path / "codes.tif",
        level=0,
        tiles=[(0, 0)],
        stage2_bits=1,
        inverse_lengths=inverse_lengths,
        inverse_length_min=1.0,
        inverse_length_max=2.0,
    )

    # The packed IDs of (0, 1) and (2, 0) with one stage-2 bit are 1 and 4
    np.testing.assert_array_equal(actual=code_pixel_counts["packed_id"], desired=[1, 4])
    np.testing.assert_array_equal(
        actual=code_pixel_counts["inverse_length_byte"], desired=[255, 0]
    )
    np.testing.assert_array_equal(
        actual=code_pixel_counts["pixel_count"], desired=[3, 2]
    )
