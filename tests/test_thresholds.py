"""Tests of the slider thresholds and the class marks (api.thresholds)."""

from pathlib import Path

import numpy as np
import pytest
from obstore.store import LocalStore

from earth_similarity_explorer.api.thresholds import (
    PixelCounts,
    count_lit_pixels,
    find_class_marks,
    get_combination_code_weights,
    get_combination_similarities,
    get_slider_thresholds,
    read_code_pixel_counts,
)
from earth_similarity_explorer.settings import (
    CODE_PIXEL_COUNTS_DTYPE,
    CODE_PIXEL_COUNTS_FILE,
    NO_CLASS,
    SLIDER_STEPS,
)
from earth_similarity_explorer.shared.release import ReleaseMetadata


# HELPER FUNCTIONS
def build_metadata(tiles: list[list[tuple[int, int]]]) -> ReleaseMetadata:
    """Return the metadata of a raster of 4 × 4 pixels of 10 m in tiles of 2 × 2 pixels.

    The raster has its top-left corner at (0, 20 m) and 3 stage-1 and 2 stage-2 codes.
    Its inverse lengths run from 0.9 to 1.155 so that each inverse length byte adds
    0.001.

    Args:
        tiles: Column and row of each tile that holds pixels of the area for each
            pyramid level from full resolution up (lists of (column, row) tuples).

    Returns:
        The raster's release metadata (ReleaseMetadata).
    """
    return ReleaseMetadata(
        epsg=32632,
        west=0.0,
        north=20.0,
        pixel_size_m=10.0,
        width=4,
        height=4,
        stage1_codes=3,
        stage2_codes=2,
        stage2_bits=1,
        tile_size_px=2,
        tiles=tiles,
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


# TESTS
def test_code_pixel_counts_read_as_codes_inverse_lengths_and_pixels(
    tmp_path: Path,
) -> None:
    """Each record of the counts file gives the two codes, inverse length and pixels."""
    # Records of the packed ID, the inverse length byte and the pixel count. The packed
    # IDs 1 and 4 with one stage-2 bit stand for the pairs (0, 1) and (2, 0).
    (tmp_path / CODE_PIXEL_COUNTS_FILE).write_bytes(
        data=np.array(
            object=[(1, 10, 3), (1, 255, 1), (4, 10, 2)], dtype=CODE_PIXEL_COUNTS_DTYPE
        ).tobytes()
    )

    combinations: PixelCounts = read_code_pixel_counts(
        release=LocalStore(prefix=tmp_path), metadata=build_metadata(tiles=[[(0, 0)]])
    )

    # (0, 1, 0.91) on 3 pixels, (0, 1, 1.155) on 1 and (2, 0, 0.91) on 2
    np.testing.assert_array_equal(actual=combinations.stage1_codes, desired=[0, 0, 2])
    np.testing.assert_array_equal(actual=combinations.stage2_codes, desired=[1, 1, 0])
    np.testing.assert_allclose(
        actual=combinations.inverse_lengths, desired=[0.91, 1.155, 0.91]
    )
    np.testing.assert_array_equal(actual=combinations.pixel_counts, desired=[3, 1, 2])


def test_slider_thresholds_step_evenly_and_report_the_share_each_highlights() -> None:
    """Thresholds step evenly in similarity and give the share that each highlights."""
    # Four similarities on 5, 195, 1,800 and 8,000 of 10,000 pixels, so 0.05 %, 2 %,
    # 20 % and 100 % of the area lie at or above them
    similarities: np.ndarray = np.array(object=[0.9, 0.5, 0.1, -0.3])
    pixel_counts: np.ndarray = np.array(object=[5, 195, 1_800, 8_000])

    thresholds, highlighted_shares = get_slider_thresholds(
        similarities=similarities, pixel_counts=pixel_counts
    )

    # Positions 0, half of SLIDER_STEPS and SLIDER_STEPS stand for the similarities
    # −0.3, 0.3 and 0.9, which highlight 100 %, 2 % and 0.05 % of the area
    positions: list[int] = [0, SLIDER_STEPS // 2, SLIDER_STEPS]
    assert len(thresholds) == SLIDER_STEPS + 1
    np.testing.assert_allclose(actual=thresholds[positions], desired=[-0.3, 0.3, 0.9])
    np.testing.assert_allclose(
        actual=highlighted_shares[positions], desired=[1.0, 0.02, 0.0005]
    )
    # Every threshold highlights exactly the share reported for it
    np.testing.assert_allclose(
        actual=[
            pixel_counts[similarities >= threshold].sum() / pixel_counts.sum()
            for threshold in thresholds
        ],
        desired=highlighted_shares,
    )


def test_combination_similarity_is_its_two_scores_times_its_inverse_length() -> None:
    """A combination's similarity is its score sum times its inverse length."""
    # The combinations (1, 0, 1.1) and (0, 1, 0.9)
    combinations: PixelCounts = PixelCounts(
        stage1_codes=np.array(object=[1, 0]),
        stage2_codes=np.array(object=[0, 1]),
        inverse_lengths=np.array(object=[1.1, 0.9]),
        pixel_counts=np.array(object=[4, 2]),
    )

    similarities: np.ndarray = get_combination_similarities(
        combinations=combinations,
        stage1_scores=np.array(object=[0.5, 0.9]),
        stage2_scores=np.array(object=[0.01, -0.02]),
    )

    # (0.9 + 0.01) · 1.1 and (0.5 − 0.02) · 0.9
    np.testing.assert_allclose(actual=similarities, desired=[1.001, 0.432])


def test_code_weights_sum_the_inverse_lengths_of_the_counted_pixels() -> None:
    """Each code weighs the inverse lengths of all counted pixels that use it."""
    # 4 pixels of (1, 0, 1.1) and 2 pixels of (0, 1, 0.9)
    combinations: PixelCounts = PixelCounts(
        stage1_codes=np.array(object=[1, 0]),
        stage2_codes=np.array(object=[0, 1]),
        inverse_lengths=np.array(object=[1.1, 0.9]),
        pixel_counts=np.array(object=[4, 2]),
    )

    stage1_weights, stage2_weights = get_combination_code_weights(
        combinations=combinations, stage1_count=3, stage2_count=2
    )

    # 4 · 1.1 for codes (1, 0) and 2 · 0.9 for codes (0, 1), nothing for stage-1 code 2
    np.testing.assert_allclose(actual=stage1_weights, desired=[1.8, 4.4, 0.0])
    np.testing.assert_allclose(actual=stage2_weights, desired=[4.4, 1.8])


def test_a_position_lights_the_pixels_at_or_above_its_threshold() -> None:
    """A position lights every pixel whose similarity reaches its threshold."""
    lit_pixels: np.ndarray = count_lit_pixels(
        similarities=np.array(object=[0.1, 0.5, 0.5, 0.9]),
        thresholds=np.array(object=[0.0, 0.5, 0.95]),
    )

    np.testing.assert_array_equal(actual=lit_pixels, desired=[4, 3, 0])


@pytest.mark.parametrize(
    argnames=(
        "selected_class_ids",
        "expected_ids",
        "expected_positions",
        "expected_f1s",
    ),
    argvalues=[
        # Class 1 is found best by lighting everything, which random lighting matches
        ([], [0], [2], [1.0]),
        # Selected, class 1 gets a mark at its best position anyway. Class 2 has no
        # labelled pixels and still gets none.
        ([1, 2], [0, 1], [2, 0], [1.0, 20 / 110]),
    ],
    ids=["none-selected", "two-selected"],
)
def test_a_class_gets_a_mark_if_found_better_than_chance_or_selected(
    selected_class_ids: list[int],
    expected_ids: list[int],
    expected_positions: list[int],
    expected_f1s: list[float],
) -> None:
    """A class at the top of the search or a selected class gets a mark."""
    # 100 labelled pixels with the similarities 0 to 99, and four slider positions
    # that light all, the top 50, the top 10 and the top 5 of them
    similarities: np.ndarray = np.arange(100, dtype=np.float64)
    thresholds: np.ndarray = np.array(object=[0.0, 50.0, 90.0, 95.0])
    # Class 0 in the first label set holds the 10 most similar pixels. Class 1 in the
    # second label set holds every tenth pixel. Class 2 has no labelled pixels.
    class_ids: np.ndarray = np.full(shape=(100, 2), fill_value=NO_CLASS, dtype=np.int16)
    class_ids[90:, 0] = 0
    class_ids[::10, 1] = 1

    marked_class_ids, mark_positions, mark_f1s = find_class_marks(
        similarities=similarities,
        class_ids=class_ids,
        class_count=3,
        thresholds=thresholds,
        selected_class_ids=selected_class_ids,
    )

    # Position 2 lights exactly the 10 pixels of class 0 (F1 1). Position 0 lights all
    # 100 pixels with the 10 of class 1 (F1 2 · 10 / (100 + 10)).
    np.testing.assert_array_equal(actual=marked_class_ids, desired=expected_ids)
    np.testing.assert_array_equal(actual=mark_positions, desired=expected_positions)
    np.testing.assert_allclose(actual=mark_f1s, desired=expected_f1s)
