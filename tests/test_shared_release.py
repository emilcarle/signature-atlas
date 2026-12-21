"""Tests of the signature and the packed IDs (shared.release)."""

import numpy as np
import pytest

from earth_similarity_explorer.pipeline.stages.release import pack_code_ids
from earth_similarity_explorer.settings import CODES_NODATA, EMBEDDING_BANDS
from earth_similarity_explorer.shared.release import (
    get_signature,
    get_signature_matrix,
    split_code_ids,
)


# HELPER FUNCTIONS
def build_area_and_selections() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the statistics of a random area and the means of five random selections.

    The area's bands vary by different amounts, so the signature matrix weighs the
    bands unequally.

    Returns:
        area_mean: Mean of 1,000 random pixels (float64 array, 64).
        covariance: Covariance of these pixels (float64 array, 64 × 64).
        selection_means: Means of five selections (float64 array, 5 × 64).
    """
    rng: np.random.Generator = np.random.default_rng(seed=0)
    # Band standard deviations from 1 down to 0.01
    band_spreads: np.ndarray = np.geomspace(
        start=1, stop=0.01, num=len(EMBEDDING_BANDS)
    )
    pixels: np.ndarray = (
        rng.standard_normal(size=(1000, len(EMBEDDING_BANDS))) * band_spreads
    )
    area_mean: np.ndarray = pixels.mean(axis=0)
    return (
        area_mean,
        np.cov(m=pixels, rowvar=False),
        area_mean + rng.standard_normal(size=(5, len(EMBEDDING_BANDS))) * 0.1,
    )


# TESTS
def test_a_large_alpha_leaves_the_difference_of_the_means() -> None:
    """With a very large alpha, a signature points along selection mean − area mean."""
    area_mean, covariance, selection_means = build_area_and_selections()
    signatures: np.ndarray = get_signature(
        selection_mean=selection_means,
        area_mean=area_mean,
        signature_matrix=get_signature_matrix(covariance=covariance, alpha=1e9),
    )
    differences: np.ndarray = selection_means - area_mean
    np.testing.assert_allclose(
        actual=signatures,
        desired=differences / np.linalg.norm(x=differences, axis=1, keepdims=True),
        atol=1e-6,
    )


@pytest.mark.parametrize(argnames="alpha", argvalues=[0, 0.003])
def test_a_selection_mean_scores_above_the_area_mean(alpha: float) -> None:
    """A selection's signature scores the selection's own mean above the area's mean."""
    area_mean, covariance, selection_means = build_area_and_selections()
    signature_matrix: np.ndarray = get_signature_matrix(
        covariance=covariance, alpha=alpha
    )
    # One selection at a time, so the test also covers a single mean of shape (64,)
    for selection_mean in selection_means:
        signature: np.ndarray = get_signature(
            selection_mean=selection_mean,
            area_mean=area_mean,
            signature_matrix=signature_matrix,
        )
        assert signature @ selection_mean > signature @ area_mean


def test_the_signature_weighs_bands_in_which_the_area_varies_little() -> None:
    """A difference in a band of small variance outweighs a larger one elsewhere."""
    # The area varies 100 times less in A01 than in the other bands
    covariance: np.ndarray = np.eye(N=len(EMBEDDING_BANDS))
    covariance[1, 1] = 0.01
    # The selection's mean differs from the area's mean by 0.2 in A00 and 0.1 in A01
    selection_mean: np.ndarray = np.zeros(shape=len(EMBEDDING_BANDS))
    selection_mean[:2] = [0.2, 0.1]
    signature: np.ndarray = get_signature(
        selection_mean=selection_mean,
        area_mean=np.zeros(shape=len(EMBEDDING_BANDS)),
        signature_matrix=get_signature_matrix(covariance=covariance, alpha=0.003),
    )
    # The step in A01 is a whole standard deviation, so the signature points along A01
    assert signature[1] > 0.99


def test_split_gives_back_the_codes_the_release_stage_packed() -> None:
    """A packed ID splits into the codes it was packed from."""
    # Three pixels in one row (2 bands × 1 × 3) with 5 stage-2 bits, so stage-2 codes
    # reach 31, and the largest stage-1 code below the raster's no-data value
    codes: np.ndarray = np.array(
        object=[[[0, 5, CODES_NODATA - 1]], [[31, 3, 0]]], dtype=np.uint16
    )

    stage1_codes, stage2_codes = split_code_ids(
        packed_ids=pack_code_ids(codes=codes, stage2_bits=5), stage2_bits=5
    )

    np.testing.assert_array_equal(actual=stage1_codes, desired=codes[0])
    np.testing.assert_array_equal(actual=stage2_codes, desired=codes[1])
