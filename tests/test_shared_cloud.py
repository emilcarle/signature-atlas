"""Tests of the 3D point cloud of a selection (shared.cloud)."""

import numpy as np
import pytest

from earth_similarity_explorer.settings import EMBEDDING_BANDS
from earth_similarity_explorer.shared import cloud as cloud_module
from earth_similarity_explorer.shared.cloud import (
    PCA,
    CloudPositions,
    CodePairs,
    count_code_pairs,
    fit_pca,
    get_cloud_positions,
)


# HELPER FUNCTIONS
def build_codebook() -> tuple[np.ndarray, np.ndarray]:
    """Return two stage-1 means and three stage-2 codes whose four pairs lie in a plane.

    The means and codes are 0 outside the bands A00 and A01. Their pairs lie at

        pair (stage-1 code, stage-2 code)   (0, 0)    (0, 1)     (1, 0)    (1, 2)
        position (A00, A01)                 (0.7, 0)  (−0.3, 0)  (0.2, 1)  (0.2, −1)

    Returns:
        stage1_means: Stage-1 means (float64 array, 2 × 64).
        stage2_codes: Stage-2 codes (float64 array, 3 × 64).
    """
    stage1_means: np.ndarray = np.zeros(shape=(2, len(EMBEDDING_BANDS)))
    stage1_means[:, :2] = [[0.7, 0], [0.2, 1]]
    stage2_codes: np.ndarray = np.zeros(shape=(3, len(EMBEDDING_BANDS)))
    stage2_codes[:, :2] = [[0, 0], [-1, 0], [0, -2]]
    return stage1_means, stage2_codes


def build_pairs(
    pixel_counts: list[int], inverse_lengths: list[float] | None = None
) -> CodePairs:
    """Return the four code pairs of build_codebook with the given pixel counts.

    Args:
        pixel_counts: Pixels of the pairs (0, 0), (0, 1), (1, 0) and (1, 2) in that
            order (list of 4 ints).
        inverse_lengths: Inverse lengths of the pairs in the same order (list of 4
            floats). None gives each pair the inverse length 1.

    Returns:
        The four pairs and their pixel counts (CodePairs).
    """
    return CodePairs(
        stage1_codes=np.array(object=[0, 0, 1, 1]),
        stage2_codes=np.array(object=[0, 1, 0, 2]),
        inverse_lengths=np.array(object=inverse_lengths or [1.0] * 4),
        pixel_counts=np.array(object=pixel_counts),
    )


def build_random_selection() -> tuple[np.ndarray, np.ndarray, CodePairs]:
    """Return 50 random stage-1 means, a stage-2 code of zeros and a pixel of each mean.

    Returns:
        stage1_means: Stage-1 means drawn from a standard normal distribution (float64
            array, 50 × 64).
        stage2_codes: One stage-2 code of zeros (float64 array, 1 × 64).
        pairs: One pixel for each stage-1 code with the stage-2 code 0 (CodePairs).
    """
    rng: np.random.Generator = np.random.default_rng(seed=0)
    return (
        rng.standard_normal(size=(50, len(EMBEDDING_BANDS))),
        np.zeros(shape=(1, len(EMBEDDING_BANDS))),
        CodePairs(
            stage1_codes=np.arange(50),
            stage2_codes=np.zeros(shape=50, dtype=int),
            inverse_lengths=np.ones(shape=50),
            pixel_counts=np.ones(shape=50, dtype=int),
        ),
    )


# TESTS
def test_rows_with_the_same_code_pair_count_as_one_pair() -> None:
    """Each pair of stage-1 and stage-2 code appears once and sums its rows' pixels."""
    # The pair (5, 2) appears in a single pixel and in a row of 3 counted pixels, both
    # with the pair's inverse length
    pairs: CodePairs = count_code_pairs(
        stage1_codes=np.array(object=[5, 5, 9, 5]),
        stage2_codes=np.array(object=[2, 7, 2, 2]),
        inverse_lengths=np.array(object=[1.1, 0.9, 1.0, 1.1]),
        pixel_counts=np.array(object=[1, 1, 1, 3]),
        stage2_count=8,
    )

    assert pairs.stage1_codes.tolist() == [5, 5, 9]
    assert pairs.stage2_codes.tolist() == [2, 7, 2]
    assert pairs.inverse_lengths.tolist() == [1.1, 0.9, 1.0]
    assert pairs.pixel_counts.tolist() == [4, 1, 1]


def test_axes_follow_the_pairs_with_the_most_pixels() -> None:
    """The first axis follows the spread of the pairs with the most pixels."""
    stage1_means, stage2_codes = build_codebook()

    # Two pairs of 100 pixels spread along A00, and two of 1 pixel spread twice as far
    # along A01. Unweighted, A01 would be the first axis.
    pca: PCA = fit_pca(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        pairs=build_pairs(pixel_counts=[100, 100, 1, 1]),
    )

    assert abs(pca.axes[0, 0]) == pytest.approx(expected=1)
    # Weighted variances 200 × 0.5² along A00 and 2 × 1² along A01 give a share of 25/26
    assert pca.explained_variance[0] == pytest.approx(expected=25 / 26)


def test_a_pair_holding_most_pixels_keeps_its_weight_in_a_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sampling a large selection by pixel keeps each pair's share of the weight."""
    # 1,000 pairs, more than the sample of 100. Pair 0 lies at 1 along A00 and holds
    # 9,000 pixels, the other 999 lie at 1 along A01 with one pixel each.
    monkeypatch.setattr(target=cloud_module, name="CLOUD_SAMPLE_SIZE", value=100)
    stage1_means: np.ndarray = np.zeros(shape=(1000, len(EMBEDDING_BANDS)))
    stage1_means[0, 0] = 1
    stage1_means[1:, 1] = 1
    pairs: CodePairs = CodePairs(
        stage1_codes=np.arange(1000),
        stage2_codes=np.zeros(shape=1000, dtype=int),
        inverse_lengths=np.ones(shape=1000),
        pixel_counts=np.array(object=[9000] + [1] * 999),
    )

    pca: PCA = fit_pca(
        stage1_means=stage1_means,
        stage2_codes=np.zeros(shape=(1, len(EMBEDDING_BANDS))),
        pairs=pairs,
    )

    # The centre lies 9,000 / 9,999 = 0.9 along A00, give or take the sampling noise of
    # 100 draws (0.03). A sample of 100 pairs would hold pair 0 only one time in ten
    # and put the centre near 0 or 1 instead.
    assert pca.mean[0] == pytest.approx(expected=0.9, abs=0.1)


def test_pairs_enter_the_fit_as_unit_approximations() -> None:
    """Each pair enters the fit as its inverse length times its two codes."""
    stage1_means, stage2_codes = build_codebook()
    # The pairs (1, 0) at (0.2, 1) and (1, 2) at (0.2, −1) shrink to half their length
    pca: PCA = fit_pca(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        pairs=build_pairs(pixel_counts=[1, 1, 1, 1], inverse_lengths=[1, 1, 0.5, 0.5]),
    )

    # The mean of (0.7, 0), (−0.3, 0), (0.1, 0.5) and (0.1, −0.5)
    np.testing.assert_allclose(actual=pca.mean[:2], desired=[0.15, 0], atol=1e-12)


def test_a_query_is_the_first_axis_and_the_principal_axes_ignore_it() -> None:
    """A query is the first axis, and the principal axes leave out its direction."""
    stage1_means, stage2_codes, pairs = build_random_selection()
    rng: np.random.Generator = np.random.default_rng(seed=1)
    query: np.ndarray = rng.standard_normal(size=len(EMBEDDING_BANDS))
    query /= np.linalg.norm(x=query)

    pca: PCA = fit_pca(
        stage1_means=stage1_means, stage2_codes=stage2_codes, pairs=pairs, query=query
    )

    # The principal axes of the pixels after their part along the query is removed
    centred: np.ndarray = stage1_means - stage1_means.mean(axis=0)
    remaining: np.ndarray = centred - np.outer(centred @ query, query)
    _, _, right_vectors = np.linalg.svd(a=remaining, full_matrices=False)
    np.testing.assert_allclose(actual=pca.axes[0], desired=query)
    np.testing.assert_allclose(
        actual=np.abs(pca.axes[1:] @ right_vectors[:2].T),
        desired=np.eye(N=2),
        atol=1e-9,
    )
    # The share of the variance along the query is the variance of the pixels' scores
    total_variance: float = float(np.sum(a=centred.var(axis=0)))
    assert pca.explained_variance[0] == pytest.approx(
        expected=(centred @ query).var() / total_variance
    )


def test_global_axes_have_a_positive_largest_component() -> None:
    """Without reference axes, the largest component of each axis is positive."""
    stage1_means, stage2_codes, pairs = build_random_selection()

    pca: PCA = fit_pca(
        stage1_means=stage1_means, stage2_codes=stage2_codes, pairs=pairs
    )

    # The component with the largest absolute value in each row (axis)
    largest: np.ndarray = pca.axes[np.arange(3), np.argmax(a=np.abs(pca.axes), axis=1)]
    assert (largest > 0).all()


def test_axes_point_the_same_way_as_the_reference_axes() -> None:
    """Each axis is flipped if it points against the reference axis of the same rank."""
    stage1_means, stage2_codes, pairs = build_random_selection()
    unaligned: PCA = fit_pca(
        stage1_means=stage1_means, stage2_codes=stage2_codes, pairs=pairs
    )
    # References that point against the first and third axis and along the second
    reference_axes: np.ndarray = unaligned.axes * np.array(object=[[-1], [1], [-1]])

    aligned: PCA = fit_pca(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        pairs=pairs,
        reference_axes=reference_axes,
    )

    assert np.allclose(aligned.axes, reference_axes)


def test_a_pixel_lies_at_its_inverse_length_times_its_codes_minus_the_centre() -> None:
    """A pixel lies at its inverse length times its codes' sum, minus the centre."""
    stage1_means, stage2_codes = build_codebook()
    # A centre at 0.2 along A00, and the bands A00, A01 and A02 as the axes
    pca: PCA = PCA(
        mean=np.eye(N=1, M=len(EMBEDDING_BANDS))[0] * 0.2,
        axes=np.eye(N=3, M=len(EMBEDDING_BANDS)),
        explained_variance=np.zeros(shape=3),
    )
    # The pairs (1, 0) and (1, 2) shrink to half their length
    inverse_lengths: np.ndarray = np.array(object=[1, 1, 0.5, 0.5])

    cloud: CloudPositions = get_cloud_positions(
        pca=pca,
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        pairs=build_pairs(pixel_counts=[1, 1, 1, 1], inverse_lengths=[1, 1, 0.5, 0.5]),
    )

    # The pairs at (0.7, 0), (−0.3, 0), (0.1, 0.5) and (0.1, −0.5) lie at most 0.5 from
    # the centre, which makes 0.5 the radius
    pair_places: np.ndarray = (
        inverse_lengths[:, np.newaxis]
        * (cloud.code_positions[[0, 0, 1, 1]] + cloud.code_positions[[2, 3, 2, 4]])
        - cloud.centre
    )
    expected: np.ndarray = np.array(
        object=[[1, 0, 0], [-1, 0, 0], [-0.2, 1, 0], [-0.2, -1, 0]]
    )
    np.testing.assert_allclose(actual=pair_places, desired=expected, atol=1e-6)


def test_cloud_radius_holds_nearly_all_selected_pixels() -> None:
    """The radius comes from the coordinates of the pixels and not of the pairs."""
    # 999 pixels at 1 along A00 and one pixel at 100, with A00, A01 and A02 as the axes
    # (3,000 coordinates, 2,000 of them 0)
    stage1_means: np.ndarray = np.zeros(shape=(2, len(EMBEDDING_BANDS)))
    stage1_means[:, 0] = [1, 100]
    pca: PCA = PCA(
        mean=np.zeros(shape=len(EMBEDDING_BANDS)),
        axes=np.eye(N=3, M=len(EMBEDDING_BANDS)),
        explained_variance=np.zeros(shape=3),
    )

    cloud: CloudPositions = get_cloud_positions(
        pca=pca,
        stage1_means=stage1_means,
        stage2_codes=np.zeros(shape=(1, len(EMBEDDING_BANDS))),
        pairs=CodePairs(
            stage1_codes=np.array(object=[0, 1]),
            stage2_codes=np.array(object=[0, 0]),
            inverse_lengths=np.ones(shape=2),
            pixel_counts=np.array(object=[999, 1]),
        ),
    )

    # A radius of 1 leaves the positions unscaled. Counted per pair instead of per
    # pixel, the far pair would be 1 in 6 coordinates and set the radius to 100.
    assert cloud.code_positions[:2, 0].tolist() == [1, 100]


def test_cloud_places_every_code_scaled_by_the_radius_with_stage1_codes_first() -> None:
    """The positions are the codes divided by the radius, stage-1 codes first."""
    stage1_means, stage2_codes = build_codebook()
    # Nearly all pixels lie 0.5 from the centre along A00, which makes 0.5 the radius
    pairs: CodePairs = build_pairs(pixel_counts=[1000, 1000, 1, 1])
    pca: PCA = fit_pca(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        pairs=pairs,
        reference_axes=np.eye(N=3, M=len(EMBEDDING_BANDS)),
    )

    cloud: CloudPositions = get_cloud_positions(
        pca=pca, stage1_means=stage1_means, stage2_codes=stage2_codes, pairs=pairs
    )

    # The codes along A00 and A01 divided by 0.5, and the centre at 0.2 along A00
    expected: np.ndarray = np.array(
        object=[[1.4, 0, 0], [0.4, 2, 0], [0, 0, 0], [-2, 0, 0], [0, -4, 0]]
    )
    assert cloud.code_positions.dtype == np.float32
    np.testing.assert_allclose(actual=cloud.code_positions, desired=expected, atol=1e-3)
    np.testing.assert_allclose(actual=cloud.centre, desired=[0.4, 0, 0], atol=1e-3)
