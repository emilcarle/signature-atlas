"""The 3D point cloud of a selection, which both the pipeline and the API use.

The cloud axes are fitted to the selection's code pairs, and each pair counts by its
pixels. Every code then gets a cloud position, and the cloud gets a centre. The web page
places each pixel at its inverse length times the sum of its two codes' positions, minus
the centre.

Terms:
    cloud axes: The three axes of a cloud, unit vectors in the 64 embedding dimensions.
        With a query, the first axis is the query, so a pixel's place along it is its
        similarity. The other two are the largest principal axes of the selected
        pixels once the query's direction is removed. Without a query, the three are the
        largest principal axes. Each pixel enters as its unit approximation.
    cloud radius: The CLOUD_RADIUS_PERCENTILE percentile of the selected pixels'
        distances from the cloud's centre along the three cloud axes, so nearly all of
        them lie within ±1 radius. The three axes share it.
    cloud position: A code's coordinates along the three cloud axes, divided by the
        cloud radius. A pixel's place in the cloud is its inverse length times the
        sum of its two codes' positions, minus the centre's position.

Terms of the codebook are defined in pipeline.codebook, those of the release in
shared.release, those of the query in shared.search and those of the selection in
api.selection.
"""

from dataclasses import dataclass

import numpy as np

from earth_similarity_explorer.settings import (
    CLOUD_RADIUS_PERCENTILE,
    CLOUD_SAMPLE_SEED,
    CLOUD_SAMPLE_SIZE,
    POSITION_DTYPE,
)


@dataclass(frozen=True)
class CodePairs:
    """The different code pairs among a selection's pixels and their pixel counts.

    The pairs are sorted by stage-1 code and then by stage-2 code.

    Attributes:
        stage1_codes: Stage-1 code of each pair (int64 array, pairs).
        stage2_codes: Stage-2 code of each pair (int64 array, pairs).
        inverse_lengths: Inverse length of each pair (float64 array, pairs).
        pixel_counts: Number of selected pixels that have each pair (int64 array,
            pairs).
    """

    stage1_codes: np.ndarray
    stage2_codes: np.ndarray
    inverse_lengths: np.ndarray
    pixel_counts: np.ndarray


@dataclass(frozen=True)
class PCA:
    """The cloud axes of a selection's pixels and the cloud's centre.

    Attributes:
        mean: Centre of the cloud as the mean of the selected pixels' unit
            approximations (float64 array, 64).
        axes: The cloud axes as unit vectors in rows (float64 array, 3 × 64).
        explained_variance: Share of the total variance along each axis (float64 array,
            3).
    """

    mean: np.ndarray
    axes: np.ndarray
    explained_variance: np.ndarray


@dataclass(frozen=True)
class CloudPositions:
    """Where a cloud places every code and its centre.

    Attributes:
        code_positions: Cloud position of every stage-1 code and then of every stage-2
            code (float array of POSITION_DTYPE, (K1 + K2) × 3).
        centre: The cloud's centre along each axis divided by the cloud radius
            (float64 array, 3).
        radius: The cloud radius.
    """

    code_positions: np.ndarray
    centre: np.ndarray
    radius: float


# CODE PAIRS
def count_code_pairs(
    stage1_codes: np.ndarray,
    stage2_codes: np.ndarray,
    inverse_lengths: np.ndarray,
    pixel_counts: np.ndarray,
    stage2_count: int,
) -> CodePairs:
    """Count the selected pixels of each different pair of stage-1 and stage-2 code.

    Each row stands for one or more selected pixels that share both codes. A row can be
    a single pixel or a group of counted pixels.

    Args:
        stage1_codes: Stage-1 code of each row (uint32 array, rows).
        stage2_codes: Stage-2 code of each row (uint32 array, rows).
        inverse_lengths: Inverse length of each row (float64 array, rows).
        pixel_counts: Number of selected pixels in each row (int64 array, rows).
        stage2_count: Number of stage-2 codes (K2).

    Returns:
        The different code pairs and their pixel counts (CodePairs).
    """
    # Number each pair as one integer (stage-1 code × K2 + stage-2 code), since finding
    # single numbers is much faster than finding rows of two
    pair_ids, first_row_of_pair, pair_of_row = np.unique(
        ar=stage1_codes.astype(dtype=np.int64) * stage2_count + stage2_codes,
        return_index=True,
        return_inverse=True,
    )
    # Sum the pixels of the rows of each pair (float64 sums, exact for whole numbers)
    pair_pixel_counts: np.ndarray = np.bincount(pair_of_row, weights=pixel_counts)
    # Split each number back into its two codes. Every row of a pair has the pair's
    # inverse length, so the first row gives it.
    return CodePairs(
        stage1_codes=pair_ids // stage2_count,
        stage2_codes=pair_ids % stage2_count,
        inverse_lengths=inverse_lengths[first_row_of_pair],
        pixel_counts=pair_pixel_counts.astype(dtype=np.int64),
    )


def draw_pixel_sample(pairs: CodePairs) -> CodePairs:
    """Draw a sample of a selection's pixels, or keep them all if there are few.

    A selection of more than CLOUD_SAMPLE_SIZE pixels gives a sample of that many pixels
    drawn with a fixed seed. Each drawn pair then counts by its number of draws.

    Args:
        pairs: The selection's code pairs and their pixel counts (CodePairs).

    Returns:
        The sampled code pairs and their pixel counts (CodePairs).
    """
    # Keep every pair when the selection has at most CLOUD_SAMPLE_SIZE pixels
    if pairs.pixel_counts.sum() <= CLOUD_SAMPLE_SIZE:
        return pairs
    # Otherwise draw CLOUD_SAMPLE_SIZE pixels (fixed seed, so the same selection always
    # gets the same sample) and count each drawn pair by its draws
    # Drawing pairs by their pixels keeps the weight of the few pairs that hold most
    # pixels of a uniform cover like water, which a draw of pairs would miss by chance
    rng: np.random.Generator = np.random.default_rng(seed=CLOUD_SAMPLE_SEED)
    drawn_pairs: np.ndarray = rng.choice(
        a=len(pairs.pixel_counts),
        size=CLOUD_SAMPLE_SIZE,
        p=pairs.pixel_counts / pairs.pixel_counts.sum(),
    )
    sample, draws = np.unique(ar=drawn_pairs, return_counts=True)
    return CodePairs(
        stage1_codes=pairs.stage1_codes[sample],
        stage2_codes=pairs.stage2_codes[sample],
        inverse_lengths=pairs.inverse_lengths[sample],
        pixel_counts=draws,
    )


# PCA
def get_cloud_axes(
    covariance: np.ndarray,
    reference_axes: np.ndarray | None = None,
    query: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the cloud axes of some pixels and the share of their variance along each.

    The sign of each principal axis is set in one of two ways. With reference axes, each
    principal axis points the same way as the reference axis of the same rank. Without
    them, the largest component of each principal axis is positive.

    Args:
        covariance: Covariance between the bands of the pixels (float64 array, 64 × 64).
        reference_axes: Axes for the principal axes to point along (float64 array, 3 ×
            64). None leaves the sign of each axis to its largest component.
        query: Query that becomes the first axis (float64 unit vector, 64). None gives
            three principal axes.

    Returns:
        axes: The cloud axes as unit vectors in rows (float64 array, 3 × 64).
        explained_variance: Share of the total variance along each axis (float64 array,
            3).
    """
    # With a query, find two principal axes beside it, and without one three
    principal_axis_count: int = 3 if query is None else 2
    # Remove the query's direction from the covariance (P C P with P = I − q qᵀ), so the
    # principal axes show how the pixels vary apart from their similarity
    remaining_covariance: np.ndarray = covariance
    if query is not None:
        projection: np.ndarray = np.eye(N=len(query)) - np.outer(query, query)
        remaining_covariance = projection @ covariance @ projection
    # Calculate the eigenvectors and their variances
    variances, eigenvectors = np.linalg.eigh(a=remaining_covariance)
    # Keep the eigenvectors with the highest variance, the largest first
    principal_axes: np.ndarray = eigenvectors[:, ::-1][:, :principal_axis_count].T
    principal_variances: np.ndarray = variances[::-1][:principal_axis_count]

    # Without reference axes, the largest value of each axis sets its positive direction
    if reference_axes is None:
        signed_by: np.ndarray = principal_axes[
            np.arange(principal_axis_count),
            np.argmax(a=np.abs(principal_axes), axis=1),
        ]
    # With reference axes, follow their orientation, so the clouds of different
    # selections don't appear mirrored
    else:
        signed_by = np.vecdot(principal_axes, reference_axes[:principal_axis_count])
    # Multiply each axis whose chosen value is negative by −1 to flip it
    signs: np.ndarray = np.where(signed_by < 0, -1.0, 1.0)
    principal_axes = principal_axes * signs[:, None]

    # Divide by the total variance of the pixels (the trace of the covariance)
    total_variance: float = float(np.trace(a=covariance))
    if query is None:
        return principal_axes, principal_variances / total_variance
    # Put the query first, with the pixels' variance along it (qᵀ C q)
    return (
        np.vstack([query, principal_axes]),
        np.concatenate([[query @ covariance @ query], principal_variances])
        / total_variance,
    )


def fit_pca(
    stage1_means: np.ndarray,
    stage2_codes: np.ndarray,
    pairs: CodePairs,
    reference_axes: np.ndarray | None = None,
    query: np.ndarray | None = None,
) -> PCA:
    """Fit the cloud axes and the cloud's centre to a selection's code pairs.

    The fit uses the pixel sample of draw_pixel_sample, in which each code pair counts
    by its number of pixels. The axes are signed as get_cloud_axes describes.

    Args:
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        pairs: The selection's code pairs and their pixel counts (CodePairs).
        reference_axes: Axes for the principal axes to point along (float64 array, 3 ×
            64). None leaves the sign of each axis to its largest component.
        query: Query that becomes the first axis (float64 unit vector, 64). None gives
            three principal axes.

    Returns:
        The cloud axes, the cloud's centre and the explained variance (PCA).
    """
    sample: CodePairs = draw_pixel_sample(pairs=pairs)
    # Build the unit approximations of the sampled pairs (inverse length times stage-1
    # mean plus stage-2 code, N × 64) only for the sample, since all pairs of the whole
    # area take 160 MB
    vectors: np.ndarray = sample.inverse_lengths[:, np.newaxis] * (
        stage1_means[sample.stage1_codes] + stage2_codes[sample.stage2_codes]
    )
    # Calculate the weighted mean (by pixel count) for each band (64)
    # The mean vector is the centre of the cloud
    mean: np.ndarray = np.average(a=vectors, axis=0, weights=sample.pixel_counts)
    # Calculate the weighted covariance (by pixel count) between the bands (64 × 64)
    covariance: np.ndarray = np.cov(
        m=vectors, rowvar=False, aweights=sample.pixel_counts, bias=True
    )
    # Find the cloud axes, the query first if there is one
    axes, explained_variance = get_cloud_axes(
        covariance=covariance, reference_axes=reference_axes, query=query
    )
    return PCA(
        mean=mean,
        axes=axes,
        explained_variance=explained_variance,
    )


# POSITIONS
def get_cloud_positions(
    pca: PCA, stage1_means: np.ndarray, stage2_codes: np.ndarray, pairs: CodePairs
) -> CloudPositions:
    """Place every code and the centre of a selection's cloud along the cloud axes.

    Args:
        pca: The selection's cloud axes and the cloud's centre (PCA).
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        pairs: The selection's code pairs and their pixel counts (CodePairs).

    Returns:
        The codes' positions, the centre and the cloud radius (CloudPositions).
    """
    # Measure every stage-1 mean and every stage-2 code along each axis
    # ((K1 + K2) × 3)
    code_coordinates: np.ndarray = (
        np.concatenate([stage1_means, stage2_codes]) @ pca.axes.T
    )
    # Measure the cloud's centre along each axis (3)
    centre: np.ndarray = pca.mean @ pca.axes.T
    # Calculate each pair's coordinates around the centre, its inverse length times the
    # sum of its two codes' coordinates minus the centre (pairs × 3)
    pair_coordinates: np.ndarray = (
        pairs.inverse_lengths[:, np.newaxis]
        * (
            code_coordinates[pairs.stage1_codes]
            + code_coordinates[len(stage1_means) + pairs.stage2_codes]
        )
        - centre
    )
    # Repeat each pair's distances once per pixel (pixels × 3)
    # A plain percentile over the pixels takes 8 ms for the whole area, a percentile
    # over the pairs weighted by their pixels 150 ms
    pixel_distances: np.ndarray = np.repeat(
        a=np.abs(pair_coordinates), repeats=pairs.pixel_counts, axis=0
    )
    # Calculate the radius as the CLOUD_RADIUS_PERCENTILE of the pixels' distances
    # along all three axes
    # One radius for all axes keeps the cloud's proportions, so a query's axis shows
    # how little the pixels vary in similarity, and a percentile keeps a few outliers
    # from squeezing the rest of the cloud together
    radius: float = float(np.percentile(a=pixel_distances, q=CLOUD_RADIUS_PERCENTILE))
    # Divide the codes and the centre by the radius
    return CloudPositions(
        code_positions=(code_coordinates / radius).astype(dtype=POSITION_DTYPE),
        centre=centre / radius,
        radius=radius,
    )
