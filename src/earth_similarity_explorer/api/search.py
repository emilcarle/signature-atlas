"""The mean and the alpha of a selection, and the decoding of score levels.

A search ranks the area's pixels by the signature of its selection. The selection's
mean and alpha give that signature. The API decodes score levels the way the web page
does, so a threshold highlights the same pixels in both.

Terms:
    ground share: Sum of the part weights of a selection's ground parts.

Terms of the codebook are defined in pipeline.codebook, those of the query and the
scores in shared.search, those of the release and the signature in shared.release and
those of the selection in api.selection.
"""

import numpy as np

from earth_similarity_explorer.settings import SCORE_DTYPE, SCORE_LEVEL_MAX


def get_selection_mean(
    stage1_means: np.ndarray,
    stage2_codes: np.ndarray,
    stage1_weights: np.ndarray,
    stage2_weights: np.ndarray,
    pixel_count: int,
) -> np.ndarray:
    """Return the mean of the selected pixels' approximations.

    The weight of a code is the sum of the inverse lengths of all selected pixels that
    use this code.

    Args:
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        stage1_weights: Weight of each stage-1 code (float64 array, K1).
        stage2_weights: Weight of each stage-2 code (float64 array, K2).
        pixel_count: Number of selected pixels.

    Returns:
        The selection's mean (float64 array, 64).
    """
    # Calculate the weighted sum of the stage-1 means and of the stage-2 codes (by the
    # summed inverse lengths of each code, 64) and divide it by the number of pixels
    return (stage1_weights @ stage1_means + stage2_weights @ stage2_codes) / pixel_count


def get_selection_alpha(
    ground_share: float, class_alpha: float, ground_alpha: float
) -> float:
    """Get the alpha of a selection's signature matrix from its ground share.

    The alpha moves on a log scale from the class alpha at a ground share of 0 to the
    ground alpha at a ground share of 1.

    Args:
        ground_share: The selection's ground share (0 to 1).
        class_alpha: Alpha of a selection without ground pixels (positive).
        ground_alpha: Alpha of a selection of ground pixels only (positive).

    Returns:
        The selection's alpha.
    """
    # Weigh the two alphas by the ground share on a log scale (a weighted geometric
    # mean)
    return class_alpha ** (1 - ground_share) * ground_alpha**ground_share


def decode_scores(encoded_scores: bytes, score_bound: float) -> np.ndarray:
    """Decode one stage's score levels into scores the way the web page does.

    Args:
        encoded_scores: Score level of each code (bytes, one little-endian uint16 per
            code).
        score_bound: Score bound of the stage.

    Returns:
        Score of each code (float64 array, codes).
    """
    # Read the 16-bit integers (0 to SCORE_LEVEL_MAX)
    levels: np.ndarray = np.frombuffer(buffer=encoded_scores, dtype=SCORE_DTYPE)
    # Map 0…SCORE_LEVEL_MAX back to −bound…bound
    return levels / SCORE_LEVEL_MAX * 2 * score_bound - score_bound
