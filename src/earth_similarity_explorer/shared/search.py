"""Scores of the codes in a search, which both the pipeline and the API use.

A search scores every stage-1 mean and every stage-2 code against a query. A pixel's
similarity to the query is the sum of its two codes' scores times its inverse length.
The web page receives the scores as score levels.

Terms:
    query: Vector that the pixels are compared with. A search's query is the signature
        of its selection.
    score: Inner product of a stage-1 mean or a stage-2 code with the unit-length
        query, times the search's score scale.
    score scale: Factor that stretches all scores of a search until the stage closer to
        its score bound reaches the bound. The factor keeps the order of the pixels and
        uses the whole range of the score levels.
    score level: A score stored as a 16-bit integer. Minus the stage's score bound
        becomes 0 and plus the score bound becomes SCORE_LEVEL_MAX.

Terms of the codebook are defined in pipeline.codebook and those of the release and the
signature in shared.release.
"""

import numpy as np

from earth_similarity_explorer.settings import SCORE_DTYPE, SCORE_LEVEL_MAX


def score_codes(
    stage1_means: np.ndarray, stage2_codes: np.ndarray, query_vector: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Score every stage-1 mean and every stage-2 code against a query.

    Args:
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        query_vector: Query of any length (float array, 64).

    Returns:
        stage1_scores: Score of each stage-1 mean (float array, K1).
        stage2_scores: Score of each stage-2 code (float array, K2).
    """
    # Scale the query to unit length (64)
    query_vector = query_vector / np.linalg.norm(x=query_vector)
    # Calculate the dot product of every code with the query (K1 and K2 scores)
    return stage1_means @ query_vector, stage2_codes @ query_vector


def get_score_scale(
    stage1_scores: np.ndarray,
    stage2_scores: np.ndarray,
    stage1_score_bound: float,
    stage2_score_bound: float,
) -> float:
    """Get the score scale of a search from its unscaled scores.

    Args:
        stage1_scores: Unscaled score of each stage-1 mean (float array, K1).
        stage2_scores: Unscaled score of each stage-2 code (float array, K2).
        stage1_score_bound: Score bound of the stage-1 codes.
        stage2_score_bound: Score bound of the stage-2 codes.

    Returns:
        The score scale (at least 1).
    """
    # Calculate for each stage how far its largest score could stretch to the bound and
    # keep the smaller stretch, so neither stage passes its bound
    return min(
        stage1_score_bound / float(np.abs(stage1_scores).max()),
        stage2_score_bound / float(np.abs(stage2_scores).max()),
    )


def get_search_scale(
    stage1_means: np.ndarray,
    stage2_codes: np.ndarray,
    stage1_score_bound: float,
    stage2_score_bound: float,
    query_vector: np.ndarray,
) -> float:
    """Get the score scale of the search for a query.

    Args:
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        stage1_score_bound: Score bound of the stage-1 codes.
        stage2_score_bound: Score bound of the stage-2 codes.
        query_vector: Query of any length (float array, 64).

    Returns:
        The score scale.
    """
    stage1_scores, stage2_scores = score_codes(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        query_vector=query_vector,
    )
    return get_score_scale(
        stage1_scores=stage1_scores,
        stage2_scores=stage2_scores,
        stage1_score_bound=stage1_score_bound,
        stage2_score_bound=stage2_score_bound,
    )


def encode_scores(scores: np.ndarray, score_bound: float) -> bytes:
    """Clip one stage's scores to its score bound and encode them as score levels.

    Args:
        scores: Score of each code of the stage (float array, codes).
        score_bound: Score bound of the stage.

    Returns:
        Score level of each code (bytes, one little-endian uint16 per code).
    """
    # Clip scores that float rounding pushed past the bound, which would wrap around
    # to 0
    clipped: np.ndarray = np.clip(a=scores, a_min=-score_bound, a_max=score_bound)
    # Map −bound…bound to 0…SCORE_LEVEL_MAX, so a score of 0 becomes the middle level
    levels: np.ndarray = np.round(
        a=(clipped + score_bound) / (2 * score_bound) * SCORE_LEVEL_MAX
    )
    return levels.astype(dtype=SCORE_DTYPE).tobytes()


def encode_code_scores(
    stage1_means: np.ndarray,
    stage2_codes: np.ndarray,
    stage1_score_bound: float,
    stage2_score_bound: float,
    query_vector: np.ndarray,
) -> tuple[bytes, bytes]:
    """Score every code against a query and encode the scores as the page receives them.

    The scores carry the search's score scale.

    Args:
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        stage1_score_bound: Score bound of the stage-1 codes.
        stage2_score_bound: Score bound of the stage-2 codes.
        query_vector: Query of any length (float array, 64).

    Returns:
        encoded_stage1_scores: Score level of each stage-1 code (bytes, one
            little-endian uint16 per code).
        encoded_stage2_scores: Score level of each stage-2 code (bytes, one
            little-endian uint16 per code).
    """
    # Score every code against the query
    stage1_scores, stage2_scores = score_codes(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        query_vector=query_vector,
    )
    # Stretch both stages' scores by the same factor, so the order of the pixels stays
    scale: float = get_score_scale(
        stage1_scores=stage1_scores,
        stage2_scores=stage2_scores,
        stage1_score_bound=stage1_score_bound,
        stage2_score_bound=stage2_score_bound,
    )
    # Encode each stage on its own bound
    return (
        encode_scores(scores=stage1_scores * scale, score_bound=stage1_score_bound),
        encode_scores(scores=stage2_scores * scale, score_bound=stage2_score_bound),
    )
