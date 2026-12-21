"""Tests of the scores of the codes in a search (shared.search)."""

import numpy as np
import pytest

from earth_similarity_explorer.settings import SCORE_DTYPE
from earth_similarity_explorer.shared.search import (
    encode_scores,
    get_score_scale,
    score_codes,
)


# TESTS
def test_code_scores_combine_into_the_cosine_of_two_approximations() -> None:
    """A pixel's score sum times its inverse length is its cosine to the query."""
    # Four stage-1 means and three shorter stage-2 codes of 64 values
    rng: np.random.Generator = np.random.default_rng(seed=0)
    stage1_means: np.ndarray = rng.normal(size=(4, 64))
    stage2_codes: np.ndarray = rng.normal(scale=0.1, size=(3, 64))

    # A click on a pixel with stage-1 code 1 and stage-2 code 2
    stage1_scores, stage2_scores = score_codes(
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        query_vector=stage1_means[1] + stage2_codes[2],
    )

    # The approximations of all 12 code pairs (4 × 3 × 64) and the clicked one
    approximations: np.ndarray = stage1_means[:, None] + stage2_codes[None, :]
    clicked: np.ndarray = approximations[1, 2]
    cosines: np.ndarray = (approximations @ clicked) / (
        np.linalg.norm(x=approximations, axis=-1) * np.linalg.norm(x=clicked)
    )
    combined: np.ndarray = (
        stage1_scores[:, None] + stage2_scores[None, :]
    ) / np.linalg.norm(x=approximations, axis=-1)
    np.testing.assert_allclose(actual=combined, desired=cosines)


def test_score_scale_lets_the_stage_closer_to_its_bound_reach_it() -> None:
    """The scale stretches both stages until the first of them reaches its bound."""
    # Stage 1 could stretch 2 times to its bound 1, stage 2 only 1.25 times to 0.1
    scale: float = get_score_scale(
        stage1_scores=np.array(object=[-0.5, 0.2]),
        stage2_scores=np.array(object=[0.08, -0.01]),
        stage1_score_bound=1.0,
        stage2_score_bound=0.1,
    )

    assert scale == pytest.approx(expected=1.25)


def test_encode_scores_maps_the_score_range_onto_16_bit_integers() -> None:
    """Scores span the score levels from minus to plus the bound and clip beyond it."""
    # The ends, the middle and a score that float rounding pushed past the bound
    scores: np.ndarray = np.array(object=[-0.5, 0.0, 0.5, 0.5000001])

    levels: np.ndarray = np.frombuffer(
        buffer=encode_scores(scores=scores, score_bound=0.5), dtype=SCORE_DTYPE
    )

    assert levels.tolist() == [0, 32768, 65535, 65535]
