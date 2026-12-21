"""Tests of the class probabilities and similarities (api.classes)."""

import numpy as np

from earth_similarity_explorer.api.classes import find_most_probable_classes
from earth_similarity_explorer.settings import EMBEDDING_BANDS
from earth_similarity_explorer.shared.cloud import CodePairs
from earth_similarity_explorer.shared.release import ReleaseClass


# HELPER FUNCTIONS
def build_class(
    key: str, curve_scores: list[float], curve_probabilities: list[float]
) -> ReleaseClass:
    """Return a class with a probability curve and placeholders for its other fields.

    Args:
        key: The class's key.
        curve_scores: Scores of the curve's points, lowest first.
        curve_probabilities: Probability at each of these scores.

    Returns:
        The class (ReleaseClass).
    """
    return ReleaseClass(
        key=key,
        label_set="test-set",
        name=key,
        pixels=1,
        best_f1=1.0,
        threshold=0.0,
        score_min=-1.0,
        score_max=1.0,
        curve_scores=curve_scores,
        curve_probabilities=curve_probabilities,
        mean=[0.0] * len(EMBEDDING_BANDS),
        signature=[1.0, *[0.0] * (len(EMBEDDING_BANDS) - 1)],
        score_scale=1.0,
    )


# TESTS
def test_each_pair_gets_the_class_with_the_highest_probability() -> None:
    """Each code pair gets the class that the curves make most probable for it."""
    # Stage-1 means east and west, one stage-2 code of zero, and the pairs (0, 0) and
    # (1, 0) with the inverse length 1
    stage1_means: np.ndarray = np.zeros(shape=(2, len(EMBEDDING_BANDS)))
    stage1_means[:, 0] = [1, -1]
    stage2_codes: np.ndarray = np.zeros(shape=(1, len(EMBEDDING_BANDS)))
    pairs: CodePairs = CodePairs(
        stage1_codes=np.array(object=[0, 1]),
        stage2_codes=np.array(object=[0, 0]),
        inverse_lengths=np.array(object=[1.0, 1.0]),
        pixel_counts=np.array(object=[1, 1]),
    )
    # Class E points east, and its probability rises from 0 to 1 between the scores -1
    # and 1. Class C stays at 0.6 whatever the score.
    class_signatures: np.ndarray = np.zeros(shape=(2, len(EMBEDDING_BANDS)))
    class_signatures[0, 0] = 1
    classes: list[ReleaseClass] = [
        build_class(key="E", curve_scores=[-1.0, 1.0], curve_probabilities=[0.0, 1.0]),
        build_class(key="C", curve_scores=[0.0], curve_probabilities=[0.6]),
    ]

    most_probable: np.ndarray = find_most_probable_classes(
        class_signatures=class_signatures,
        classes=classes,
        stage1_means=stage1_means,
        stage2_codes=stage2_codes,
        pairs=pairs,
    )

    # The east pair has E at 1 against C at 0.6, the west pair E at 0 against C at 0.6
    np.testing.assert_array_equal(actual=most_probable, desired=[0, 1])
