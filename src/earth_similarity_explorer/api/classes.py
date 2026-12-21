"""Probabilities and similarities of an area's classes for a pixel.

Each class's signature scores the pixel's approximation. The class's probability curve
then turns the score into the probability that the pixel belongs to the class, and the
class's score range turns it into a similarity.

Terms:
    class probability: Probability that a pixel belongs to a class, given the pixel's
        score under the class's signature. It is read from the class's probability curve
        in a straight line between the curve's points. Beyond the curve's lowest or
        highest score it stays at the probability there.
    class similarity: A pixel's score under a class's signature on a scale from 0 at the
        class's lowest score in the area to 1 at its highest. A score beyond this range
        stays at 0 or 1.
    most probable class: The class with the highest class probability for a pixel
        among the classes to choose from.

Terms of the release are defined in shared.release, those of the classes in
pipeline.stages.labels and those of the cloud in shared.cloud.
"""

import numpy as np

from earth_similarity_explorer.shared.cloud import CodePairs
from earth_similarity_explorer.shared.release import ReleaseClass


def get_class_probabilities(
    scores: np.ndarray, classes: list[ReleaseClass]
) -> np.ndarray:
    """Return the class probability of every class for a pixel.

    Args:
        scores: The pixel's score under each class's signature (float64 array,
            classes).
        classes: The release's classes (list of ReleaseClass).

    Returns:
        Class probability of each class (float64 array, classes).
    """
    # Read each class's probability from its curve at the pixel's score
    return np.array(
        object=[
            np.interp(
                x=score,
                xp=release_class.curve_scores,
                fp=release_class.curve_probabilities,
            )
            for score, release_class in zip(scores, classes, strict=True)
        ]
    )


def get_class_similarities(
    scores: np.ndarray, classes: list[ReleaseClass]
) -> np.ndarray:
    """Return the class similarity of every class for a pixel.

    Args:
        scores: The pixel's score under each class's signature (float64 array,
            classes).
        classes: The release's classes (list of ReleaseClass).

    Returns:
        Class similarity of each class (float64 array, classes).
    """
    score_mins: np.ndarray = np.array(
        object=[release_class.score_min for release_class in classes]
    )
    score_maxs: np.ndarray = np.array(
        object=[release_class.score_max for release_class in classes]
    )
    # Place each score within its class's range and keep it between 0 and 1
    return np.clip(
        a=(scores - score_mins) / (score_maxs - score_mins), a_min=0.0, a_max=1.0
    )


def find_most_probable_classes(
    class_signatures: np.ndarray,
    classes: list[ReleaseClass],
    stage1_means: np.ndarray,
    stage2_codes: np.ndarray,
    pairs: CodePairs,
) -> np.ndarray:
    """Find the class that each code pair most probably belongs to.

    The first of several equally probable classes wins.

    Args:
        class_signatures: Signature of each class to choose from (float64 array,
            classes × 64).
        classes: The classes to choose from, in the same order (list of ReleaseClass).
        stage1_means: Stage-1 means (float32 array, K1 × 64).
        stage2_codes: Stage-2 codes (float32 array, K2 × 64).
        pairs: The code pairs (CodePairs).

    Returns:
        Position of each pair's most probable class in classes (int64 array, pairs).
    """
    # Score every stage-1 mean and stage-2 code under each class's signature
    # (classes × K1 and classes × K2)
    stage1_scores: np.ndarray = class_signatures @ stage1_means.T
    stage2_scores: np.ndarray = class_signatures @ stage2_codes.T
    most_probable: np.ndarray = np.zeros(shape=len(pairs.pixel_counts), dtype=np.int64)
    highest_probabilities: np.ndarray = np.full(
        shape=len(pairs.pixel_counts), fill_value=-1.0
    )
    # Go through the classes one at a time, since all classes at once would take
    # hundreds of megabytes for a large view
    for class_position, release_class in enumerate(classes):
        # Score each pair as the sum of its two codes' scores times its inverse length
        pair_scores: np.ndarray = (
            stage1_scores[class_position][pairs.stage1_codes]
            + stage2_scores[class_position][pairs.stage2_codes]
        ) * pairs.inverse_lengths
        # Read the class's probability for each pair from the class's curve
        probabilities: np.ndarray = np.interp(
            x=pair_scores,
            xp=release_class.curve_scores,
            fp=release_class.curve_probabilities,
        )
        # Keep this class for the pairs where it is more probable than all before it
        is_more_probable: np.ndarray = probabilities > highest_probabilities
        most_probable[is_more_probable] = class_position
        highest_probabilities[is_more_probable] = probabilities[is_more_probable]
    return most_probable
