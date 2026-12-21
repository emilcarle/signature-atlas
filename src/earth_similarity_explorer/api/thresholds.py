"""Thresholds of the similarity slider and the class marks of a search.

The release counts the area's pixels once per combination of codes and inverse length.
For each search, the slider's positions split the range of these combinations'
similarities into equal steps. Counting the area's pixels in each step gives the share
that each position's threshold highlights. The thresholds then light the release's
labelled pixels. For every class, the F1 at each slider position says how well that
position finds the class's labelled pixels. A class gets a mark at its best position
when the search finds the class clearly better than lighting pixels at random would. A
class that the selection holds always gets a mark there.

Terms:
    slider position: One step of the similarity slider. Position 0 stands for the
        area's least similar pixel and position SLIDER_STEPS for its most similar pixel.
        The positions between them follow in equal steps of similarity.
    share: Fraction of the area's pixels (0 to 1).
    threshold: Similarity at or above which a pixel is highlighted.
    class mark: Slider position at which a search finds a class best. The slider marks
        it when the class's chance gain there reaches CLASS_MARK_MIN_GAIN, and always
        for a class that the selection holds.
    chance gain: A position's F1 for a class minus the F1 that lighting as many
        labelled pixels at random would reach. Lighting the whole area already gives a
        large class a high F1 but a chance gain of 0.

Terms of the release are defined in shared.release, those of the query and the scores
in shared.search and those of the classes in pipeline.stages.labels.
"""

from dataclasses import dataclass

import numpy as np
import obstore
from obstore.store import ObjectStore

from earth_similarity_explorer.api.tiles import decode_inverse_lengths, split_code_ids
from earth_similarity_explorer.settings import (
    CLASS_MARK_MIN_GAIN,
    CODE_PIXEL_COUNTS_DTYPE,
    CODE_PIXEL_COUNTS_FILE,
    LABELLED_PIXEL_CLASSES_DTYPE,
    LABELLED_PIXEL_CLASSES_FILE,
    LABELLED_PIXELS_DTYPE,
    LABELLED_PIXELS_FILE,
    SLIDER_STEPS,
)
from earth_similarity_explorer.shared.release import ReleaseMetadata


# SLIDER THRESHOLDS
@dataclass(frozen=True)
class PixelCounts:
    """The area's pixels counted per combination of codes and inverse length.

    The combinations are sorted by packed ID and then by inverse length byte.

    Attributes:
        stage1_codes: Stage-1 code of each combination (uint32 array, combinations).
        stage2_codes: Stage-2 code of each combination (uint32 array, combinations).
        inverse_lengths: Inverse length of each combination (float64 array,
            combinations).
        pixel_counts: Number of the area's pixels in each combination (int64 array,
            combinations).
    """

    stage1_codes: np.ndarray
    stage2_codes: np.ndarray
    inverse_lengths: np.ndarray
    pixel_counts: np.ndarray


def read_code_pixel_counts(
    release: ObjectStore, metadata: ReleaseMetadata
) -> PixelCounts:
    """Read the area's pixels per combination from the release's code pixel counts.

    Args:
        release: Storage of the area's release folder (obstore ObjectStore).
        metadata: Metadata of the release (ReleaseMetadata).

    Returns:
        The combinations and their pixel counts (PixelCounts).

    Raises:
        ValueError: The code pixel counts file doesn't hold whole records.
    """
    code_pixel_counts: np.ndarray = np.frombuffer(
        buffer=obstore.get(store=release, path=CODE_PIXEL_COUNTS_FILE).bytes(),
        dtype=CODE_PIXEL_COUNTS_DTYPE,
    )
    # Split each packed ID into its two codes
    stage1_codes, stage2_codes = split_code_ids(
        packed_ids=code_pixel_counts["packed_id"], stage2_bits=metadata.stage2_bits
    )
    return PixelCounts(
        stage1_codes=stage1_codes,
        stage2_codes=stage2_codes,
        inverse_lengths=decode_inverse_lengths(
            inverse_length_bytes=code_pixel_counts["inverse_length_byte"],
            metadata=metadata,
        ),
        pixel_counts=code_pixel_counts["pixel_count"].astype(dtype=np.int64),
    )


def get_slider_thresholds(
    similarities: np.ndarray, pixel_counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the threshold of each slider position and the share that it highlights.

    Args:
        similarities: Similarity of each combination's pixels to the query (float64
            array, combinations).
        pixel_counts: Number of pixels in each combination (int64 array, combinations).

    Returns:
        thresholds: Threshold of each slider position from position 0 up (float64 array,
            positions).
        highlighted_shares: Share of the area that each threshold highlights (float64
            array, positions).
    """
    # Count the pixels in SLIDER_STEPS equal bins from the least to the most similar
    # The edges of the bins are the slider's thresholds
    bin_pixels, thresholds = np.histogram(
        a=similarities, bins=SLIDER_STEPS, weights=pixel_counts
    )
    # Count the pixels at or above each bin's lower edge, adding up from the top bin
    highlighted_pixels: np.ndarray = np.cumsum(a=bin_pixels[::-1])[::-1]
    # Count the pixels at the largest similarity, which the last threshold highlights
    top_pixels: int = int(pixel_counts[similarities == thresholds[-1]].sum())
    return thresholds, np.append(
        arr=highlighted_pixels, values=top_pixels
    ) / pixel_counts.sum()


def get_combination_similarities(
    combinations: PixelCounts, stage1_scores: np.ndarray, stage2_scores: np.ndarray
) -> np.ndarray:
    """Return the similarity of each combination's pixels to the query.

    Args:
        combinations: The area's pixels counted per combination of codes and inverse
            length (PixelCounts).
        stage1_scores: Score of each stage-1 code (float64 array, K1).
        stage2_scores: Score of each stage-2 code (float64 array, K2).

    Returns:
        Similarity of each combination's pixels to the query (float64 array,
        combinations).
    """
    # Add the scores of the two codes and multiply by the inverse length
    return (
        stage1_scores[combinations.stage1_codes]
        + stage2_scores[combinations.stage2_codes]
    ) * combinations.inverse_lengths


def get_combination_code_weights(
    combinations: PixelCounts, stage1_count: int, stage2_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the weight of every code in pixels that are counted per combination.

    The weight of a code is the sum of the inverse lengths of all pixels that use this
    code, as in a selection.

    Args:
        combinations: Pixels counted per combination of codes and inverse length
            (PixelCounts).
        stage1_count: Number of stage-1 codes (K1).
        stage2_count: Number of stage-2 codes (K2).

    Returns:
        stage1_weights: Weight of each stage-1 code (float64 array, K1).
        stage2_weights: Weight of each stage-2 code (float64 array, K2).
    """
    # Weigh each combination by its inverse length times its number of pixels
    combination_weights: np.ndarray = (
        combinations.inverse_lengths * combinations.pixel_counts
    )
    # Sum the weights per code of each stage (K1 and K2)
    return (
        np.bincount(
            combinations.stage1_codes,
            weights=combination_weights,
            minlength=stage1_count,
        ),
        np.bincount(
            combinations.stage2_codes,
            weights=combination_weights,
            minlength=stage2_count,
        ),
    )


# CLASS MARKS
@dataclass(frozen=True)
class LabelledPixels:
    """The release's labelled pixels with their classes.

    Attributes:
        pixels: Codes and inverse length of each labelled pixel, with a count of 1 each
            (PixelCounts, one combination per pixel).
        class_ids: Class ID of each pixel in every label set, or NO_CLASS (int16 array,
            pixels × label sets).
    """

    pixels: PixelCounts
    class_ids: np.ndarray


def read_labelled_pixels(
    release: ObjectStore, metadata: ReleaseMetadata, label_set_count: int
) -> LabelledPixels:
    """Read the labelled pixels and their classes from the release.

    Args:
        release: Storage of the area's release folder (obstore ObjectStore).
        metadata: Metadata of the release (ReleaseMetadata).
        label_set_count: Number of label sets in the release's labels.

    Returns:
        The labelled pixels with their classes (LabelledPixels).

    Raises:
        ValueError: A file doesn't hold whole records, or the class file doesn't hold
            one class ID per pixel and label set.
    """
    records: np.ndarray = np.frombuffer(
        buffer=obstore.get(store=release, path=LABELLED_PIXELS_FILE).bytes(),
        dtype=LABELLED_PIXELS_DTYPE,
    )
    # Split each packed ID into its two codes
    stage1_codes, stage2_codes = split_code_ids(
        packed_ids=records["packed_id"], stage2_bits=metadata.stage2_bits
    )
    # Read the class IDs as one row per pixel
    # The reshape fails if the file doesn't hold one class ID per pixel and label set
    class_ids: np.ndarray = np.reshape(
        np.frombuffer(
            buffer=obstore.get(store=release, path=LABELLED_PIXEL_CLASSES_FILE).bytes(),
            dtype=LABELLED_PIXEL_CLASSES_DTYPE,
        ),
        shape=(len(records), label_set_count),
    )
    return LabelledPixels(
        pixels=PixelCounts(
            stage1_codes=stage1_codes,
            stage2_codes=stage2_codes,
            inverse_lengths=decode_inverse_lengths(
                inverse_length_bytes=records["inverse_length_byte"],
                metadata=metadata,
            ),
            pixel_counts=np.ones(shape=len(records), dtype=np.int64),
        ),
        class_ids=class_ids,
    )


def count_lit_pixels(similarities: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Count the pixels that each slider position lights.

    Args:
        similarities: Similarity of each pixel to the query (float64 array, pixels).
        thresholds: Threshold of each slider position (float64 array, positions).

    Returns:
        Number of pixels at or above each position's threshold (int64 array,
        positions).
    """
    # Sort the similarities, so each threshold finds the pixels below it in one search
    sorted_similarities: np.ndarray = np.sort(a=similarities)
    # Subtract the pixels below each threshold from all pixels
    return len(similarities) - np.searchsorted(
        a=sorted_similarities, v=thresholds, side="left"
    )


def find_class_marks(
    similarities: np.ndarray,
    class_ids: np.ndarray,
    class_count: int,
    thresholds: np.ndarray,
    selected_class_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the classes that a search finds clearly better than chance, and where.

    A selected class gets a mark however well the search finds it. A class without
    labelled pixels gets no mark.

    Args:
        similarities: Similarity of each labelled pixel to the query (float64 array,
            pixels).
        class_ids: Class ID of each labelled pixel in every label set, or NO_CLASS
            (int16 array, pixels × label sets).
        class_count: Number of classes in the release.
        thresholds: Threshold of each slider position (float64 array, positions).
        selected_class_ids: Class IDs of the classes that the selection holds (list of
            int).

    Returns:
        marked_class_ids: Class ID of each mark, from the lowest class ID up (int64
            array, marks).
        mark_positions: Slider position of each mark (int64 array, marks).
        mark_f1s: F1 of the class at its mark (float64 array, marks).
    """
    pixel_count: int = len(similarities)
    lit_pixels: np.ndarray = count_lit_pixels(
        similarities=similarities, thresholds=thresholds
    )
    marked_class_ids: list[int] = []
    mark_positions: list[int] = []
    mark_f1s: list[float] = []
    for class_id in range(class_count):
        # Find the class's labelled pixels in whichever label set the class belongs to
        is_class: np.ndarray = np.any(a=class_ids == class_id, axis=1)
        class_pixels: int = int(is_class.sum())
        if class_pixels == 0:
            continue
        # Count the class's pixels that each position lights
        lit_class_pixels: np.ndarray = count_lit_pixels(
            similarities=similarities[is_class], thresholds=thresholds
        )
        # Calculate the F1 at every position (2 TP / (lit pixels + class pixels)) and
        # take the best position (the lowest of several tied positions)
        f1: np.ndarray = 2 * lit_class_pixels / (lit_pixels + class_pixels)
        best: int = int(np.argmax(a=f1))
        # Calculate the chance gain at the best position, with the class pixels that
        # lighting as many pixels at random would light (lit pixels × class share)
        expected_class_pixels: float = lit_pixels[best] * class_pixels / pixel_count
        chance_gain: float = (
            2
            * (lit_class_pixels[best] - expected_class_pixels)
            / (lit_pixels[best] + class_pixels)
        )
        # Keep the classes that the search finds clearly better than chance, and the
        # selected classes
        if chance_gain >= CLASS_MARK_MIN_GAIN or class_id in selected_class_ids:
            marked_class_ids.append(class_id)
            mark_positions.append(best)
            mark_f1s.append(float(f1[best]))
    return (
        np.array(object=marked_class_ids, dtype=np.int64),
        np.array(object=mark_positions, dtype=np.int64),
        np.array(object=mark_f1s, dtype=np.float64),
    )
