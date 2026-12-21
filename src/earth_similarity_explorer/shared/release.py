"""Release file formats and the signature, which both the pipeline and the API use.

A release holds the files that the search API and the web page serve for one area. These
are the metadata and the labels as JSON files, the codebook, the area statistics, the
code pixel counts, the labelled pixels, the class scores and the area cloud as binary
files and the code tiles as PNG files.

Every search ranks the area's pixels by a signature. get_signature_matrix turns the
area's covariance into the signature matrix once per area. get_signature then finds the
signature of each selection.

Terms:
    code raster: Raster of the area's pixels in its UTM zone. Every pixel of the raster
        holds its stage-1 code and its stage-2 code.
    packed ID: A pixel's two codes joined into one integer of CODE_ID_BITS bits. The
        stage-2 code fills the lowest stage2_bits bits and the stage-1 code fills the
        bits above them. Pixels outside the area hold NO_CODE_ID.
    inverse length: 1 over the length of a pixel's stage-1 mean plus its stage-2 code.
        Multiplying this sum by the inverse length gives the pixel's approximation.
    inverse length byte: A pixel's inverse length stored as one byte. The lowest byte
        stands for the release's smallest inverse length and INVERSE_LENGTH_BYTE_MAX
        for its largest.
    code tile: Square RGBA PNG that covers a block of the code raster. R, G and B hold
        each pixel's packed ID with the high byte first, and A holds its inverse length
        byte. The release stores each tile in CODE_TILES_DIR as
        <level>/<column>_<row>.png.
    area cloud: Cloud of the area's pixels in the code pixel counts, without a query.
        The release stores the cloud position of every stage-1 code and then of every
        stage-2 code in AREA_CLOUD_FILE (three POSITION_DTYPE values x, y and z per
        code).
    class scores: Score level of every stage-1 code and then of every stage-2 code in a
        class's own search, which ranks the area's pixels by the class's signature. The
        release stores each class's scores in CLASS_SCORES_DIR as <class ID>.bin.
    pyramid level: Resolution of the code tiles. Level 0 has the code raster's full
        resolution and each higher level is half as fine as the level below. At level
        L one tile pixel stands for a block of 2^L × 2^L pixels of the code raster.
    score bound: Length of a stage's longest code, where a stage-1 code counts by its
        mean. No search can score a code of that stage beyond plus or minus the bound.
    area statistics: Mean and covariance of the approximations of all the area's
        pixels.
    signature: Unit vector that ranks the area's pixels for a selection. A pixel's
        score is the dot product of its approximation and the signature. The signature
        points where the selection's mean differs from the area's mean. Each direction
        counts more the less the area varies along it.
    signature matrix: Inverse of the area's covariance after alpha times the mean
        variance of the bands is added to the variance of every band.
    code pixel counts: Number of the area's pixels that have each combination of packed
        ID and inverse length byte. The pixels are those of the code tiles at one
        pyramid level.
    labelled pixels: Evaluation pixels drawn at random that the release keeps with
        their class in every label set. Each labelled pixel holds its packed ID and its
        inverse length byte as a code tile holds them.
    class key: A class's label set id and its code joined by a colon. The API and the
        web page name a class by its key.

Terms of the codebook are defined in pipeline.codebook, those of the scores in
shared.search, those of the cloud in shared.cloud, those of the label sets in
pipeline.label_sets and those of the classes in pipeline.stages.labels.
"""

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)

from earth_similarity_explorer.settings import (
    EMBEDDING_BANDS,
    LABELLED_PIXEL_CLASSES_DTYPE,
    LABELLED_PIXELS_DTYPE,
)


class ReleaseMetadata(BaseModel):
    """Metadata of an area's release as its metadata file holds it.

    Attributes:
        epsg: EPSG code of the area's UTM zone.
        west: West edge of the code raster in UTM metres.
        north: North edge of the code raster in UTM metres.
        pixel_size_m: Side of a code raster pixel in metres.
        width: Width of the code raster in pixels.
        height: Height of the code raster in pixels.
        stage1_codes: Number of stage-1 codes (K1).
        stage2_codes: Number of stage-2 codes (K2).
        stage2_bits: Number of lowest bits of a packed ID that hold the stage-2 code.
        tile_size_px: Side of a code tile in pixels.
        tiles: Code tiles that hold pixels of the area, as one list per pyramid level
            from level 0 up (list of lists of (column, row) pairs). Columns and rows
            count from the code raster's top-left corner.
        inverse_length_min: Inverse length that the lowest inverse length byte stands
            for.
        inverse_length_max: Inverse length that the highest inverse length byte stands
            for.
        stage1_score_bound: Score bound of the stage-1 codes.
        stage2_score_bound: Score bound of the stage-2 codes.
        class_signature_alpha: Alpha of the signature matrix of a selection without
            ground pixels, such as a class.
        ground_signature_alpha: Alpha of the signature matrix of a selection of ground
            pixels only.
        code_pixel_counts_level: Pyramid level whose code tiles the code pixel counts
            come from.
        size_bytes: Total size in bytes of the release's files except the metadata file.
        cloud_centre: Centre of the area cloud along each cloud axis, divided by the
            cloud radius (list of 3 floats).
    """

    # Rejecting unknown fields, so a typo in a field name fails instead of being dropped
    model_config = ConfigDict(frozen=True, extra="forbid")

    epsg: PositiveInt
    west: float
    north: float
    pixel_size_m: PositiveFloat
    width: PositiveInt
    height: PositiveInt
    stage1_codes: PositiveInt
    stage2_codes: PositiveInt
    stage2_bits: PositiveInt
    tile_size_px: PositiveInt
    tiles: list[list[tuple[NonNegativeInt, NonNegativeInt]]]
    inverse_length_min: PositiveFloat
    inverse_length_max: PositiveFloat
    stage1_score_bound: PositiveFloat
    stage2_score_bound: PositiveFloat
    class_signature_alpha: PositiveFloat
    ground_signature_alpha: PositiveFloat
    code_pixel_counts_level: NonNegativeInt
    size_bytes: PositiveInt
    # One value per cloud axis
    cloud_centre: list[float] = Field(min_length=3, max_length=3)


class ReleaseLabelSet(BaseModel):
    """A label set as the release's labels file describes it.

    Attributes:
        id: The label set's id.
        name: Short name that the web page shows beside the label set's classes.
        source: Title of the map.
        producer: Who made the map.
        url: Web page of the map.
        license: License of the map.
        attribution: Text that the license asks every user of the map to show.
        changes: What was changed in the map when the label set was prepared.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    source: str
    producer: str
    url: str
    license: str
    attribution: str
    changes: str


class ReleaseClass(BaseModel):
    """A class as the release's labels file describes it.

    Attributes:
        key: The class's key.
        label_set: Id of the class's label set.
        name: The class's English name.
        pixels: Number of the area's pixels that the label set's map labels as the
            class.
        best_f1: Best F1 of the search by the class's signature over the evaluation
            pixels.
        threshold: Score at which the search reaches its best F1.
        score_min: Lowest score of the class's search over the area's pixels in the
            code pixel counts.
        score_max: Highest score of the class's search over the same pixels.
        curve_scores: Scores where the class's probability curve changes its slope,
            lowest first (list of float).
        curve_probabilities: Probability that a pixel belongs to the class at each of
            these scores (list of float).
        mean: Mean of the class's unit approximations (list of 64 floats).
        signature: The class's signature (list of 64 floats).
        score_scale: Score scale of the class's own search.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    label_set: str
    name: str
    pixels: PositiveInt
    best_f1: NonNegativeFloat
    threshold: float
    score_min: float
    score_max: float
    curve_scores: list[float]
    curve_probabilities: list[float]
    mean: list[float] = Field(
        min_length=len(EMBEDDING_BANDS), max_length=len(EMBEDDING_BANDS)
    )
    signature: list[float] = Field(
        min_length=len(EMBEDDING_BANDS), max_length=len(EMBEDDING_BANDS)
    )
    score_scale: PositiveFloat


class ReleaseLabels(BaseModel):
    """The label sets and classes of an area's release as its labels file holds them.

    The classes are in class ID order.

    Attributes:
        label_sets: The area's label sets in the order of the area config (list of
            ReleaseLabelSet).
        classes: The area's classes (list of ReleaseClass).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    label_sets: list[ReleaseLabelSet]
    classes: list[ReleaseClass]


# PACKED IDS
def split_code_ids(
    packed_ids: np.ndarray, stage2_bits: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split each packed ID into its stage-1 code and its stage-2 code.

    Args:
        packed_ids: Packed ID of each pixel (uint32 array of any shape).
        stage2_bits: Number of lowest bits that hold the stage-2 code.

    Returns:
        stage1_codes: Stage-1 code of each pixel (uint32 array, same shape as
            packed_ids).
        stage2_codes: Stage-2 code of each pixel (uint32 array, same shape as
            packed_ids).
    """
    return packed_ids >> stage2_bits, packed_ids & (2**stage2_bits - 1)


# LABELLED PIXELS
def get_labelled_pixels_dtype(label_set_count: int) -> np.dtype:
    """Get the record that the labelled pixels file holds for each labelled pixel.

    A record holds the pixel's packed ID and inverse length byte, then its class ID in
    every label set under the field class_ids.

    Args:
        label_set_count: Number of label sets in the release's labels.

    Returns:
        The record of one labelled pixel (numpy structured dtype).
    """
    # Append one class ID per label set to the fields of LABELLED_PIXELS_DTYPE
    return np.dtype(
        [
            *np.dtype(LABELLED_PIXELS_DTYPE).descr,
            ("class_ids", LABELLED_PIXEL_CLASSES_DTYPE, (label_set_count,)),
        ]
    )


# SIGNATURE
def get_signature_matrix(covariance: np.ndarray, alpha: float) -> np.ndarray:
    """Get the area's signature matrix from its covariance.

    Args:
        covariance: Covariance of the area's approximations (float64 array, 64 × 64).
        alpha: Share of the mean variance of the bands that is added to every band's
            variance (at least 0).

    Returns:
        The signature matrix (float64 array, 64 × 64).
    """
    # Calculate the mean variance of the bands (64), which sets the scale of alpha
    mean_variance: float = float(np.trace(a=covariance)) / len(covariance)
    # Add alpha times the mean variance to every band's variance
    # The added variance keeps directions in which the area barely varies from
    # getting a huge weight
    regularized_covariance: np.ndarray = covariance + alpha * mean_variance * np.eye(
        N=len(covariance)
    )
    # Invert the regularized covariance (64 × 64)
    return np.linalg.inv(regularized_covariance)


def get_signature(
    selection_mean: np.ndarray, area_mean: np.ndarray, signature_matrix: np.ndarray
) -> np.ndarray:
    """Get the signature of a selection, or the signatures of several selections.

    Args:
        selection_mean: Mean of the selection's approximations (float64 array, 64), or
            one mean per selection (float64 array, selections × 64).
        area_mean: Mean of the area's approximations (float64 array, 64).
        signature_matrix: The area's signature matrix (float64 array, 64 × 64).

    Returns:
        The selection's signature (float64 array, 64), or one signature per selection
        (float64 array, selections × 64).
    """
    # Weigh the difference between the selection's mean and the area's mean by the
    # signature matrix
    # The matrix is symmetric, so multiplying from the right serves one selection and
    # many selections alike
    signature: np.ndarray = (selection_mean - area_mean) @ signature_matrix
    # Scale each signature to unit length
    return signature / np.linalg.norm(x=signature, axis=-1, keepdims=True)
