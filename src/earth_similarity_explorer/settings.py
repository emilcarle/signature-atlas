"""Fixed values of the project and the values read from .env.

The fixed values are module-level constants grouped by the code that uses them. The
secrets and machine-specific values are the fields of Settings and come from .env.
"""

import json
from pathlib import Path
from typing import Any

from numpy.typing import DTypeLike
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed values are plain constants instead of Settings fields, so they are readable
# without .env (e.g. in CI) and no environment variable can override them. A stage lists
# the constants its outputs depend on as DVC parameters, and DVC reads only values
# written out as plain numbers, strings, lists or dicts.


# PROJECT LAYOUT
# Paths are relative to the project root, where DVC runs every stage. Each stage writes
# one folder per area into its folder, e.g. data/samples/schlehdorf/
PARAMS_PATH: Path = Path("params.yaml")
AREAS_DIR: Path = Path("inputs/areas")
DATA_DIR: Path = Path("data")
# The export stage writes the int8 embeddings in tiles
EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
# The sampling stage writes the evaluation pixels and one sample pool per alpha
# (alpha_<alpha>.parquet)
SAMPLES_DIR: Path = DATA_DIR / "samples"
EVALUATION_PIXELS_FILE: str = "evaluation.parquet"
POOL_FILE_PREFIX: str = "alpha_"
# The training stage writes the table of all runs (a DVC plots file), every run's
# k-means error at every iteration of both stages, and every run's codebook named after
# the run
TRAINING_DIR: Path = DATA_DIR / "training"
RUNS_FILE: str = "runs.csv"
KMEANS_ERRORS_FILE: str = "kmeans_errors.csv"
RUN_CODEBOOKS_DIR: str = "codebooks"
# The assignment stage writes every pixel's two codes as a raster, the winning codebook
# as one table per stage whose row number is the code's ID, and the area statistics
CODEBOOK_DIR: Path = DATA_DIR / "codebook"
CODES_FILE: str = "codes.tif"
STAGE1_CODES_FILE: str = "stage1_codes.parquet"
STAGE2_CODES_FILE: str = "stage2_codes.parquet"
AREA_STATISTICS_FILE: str = "area_statistics.npz"
# The labels stage writes one row per class with its mean approximation, quality and
# probability curve, and the class of each evaluation pixel in each label set
LABELS_DIR: Path = DATA_DIR / "labels"
CLASSES_FILE: str = "classes.parquet"
EVALUATION_CLASSES_FILE: str = "evaluation_classes.parquet"
# The evaluation stage writes the winner's settings and scores (a DVC metrics file), the
# scores of both searches for every class and similarity, and the scores of the pixel
# and patch queries for every class and similarity
EVALUATION_DIR: Path = DATA_DIR / "evaluation"
METRICS_FILE: str = "metrics.json"
CLASS_SCORES_FILE: str = "class_scores.parquet"
QUERY_SCORES_FILE: str = "query_scores.parquet"
# The release stage writes the files that the API and the web page serve, in the layout
# a published release keeps, with the code tiles in a subfolder
RELEASE_DIR: Path = DATA_DIR / "release"
RELEASE_METADATA_FILE: str = "metadata.json"
CODEBOOK_BIN_FILE: str = "codebook.bin"
AREA_STATISTICS_BIN_FILE: str = "area_statistics.bin"
CODE_PIXEL_COUNTS_FILE: str = "code_pixel_counts.bin"
RELEASE_LABELS_FILE: str = "labels.json"
CLASS_MEANS_BIN_FILE: str = "class_means.bin"
LABELLED_PIXELS_FILE: str = "labelled_pixels.bin"
CODE_TILES_DIR: str = "codes"


# ALPHAEARTH EMBEDDINGS AND THEIR EXPORT
# The annual embeddings in Earth Engine and the years they cover. Raise
# LAST_EMBEDDING_YEAR by hand when Google publishes a new year on this page
# https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL
EMBEDDING_COLLECTION_ID: str = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
FIRST_EMBEDDING_YEAR: int = 2017
LAST_EMBEDDING_YEAR: int = 2024
# Pixel size of the embeddings in metres
EMBEDDING_PIXEL_SIZE_M: int = 10
# Names of the 64 embedding bands (A00 to A63), which are also the vector columns of the
# tables
EMBEDDING_BANDS: list[str] = [f"A{band:02d}" for band in range(64)]
# The export stores AlphaEarth's own integers q from −127 to 127 without loss, which
# AlphaEarth decodes as sign(q)·(q / 127.5)²
EXPORT_INT8_SCALE: float = 127.5
# Pixels outside the area get this value in the export, since int8 has no NaN
EXPORT_INT8_NODATA: int = -128
# Exported tiles are rewritten with ZSTD and a horizontal predictor, which keeps every
# value and makes them about half the size of Earth Engine's LZW files
EXPORT_GEOTIFF_OPTIONS: dict[str, str | int | bool] = {
    "compress": "zstd",
    "zstd_level": 9,
    "predictor": 2,
    "tiled": True,
    "blockxsize": 512,
    "blockysize": 512,
}
# Google Drive folder that Earth Engine exports to
DRIVE_EXPORT_FOLDER: str = "earth-similarity-explorer"
# The Drive REST API (v3) lists files at this URL and serves each file at URL/<id>
DRIVE_FILES_URL: str = "https://www.googleapis.com/drive/v3/files"


# CODEBOOK AND RELEASE FORMATS
# The code raster holds every pixel's two codes as two uint16 bands. Pixels outside the
# area hold the largest uint16 (2^16 − 1, written out for DVC)
CODES_NODATA: int = 65535
CODES_BANDS: tuple[str, str] = ("stage1_id", "stage2_id")
CODES_GEOTIFF_OPTIONS: dict[str, str | int | bool] = {
    "compress": "zstd",
    "zstd_level": 9,
    "tiled": True,
    "blockxsize": 512,
    "blockysize": 512,
}
# The release's codebook file holds the stage-1 means and then the stage-2 codes, each
# 64 float32 values in little-endian byte order (the order a browser's Float32Array
# reads)
CODEBOOK_DTYPE: str = "<f4"
# The release's area statistics file holds the area's mean and then its covariance row
# by row as little-endian float64, since the API inverts the covariance and only the API
# reads the file
AREA_STATISTICS_DTYPE: str = "<f8"
# The release's class means file holds each class's mean approximation as 64 float32
# values in little-endian byte order, one class after the other in class ID order
CLASS_MEANS_DTYPE: str = "<f4"
# The release's code pixel counts file holds one record of 9 bytes per combination of
# packed ID and inverse length byte, with the number of the area's pixels that have it
# (as a numpy dtype of named fields in lists, which DVC reads back unchanged)
CODE_PIXEL_COUNTS_DTYPE: DTypeLike = {
    "names": ["packed_id", "inverse_length_byte", "pixel_count"],
    "formats": ["<u4", "u1", "<u4"],
}
# The release's labelled pixels file holds one record per labelled pixel. A record
# starts with the pixel's packed ID and inverse length byte as a code tile holds them
# (as a numpy dtype of named fields in lists, which DVC reads back unchanged)
LABELLED_PIXELS_DTYPE: DTypeLike = {
    "names": ["packed_id", "inverse_length_byte"],
    "formats": ["<u4", "u1"],
}
# A labelled pixel's record ends with its class ID in every label set as little-endian
# int16, one per label set in the order of the labels file
LABELLED_PIXEL_CLASSES_DTYPE: str = "<i2"
# The release keeps this many evaluation pixels as labelled pixels, which place each
# class on the slider as well as all evaluation pixels do
LABELLED_PIXELS_COUNT: int = 50_000
# The release counts the area's pixels at the finest pyramid level whose tiles hold at
# most this many pixels, which keeps the counts' accuracy and the API's memory and
# startup time the same for areas of every size
CODE_PIXEL_COUNTS_MAX_TILE_PIXELS: int = 20_000_000
# Code tiles are square RGBA PNGs of this many pixels, named <col>_<row>.png after their
# place in the code raster
CODE_TILE_SIZE_PX: int = 500
# A code tile stores the inverse length of each pixel's approximation as one byte, from
# 0 for the release's smallest inverse length to this value for its largest
INVERSE_LENGTH_BYTE_MAX: int = 255


# PIPELINE
# Longest area name an area config may give, since the web page shows it
AREA_NAME_MAX_LENGTH: int = 100
# Seeds of the stages that draw at random, so a rerun gives the same outputs. Sampling
# draws the evaluation pixels, the pilot, the scan codes and the sample pools. Training
# trains k-means, evaluation draws the bootstrap resamples of the classes, and release
# draws the labelled pixels.
SAMPLING_SEED: int = 0
TRAINING_SEED: int = 0
EVALUATION_SEED: int = 0
RELEASE_SEED: int = 0
# Smallest rarity in the sample weight rarity^alpha, so a pixel identical to its scan
# code (rarity 0) can still be drawn
MIN_RARITY: float = 1e-4
# The assignment stage finds every pixel's stage-1 code through an HNSW graph over the
# codes, in which each code links to this many similar codes
HNSW_LINKS: int = 32
# Codes the graph keeps as candidates while it is built and while it searches. More
# candidates find the most similar code more often and take longer
HNSW_BUILD_CANDIDATES: int = 40
HNSW_SEARCH_CANDIDATES: int = 64
# A pixel tries this many of its most similar stage-1 codes, each with its best stage-2
# code, and keeps the pair whose approximation is most similar to it
STAGE1_CANDIDATES: int = 8
# The area statistics add up the approximations of this many code pairs at a time, which
# takes about 0.5 GB as float64
AREA_STATISTICS_CHUNK_PAIRS: int = 1_000_000
# A pixel that no class of a label set covers gets this class, which is also how pandas
# marks a code that a class list lacks
NO_CLASS: int = -1
# The labels stage keeps a class only if at least this many evaluation pixels belong to
# it, since fewer can't measure its quality or its probability curve
MIN_CLASS_EVALUATION_PIXELS: int = 100


# SEARCH API
# The API sends binary responses in little-endian byte order (the order a browser's
# typed arrays read), scores as 16-bit integers, and cloud positions and the slider's
# thresholds and shares as 32-bit floats. Cloud positions need 32 bits, since they carry
# no centre and a query's axis stretches them far beyond ±1.
SCORE_DTYPE: str = "<u2"
POSITION_DTYPE: str = "<f4"
SLIDER_DTYPE: str = "<f4"
# The API refuses a request body above this many bytes before reading it on
SELECTION_MAX_BODY_BYTES: int = 1_000_000
# The web page is served from this origin on GitHub Pages, so browsers let only this
# origin call the API from another origin (CORS)
SITE_ORIGIN: str = "https://emilcarle.github.io"
# A selection is read at the finest pyramid level where it holds at most this many
# pixels and reaches into at most this many tiles, so a large or scattered selection is
# read more coarsely instead of refused
SELECTION_MAX_PIXELS: int = 1_000_000
SELECTION_MAX_TILES: int = 30
# A selection whose mean lies closer than this to the area's mean has no direction, and
# the API refuses it. By chance alone the mean of SELECTION_MAX_PIXELS random pixels
# lies about 0.0007 from the area's mean
SIGNATURE_MIN_DIFFERENCE: float = 0.003
# The API reads at most this many code tiles side by side, since a tile in a bucket
# waits tens of milliseconds for its first byte
TILE_READ_WORKERS: int = 16
# A cloud's PCA and its cloud classes use at most this many of its pixels, drawn with a
# fixed seed so the same selection always gives the same cloud
CLOUD_SAMPLE_SIZE: int = 50_000
CLOUD_SAMPLE_SEED: int = 0
# Fewest code pairs a selection needs for a cloud, since a PCA of few vectors is
# degenerate or unstable
CLOUD_MIN_PAIRS: int = 20
# A cloud is scaled so that this percentile of the selected pixels' coordinates lies
# within ±1, so a few outliers don't squeeze the rest of the cloud together
CLOUD_RADIUS_PERCENTILE: float = 99.9
# A class gets a mark on the slider when the search's best F1 for the class beats the F1
# of lighting as many labelled pixels at random by at least this much. Lighting at
# random already gives a large class a high F1.
CLASS_MARK_MIN_GAIN: float = 0.25
# An answer to a GET whose URL names the release never changes, since a published
# release never changes. Browsers and CloudFront may keep it for a year without asking
# again.
IMMUTABLE_CACHE_CONTROL: str = "public, max-age=31536000, immutable"


# VALUES SHARED WITH THE WEB PAGE
# They live in shared_settings.json, which web/src/settings.ts imports too, so the API
# and the page always hold the same values. A stage that depends on one lists it as a
# DVC parameter of that file.
SHARED_SETTINGS: dict[str, Any] = json.loads(
    s=(Path(__file__).parent / "shared_settings.json").read_text(encoding="utf-8")
)
# Code tiles pack a pixel's stage-1 and stage-2 code into one ID of this many bits (R,
# G, B), split between the two stages by the codebook. The largest ID marks pixels
# outside the area.
CODE_ID_BITS: int = SHARED_SETTINGS["CODE_ID_BITS"]
NO_CODE_ID: int = 2**CODE_ID_BITS - 1
# The API sends each score as a level from 0 (minus the stage's score bound) to this
# value (plus the bound)
SCORE_LEVEL_MAX: int = SHARED_SETTINGS["SCORE_LEVEL_MAX"]
# A selection holds at most this many polygons and vertices in all its rings, so a
# request can't make the API mask with huge geometries. The page enforces them while
# drawing.
SELECTION_MAX_POLYGONS: int = SHARED_SETTINGS["SELECTION_MAX_POLYGONS"]
SELECTION_MAX_VERTICES: int = SHARED_SETTINGS["SELECTION_MAX_VERTICES"]
# A selection holds at most this many clicked cells, so merging them stays within a few
# tenths of a second. It holds at most this many similar parts and class parts, which
# keeps the selection panel short. Each similar part is also a search over the area's
# code pixel counts.
SELECTION_MAX_CELLS: int = SHARED_SETTINGS["SELECTION_MAX_CELLS"]
SELECTION_MAX_SIMILAR: int = SHARED_SETTINGS["SELECTION_MAX_SIMILAR"]
SELECTION_MAX_CLASSES: int = SHARED_SETTINGS["SELECTION_MAX_CLASSES"]
# The slider's positions run in this many equal steps of similarity from the area's
# least similar pixel to its most similar pixel. The API sends one threshold per
# position and the page picks them by position.
SLIDER_STEPS: int = SHARED_SETTINGS["SLIDER_STEPS"]
# Response headers that name the pyramid level a selection was read at, the pixels and
# part weight of each part of a selection (JSON), the alpha of its signature, the class
# marks of a search, the query of a search, the score scale and signature of a class's
# own search, the share of a selection's variance along each of its cloud's
# three axes, the cloud's centre along them, and the page's similarity per unit along a
# query's axis (lists separated by commas).
SELECTION_LEVEL_HEADER: str = SHARED_SETTINGS["SELECTION_LEVEL_HEADER"]
SELECTION_PARTS_HEADER: str = SHARED_SETTINGS["SELECTION_PARTS_HEADER"]
SELECTION_ALPHA_HEADER: str = SHARED_SETTINGS["SELECTION_ALPHA_HEADER"]
SLIDER_MARKS_HEADER: str = SHARED_SETTINGS["SLIDER_MARKS_HEADER"]
QUERY_HEADER: str = SHARED_SETTINGS["QUERY_HEADER"]
CLASS_SCALE_HEADER: str = SHARED_SETTINGS["CLASS_SCALE_HEADER"]
CLASS_SIGNATURE_HEADER: str = SHARED_SETTINGS["CLASS_SIGNATURE_HEADER"]
CLOUD_EXPLAINED_VARIANCE_HEADER: str = SHARED_SETTINGS[
    "CLOUD_EXPLAINED_VARIANCE_HEADER"
]
CLOUD_CENTRE_HEADER: str = SHARED_SETTINGS["CLOUD_CENTRE_HEADER"]
CLOUD_SIMILARITY_UNIT_HEADER: str = SHARED_SETTINGS["CLOUD_SIMILARITY_UNIT_HEADER"]
# Request header in which the page sends the SHA-256 of a request body. CloudFront signs
# its requests to the function, and the signature covers the body only through this
# header.
BODY_HASH_HEADER: str = SHARED_SETTINGS["BODY_HASH_HEADER"]
# Release of each area that the API serves and the page shows (dict from area ID to
# release name). A published release never changes, so a new release gets a new name
# and the pin moves to it.
PINNED_RELEASES: dict[str, str] = SHARED_SETTINGS["PINNED_RELEASES"]


# ENVIRONMENT VALUES (secrets and machine-specific values)
class Settings(BaseSettings):
    """Secrets and machine-specific values read from the keys that .env.example lists.

    Field names match the keys of .env case-insensitively.

    Attributes:
        ee_project: ID of the Google Cloud project that is linked to Earth Engine.
        training_workers: Number of training runs of the sweep that run side by side in
            their own processes.
    """

    # Ignoring extra keys during development
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    ee_project: str
    training_workers: int = 3


class ApiSettings(BaseSettings):
    """Machine-specific values that the search API reads from .env.

    Field names match the keys of .env case-insensitively. An empty key counts as unset.
    The pipeline's keys are in Settings.

    Attributes:
        release_url: Address of an area's release folder, with {area} in place of the
            area ID and {release} in place of the pinned release name. It is a file://
            URL for a local folder or an s3:// URL for a bucket. It may leave out
            {release}.
    """

    # Ignoring extra keys during development
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", frozen=True, env_ignore_empty=True
    )

    # The release stage's output of each area, which has no release name yet
    release_url: str = f"{RELEASE_DIR.resolve().as_uri()}/{{area}}"
