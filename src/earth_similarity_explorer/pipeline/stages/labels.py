"""The labels stage that turns an area's label sets into classes that a search can find.

The stage reads every pixel's codes from the code raster, tile by tile, and the pixel's
class in each label set. It averages the approximations of each class's pixels, without
the evaluation pixels, into the class's mean. The signature of that mean ranks the
evaluation pixels, which measures the class's quality and fits its probability curve.
Classes with fewer than MIN_CLASS_EVALUATION_PIXELS evaluation pixels are left out.

Terms:
    class ID: A class's row in the area's class table. The rows run through the label
        sets in the order of the area config, and through each label set's classes in
        the order of its YAML file. Arrays with one row per class are in class ID order.
    class quality: The best F1 of the search by the class's signature over the
        evaluation pixels, with the precision, recall and threshold where it is reached.

Terms of the label sets are defined in pipeline.label_sets, those of the scoring in
pipeline.scoring, those of the pixels in pipeline.embeddings, those of the codebook in
pipeline.codebook and those of the signature in shared.release.

Run from the project root with
    uv run python -m earth_similarity_explorer.pipeline.stages.labels <area id>
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from earth_similarity_explorer.pipeline.config import load_area_from_command_line
from earth_similarity_explorer.pipeline.embeddings import (
    get_inside_mask,
    get_pixel_offsets,
    get_tile_window,
    list_tile_dirs,
    read_tile,
)
from earth_similarity_explorer.pipeline.label_sets import (
    LabelSet,
    load_label_set,
    read_window_classes,
)
from earth_similarity_explorer.pipeline.params import Params, load_params
from earth_similarity_explorer.pipeline.scoring import (
    fit_probability_curve,
    get_class_quality,
)
from earth_similarity_explorer.settings import (
    AREA_STATISTICS_FILE,
    CLASSES_FILE,
    CODEBOOK_DIR,
    CODES_FILE,
    EMBEDDING_BANDS,
    EVALUATION_CLASSES_FILE,
    EVALUATION_PIXELS_FILE,
    LABELS_DIR,
    MIN_CLASS_EVALUATION_PIXELS,
    NO_CLASS,
    SAMPLES_DIR,
    STAGE1_CODES_FILE,
    STAGE2_CODES_FILE,
)
from earth_similarity_explorer.shared.release import get_signature, get_signature_matrix


# CLASS SUMS
def get_class_sums(
    approximations: np.ndarray, class_indices: np.ndarray, class_count: int
) -> np.ndarray:
    """Add up the approximations of each class's pixels.

    Args:
        approximations: Approximation of each pixel (float32 array, pixels × 64).
        class_indices: Class index of each pixel in one label set (int16 array, pixels).
        class_count: Number of classes in the label set.

    Returns:
        Sum of the approximations of each class's pixels (float64 array, classes × 64).
    """
    # Leave out the pixels that no class covers
    has_class: np.ndarray = class_indices != NO_CLASS
    classified: np.ndarray = approximations[has_class]
    # Add up each band's values per class in float64 (classes × 64)
    return np.stack(
        arrays=[
            np.bincount(
                class_indices[has_class],
                weights=classified[:, band],
                minlength=class_count,
            )
            for band in range(classified.shape[1])
        ],
        axis=1,
    )


# LABELS STAGE
def main() -> None:
    """Find the classes of the area named on the command line.

    The stage writes two tables (Parquet) to the area's labels folder. The class table
    has one row per class and the columns label_set, code and name (str), pixels and
    evaluation_pixels (int64), best_f1, precision, recall and threshold (float64),
    curve_scores and curve_probabilities (lists of float64), and A00 to A63 (float64
    values of the class's mean approximation). The evaluation classes table has one row
    per evaluation pixel with its pixel_id (int64), its stage1_code and stage2_code
    (uint16) and one column per label set that holds the pixel's class ID or NO_CLASS
    (int16).
    """
    # Read the area config from the command line, and the area's parameters
    config, _ = load_area_from_command_line(
        parser=argparse.ArgumentParser(description="Find one area's label classes.")
    )
    area_id: str = config.id
    params: Params = load_params(overrides=config.overrides)
    codebook_dir: Path = CODEBOOK_DIR / area_id
    out_dir: Path = LABELS_DIR / area_id
    out_dir.mkdir(parents=True, exist_ok=True)
    start: float = time.perf_counter()

    # Read the area's label sets, named by their YAML file
    label_sets: dict[str, tuple[Path, LabelSet]] = {
        path.stem: (path, load_label_set(path=path)) for path in config.labels
    }
    # Read the winning codebook, the stage-1 means and the stage-2 codes in ID order
    # (K × 64)
    stage1_means: np.ndarray = pd.read_parquet(
        path=codebook_dir / STAGE1_CODES_FILE, columns=EMBEDDING_BANDS
    ).to_numpy()
    stage2_codes: np.ndarray = pd.read_parquet(
        path=codebook_dir / STAGE2_CODES_FILE, columns=EMBEDDING_BANDS
    ).to_numpy()
    # Read the IDs of the evaluation pixels, sorted so the pixels of each tile form one
    # run
    evaluation_ids: np.ndarray = np.sort(
        a=pd.read_parquet(
            path=SAMPLES_DIR / area_id / EVALUATION_PIXELS_FILE, columns=["pixel_id"]
        )["pixel_id"].to_numpy()
    )

    # Prepare the running sums per label set. They hold the sum of each class's
    # approximations and the count of its pixels, both without the evaluation pixels,
    # and the count of its pixels in the whole area
    class_sums: dict[str, np.ndarray] = {
        name: np.zeros(shape=(len(label_set.classes), len(EMBEDDING_BANDS)))
        for name, (_, label_set) in label_sets.items()
    }
    training_pixels: dict[str, np.ndarray] = {
        name: np.zeros(shape=len(label_set.classes), dtype=np.int64)
        for name, (_, label_set) in label_sets.items()
    }
    area_pixels: dict[str, np.ndarray] = {
        name: np.zeros(shape=len(label_set.classes), dtype=np.int64)
        for name, (_, label_set) in label_sets.items()
    }
    # Collect the evaluation pixels' codes, approximations and class index in each label
    # set, in pixel ID order
    evaluation_codes: list[np.ndarray] = []
    evaluation_approximations: list[np.ndarray] = []
    evaluation_indices: dict[str, list[np.ndarray]] = {name: [] for name in label_sets}

    tile_dirs: list[Path] = list_tile_dirs(area_id=area_id)
    offsets: np.ndarray = get_pixel_offsets(tile_dirs=tile_dirs)
    with rasterio.open(fp=codebook_dir / CODES_FILE) as source:
        for tile, tile_dir in enumerate(tile_dirs):
            # Read the first band alone, which is enough to find the pixels inside
            stored, tile_transform = read_tile(tile_dir=tile_dir, indexes=[1])
            inside: np.ndarray = get_inside_mask(stored=stored)
            # Read the codes of the tile's pixels inside the area from the code raster,
            # in pixel ID order (2 × pixels)
            window: Window = get_tile_window(
                area_transform=source.transform,
                tile_transform=tile_transform,
                tile_shape=inside.shape,
            )
            tile_codes: np.ndarray = source.read(window=window)[:, inside]
            # Add each pixel's stage-2 code to its stage-1 mean and scale the sum to
            # unit length (float32, pixels × 64)
            approximations: np.ndarray = (
                stage1_means[tile_codes[0]] + stage2_codes[tile_codes[1]]
            )
            approximations /= np.linalg.norm(x=approximations, axis=1, keepdims=True)
            # Mark the tile's evaluation pixels, found by subtracting the tile's first
            # pixel ID
            first, stop = np.searchsorted(
                a=evaluation_ids, v=[offsets[tile], offsets[tile + 1]]
            )
            is_evaluation: np.ndarray = np.zeros(shape=len(approximations), dtype=bool)
            is_evaluation[evaluation_ids[first:stop] - offsets[tile]] = True
            evaluation_codes.append(tile_codes[:, is_evaluation])
            evaluation_approximations.append(approximations[is_evaluation])

            for name, (path, label_set) in label_sets.items():
                # Find each pixel's class index in the label set
                class_indices: np.ndarray = read_window_classes(
                    path=path,
                    label_set=label_set,
                    crs=source.crs.to_string(),
                    transform=source.window_transform(window=window),
                    shape=inside.shape,
                )[inside]
                class_count: int = len(label_set.classes)
                # Add the pixels outside the evaluation pixels to the class sums
                training_indices: np.ndarray = class_indices[~is_evaluation]
                class_sums[name] += get_class_sums(
                    approximations=approximations[~is_evaluation],
                    class_indices=training_indices,
                    class_count=class_count,
                )
                training_pixels[name] += np.bincount(
                    training_indices[training_indices != NO_CLASS],
                    minlength=class_count,
                )
                area_pixels[name] += np.bincount(
                    class_indices[class_indices != NO_CLASS], minlength=class_count
                )
                evaluation_indices[name].append(class_indices[is_evaluation])
    print(
        f"Read {len(tile_dirs)} tiles in {time.perf_counter() - start:.0f} s",
        flush=True,
    )

    # Build the class table from every class with enough evaluation pixels, and the
    # evaluation pixels' codes and class IDs in each label set
    class_rows: list[dict[str, object]] = []
    class_means: list[np.ndarray] = []
    # Join the evaluation pixels' codes of all tiles (2 × evaluation pixels)
    codes_of_evaluation: np.ndarray = np.concatenate(evaluation_codes, axis=1)
    evaluation_classes: pd.DataFrame = pd.DataFrame(
        data={
            "pixel_id": evaluation_ids,
            "stage1_code": codes_of_evaluation[0],
            "stage2_code": codes_of_evaluation[1],
        }
    )
    for name, (_, label_set) in label_sets.items():
        indices: np.ndarray = np.concatenate(evaluation_indices[name])
        evaluation_pixels: np.ndarray = np.bincount(
            indices[indices != NO_CLASS], minlength=len(label_set.classes)
        )
        is_kept: np.ndarray = evaluation_pixels >= MIN_CLASS_EVALUATION_PIXELS
        # Give the kept classes the next class IDs, and the others NO_CLASS
        class_ids: np.ndarray = np.full(
            shape=len(label_set.classes), fill_value=NO_CLASS
        )
        class_ids[is_kept] = len(class_rows) + np.arange(is_kept.sum())
        evaluation_classes[name] = np.where(
            indices != NO_CLASS, class_ids[indices], NO_CLASS
        ).astype(np.int16)
        for index in np.flatnonzero(is_kept):
            label_class = label_set.classes[index]
            class_rows.append(
                {
                    "label_set": name,
                    "code": str(label_class.code),
                    "name": label_class.name,
                    "pixels": int(area_pixels[name][index]),
                    "evaluation_pixels": int(evaluation_pixels[index]),
                }
            )
            # Divide the class's sum by its pixels outside the evaluation pixels
            class_means.append(class_sums[name][index] / training_pixels[name][index])
    means: np.ndarray = np.array(object=class_means)

    # Find each class's signature, as the API finds that of a selection
    with np.load(file=codebook_dir / AREA_STATISTICS_FILE) as area_statistics:
        signatures: np.ndarray = get_signature(
            selection_mean=means,
            area_mean=area_statistics["area_mean"],
            signature_matrix=get_signature_matrix(
                covariance=area_statistics["covariance"],
                alpha=params.signature.class_alpha,
            ),
        )
    # Rank the evaluation pixels by each class's signature for the class's quality and
    # probability curve
    classes: pd.DataFrame = pd.DataFrame(data=class_rows)
    approximations_of_evaluation: np.ndarray = np.concatenate(evaluation_approximations)
    quality_rows: list[dict[str, object]] = []
    for class_id, name in enumerate(iterable=classes["label_set"]):
        scores: np.ndarray = approximations_of_evaluation @ signatures[class_id]
        is_class: np.ndarray = evaluation_classes[name].to_numpy() == class_id
        best_f1, precision, recall, threshold = get_class_quality(
            scores=scores, is_class=is_class
        )
        curve_scores, curve_probabilities = fit_probability_curve(
            scores=scores, is_class=is_class
        )
        quality_rows.append(
            {
                "best_f1": best_f1,
                "precision": precision,
                "recall": recall,
                "threshold": threshold,
                "curve_scores": curve_scores.tolist(),
                "curve_probabilities": curve_probabilities.tolist(),
            }
        )
        print(
            f"{name} {classes['name'].iloc[class_id]}: best F1 {best_f1:.2f} from "
            f"{classes['evaluation_pixels'].iloc[class_id]} evaluation pixels, "
            f"{len(curve_scores)} curve points",
            flush=True,
        )
    # Add the quality, the curve and the mean approximation (one column per band) to
    # each class's row
    classes = pd.concat(
        objs=[
            classes,
            pd.DataFrame(data=quality_rows),
            pd.DataFrame(data=means, columns=EMBEDDING_BANDS),
        ],
        axis=1,
    )

    # Write the class table without pandas' index, because the row number is the ID
    classes.to_parquet(path=out_dir / CLASSES_FILE, index=False)
    evaluation_classes.to_parquet(path=out_dir / EVALUATION_CLASSES_FILE, index=False)
    print(
        f"Wrote {len(class_rows)} classes to {out_dir} in "
        f"{time.perf_counter() - start:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
