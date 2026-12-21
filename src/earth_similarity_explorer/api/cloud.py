"""Places of the classes in the 3D point cloud of a selection.

Terms:
    cloud class: A class as a cloud shows it. It has a share of the cloud's pixels,
        those whose most probable class it is, and lies where its mean falls.

Terms of the cloud are defined in shared.cloud and those of the class probabilities in
api.classes.
"""

import numpy as np

from earth_similarity_explorer.shared.cloud import PCA, CloudPositions


# CLASSES
def get_class_positions(
    class_means: np.ndarray, pca: PCA, cloud_positions: CloudPositions
) -> np.ndarray:
    """Place each class's mean in a cloud as the page places a pixel.

    Args:
        class_means: Mean of each class's unit approximations (float64 array,
            classes × 64).
        pca: The cloud's axes (PCA).
        cloud_positions: The cloud's radius and centre (CloudPositions).

    Returns:
        Place of each class in the cloud (float64 array, classes × 3).
    """
    # Measure each mean along the cloud axes, divide by the radius and subtract the
    # centre (classes × 3)
    return (class_means @ pca.axes.T) / cloud_positions.radius - cloud_positions.centre
