"""Tests of the places of the classes in a cloud (api.cloud)."""

import numpy as np

from earth_similarity_explorer.api.cloud import get_class_positions
from earth_similarity_explorer.settings import EMBEDDING_BANDS
from earth_similarity_explorer.shared.cloud import PCA, CloudPositions


# TESTS
def test_a_class_lies_where_a_pixel_at_its_mean_would_lie() -> None:
    """A class lies at its mean along the axes over the radius, minus the centre."""
    # The bands A00, A01 and A02 as the axes, with a radius of 2 and a centre at 0.5
    # along the first axis
    pca: PCA = PCA(
        mean=np.zeros(shape=len(EMBEDDING_BANDS)),
        axes=np.eye(N=3, M=len(EMBEDDING_BANDS)),
        explained_variance=np.zeros(shape=3),
    )
    cloud: CloudPositions = CloudPositions(
        code_positions=np.zeros(shape=(0, 3)),
        centre=np.array(object=[0.5, 0, 0]),
        radius=2,
    )
    class_means: np.ndarray = np.zeros(shape=(1, len(EMBEDDING_BANDS)))
    class_means[0, :3] = 1

    class_positions: np.ndarray = get_class_positions(
        class_means=class_means, pca=pca, cloud_positions=cloud
    )

    # (1 / 2 − 0.5, 1 / 2, 1 / 2)
    np.testing.assert_allclose(actual=class_positions, desired=[[0, 0.5, 0.5]])
