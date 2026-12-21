"""Tests of reading the code tiles that the release stage writes (api.tiles)."""

from pathlib import Path

import numpy as np
from obstore.store import LocalStore

from earth_similarity_explorer.api.tiles import decode_code_tile, read_code_tiles
from earth_similarity_explorer.pipeline.stages.release import (
    encode_code_tile,
)
from earth_similarity_explorer.settings import CODE_TILES_DIR, NO_CODE_ID


# TESTS
def test_code_tile_decodes_to_every_id_and_byte_the_release_stage_wrote() -> None:
    """A code tile decodes to exactly the packed IDs and bytes it was written with."""
    # A 2 × 3 tile with IDs across all CODE_ID_BITS bits, the outside value and bytes
    # from 0 to 255
    packed_ids: np.ndarray = np.array(
        object=[[0, 1, 2**16 + 2**8 + 1], [2**24 - 2, 12_345_678, NO_CODE_ID]],
        dtype=np.uint32,
    )
    inverse_length_bytes: np.ndarray = np.array(
        object=[[0, 255, 128], [1, 0, 0]], dtype=np.uint8
    )

    decoded_ids, decoded_bytes = decode_code_tile(
        png=encode_code_tile(
            packed_ids=packed_ids, inverse_length_bytes=inverse_length_bytes
        )
    )

    np.testing.assert_array_equal(actual=decoded_ids, desired=packed_ids)
    np.testing.assert_array_equal(actual=decoded_bytes, desired=inverse_length_bytes)


def test_tiles_come_back_in_the_order_they_were_asked_for(tmp_path: Path) -> None:
    """Code tiles read side by side come back in the order of their positions."""
    # Three tiles at level 0, the tile in column c holding the packed ID c in every
    # pixel. Tile 2 is asked for first and holds 1000 × 1000 pixels with random inverse
    # length bytes, so its read finishes after those of the one-pixel tiles 0 and 1.
    level_dir: Path = tmp_path / CODE_TILES_DIR / "0"
    level_dir.mkdir(parents=True)
    for col, side in [(0, 1), (1, 1), (2, 1000)]:
        (level_dir / f"{col}_0.png").write_bytes(
            data=encode_code_tile(
                packed_ids=np.full(shape=(side, side), fill_value=col, dtype=np.uint32),
                inverse_length_bytes=np.random.default_rng(seed=0).integers(
                    low=0, high=256, size=(side, side), dtype=np.uint8
                ),
            )
        )
    tiles: list[tuple[int, int]] = [(2, 0), (0, 0), (1, 0)]

    read_tiles: list[tuple[np.ndarray, np.ndarray]] = read_code_tiles(
        release=LocalStore(prefix=tmp_path), level=0, tiles=tiles
    )

    assert [int(packed_ids[0, 0]) for packed_ids, _ in read_tiles] == [2, 0, 1]
