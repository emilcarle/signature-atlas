"""Reading and decoding of the code tiles of a release.

A code tile is read as one PNG and decoded into each pixel's packed ID and inverse
length byte. The packed ID gives the pixel's two codes and the byte gives its inverse
length.

Terms of the release are defined in shared.release.
"""

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO

import numpy as np
import obstore
from obstore.store import ObjectStore
from PIL import Image

from earth_similarity_explorer.settings import (
    CODE_TILES_DIR,
    INVERSE_LENGTH_BYTE_MAX,
    TILE_READ_WORKERS,
)
from earth_similarity_explorer.shared.release import ReleaseMetadata


def read_code_tile(
    release: ObjectStore, level: int, col: int, row: int
) -> tuple[np.ndarray, np.ndarray]:
    """Read each pixel's packed ID and inverse length byte from one code tile.

    Args:
        release: Storage of the area's release folder (obstore ObjectStore).
        level: Pyramid level of the tile.
        col: Column of the tile counted from the code raster's west edge.
        row: Row of the tile counted from the code raster's north edge.

    Returns:
        packed_ids: Packed ID of each tile pixel as decode_code_tile returns it.
        inverse_length_bytes: Inverse length byte of each tile pixel as decode_code_tile
            returns it.
    """
    path: str = f"{CODE_TILES_DIR}/{level}/{col}_{row}.png"
    return decode_code_tile(png=bytes(obstore.get(store=release, path=path).bytes()))


def read_code_tiles(
    release: ObjectStore, level: int, tiles: Sequence[tuple[int, int]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Read each pixel's packed ID and inverse length byte from several code tiles.

    The tiles are read side by side, at most TILE_READ_WORKERS at a time.

    Args:
        release: Storage of the area's release folder (obstore ObjectStore).
        level: Pyramid level of the tiles.
        tiles: Column and row of each tile (list of (int, int) tuples).

    Returns:
        Packed IDs and inverse length bytes of each tile in the order of tiles, as
        read_code_tile returns them (list of tuples of two arrays).
    """
    # Start the read of every tile, then collect the tiles in the order they were asked
    # for, whichever read finishes first
    with ThreadPoolExecutor(max_workers=TILE_READ_WORKERS) as executor:
        reads: list[Future[tuple[np.ndarray, np.ndarray]]] = [
            executor.submit(
                read_code_tile, release=release, level=level, col=col, row=row
            )
            for col, row in tiles
        ]
        return [read.result() for read in reads]


def decode_code_tile(png: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode a code tile's PNG into each pixel's packed ID and inverse length byte.

    Args:
        png: The code tile as the bytes of an RGBA PNG.

    Returns:
        packed_ids: Packed ID of each tile pixel (uint32 array, rows × columns).
        inverse_length_bytes: Inverse length byte of each tile pixel (uint8 array, rows
            × columns).
    """
    # Read the RGBA pixels (height × width × 4). Pillow keeps the alpha byte apart from
    # the colour, so R, G and B come back exactly as written.
    rgba: np.ndarray = np.asarray(a=Image.open(fp=BytesIO(initial_bytes=png)))
    # Join R, G and B (high byte first) to the packed ID
    packed_ids: np.ndarray = (
        rgba[..., 0].astype(dtype=np.uint32) << 16
        | rgba[..., 1].astype(dtype=np.uint32) << 8
        | rgba[..., 2]
    )
    return packed_ids, rgba[..., 3]


def decode_inverse_lengths(
    inverse_length_bytes: np.ndarray, metadata: ReleaseMetadata
) -> np.ndarray:
    """Return the inverse length that each inverse length byte stands for.

    Args:
        inverse_length_bytes: Inverse length byte of each pixel (integer array of any
            shape).
        metadata: Metadata of the release with its range of inverse lengths
            (ReleaseMetadata).

    Returns:
        Inverse length of each pixel (float64 array, same shape as
        inverse_length_bytes).
    """
    # Map the bytes from 0 to INVERSE_LENGTH_BYTE_MAX linearly back onto the release's
    # range of inverse lengths
    byte_shares: np.ndarray = inverse_length_bytes / INVERSE_LENGTH_BYTE_MAX
    return metadata.inverse_length_min + byte_shares * (
        metadata.inverse_length_max - metadata.inverse_length_min
    )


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
