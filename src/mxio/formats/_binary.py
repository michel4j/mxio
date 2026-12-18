from __future__ import annotations

import struct
from collections.abc import Mapping
from typing import BinaryIO

import numpy
from numpy.typing import NDArray

from mxio.types import XYPair

__all__ = [
    "unpack_specs",
    "decode_pixels",
]


def unpack_specs(
    stream: BinaryIO, specs: Mapping[str, str], endian: str
) -> dict[str, tuple]:
    """Sequentially unpack ``struct`` fields from ``stream`` using ``endian`` prefix."""
    return {
        key: struct.unpack(f"{endian}{fmt}", stream.read(struct.calcsize(f"{endian}{fmt}")))
        for key, fmt in specs.items()
    }


def decode_pixels(
    raw_data: bytes,
    size: XYPair,
    dtype: numpy.dtype,
    endian: str,
) -> NDArray:
    """Decode raw pixel bytes into a 2D ``(size.y, size.x)`` array, byte-swapping if big-endian."""
    data = numpy.frombuffer(raw_data, dtype=dtype).reshape(int(size.y), int(size.x))
    if endian == ">":
        data = data.byteswap()
    else:
        data = data.copy()
    return data
