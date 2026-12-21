"""Internal binary unpacking and pixel decoding helpers shared by format plugins."""

from __future__ import annotations

import struct
from collections.abc import Mapping
from typing import Any, BinaryIO

import numpy
from numpy.typing import NDArray

from mxio.types import XYPair

__all__ = [
    "unpack_specs",
    "decode_pixels",
]


def unpack_specs(
    stream: BinaryIO, specs: Mapping[str, str], endian: str
) -> dict[str, tuple[Any, ...]]:
    """Sequentially unpack ``struct`` fields from ``stream`` using ``endian`` prefix.

    :param stream: Open binary stream positioned at the start of the packed structure.
    :param specs: Ordered mapping of field names to ``struct`` format strings.
    :param endian: Byte-order prefix (``"<"`` or ``">"``).
    :returns: Mapping of field names to unpacked value tuples.
    """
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
    """Decode raw pixel bytes into a 2D ``(size.y, size.x)`` array.

    Byte-swaps the decoded array when ``endian`` is ``">"``.

    :param raw_data: Raw pixel byte buffer.
    :param size: Detector dimensions as ``(x, y)`` pixels.
    :param dtype: NumPy pixel element data type.
    :param endian: Byte-order indicator (``"<"`` or ``">"``).
    :returns: Writable 2D pixel intensity array of shape ``(size.y, size.x)``.
    """
    data = numpy.frombuffer(raw_data, dtype=dtype).reshape(int(size.y), int(size.x))
    if endian == ">":
        data = data.byteswap()
    else:
        data = data.copy()
    return data
