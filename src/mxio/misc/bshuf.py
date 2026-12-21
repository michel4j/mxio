"""ctypes wrapper around ``hdf5plugin``'s Bitshuffle-LZ4 shared library."""

from __future__ import annotations

import os
from ctypes import byref, c_int64, c_size_t, c_void_p, cdll, create_string_buffer

import hdf5plugin
import numpy
from numpy.typing import NDArray

# Load BitShuffle library
#  * Worker routines return an int64_t which is the number of bytes processed
#  * if positive or an error code if negative.
#  *
#  * Error codes:
#  *      -1    : Failed to allocate memory.
#  *      -11   : Missing SSE.
#  *      -12   : Missing AVX.
#  *      -80   : Input size not a multiple of 8.
#  *      -81   : block_size not multiple of 8.
#  *      -91   : Decompression error, wrong number of bytes processed.
#  *      -1YYY : Error internal to compression routine with error code -YYY.
#
bshuflib = cdll.LoadLibrary(os.path.join(hdf5plugin.PLUGINS_PATH, "libh5bshuf.so"))


# bshuf_compress_lz4
# -------------------------
# int64_t bshuf_compress_lz4(
#   const void* in,
#   void* out,
#   const size_t size,
#   const size_t elem_size,
#   size_t block_size
# );
#  * Parameters
#  * ----------
#  *  in : input buffer, must be of size * elem_size bytes
#  *  out : output buffer, must be large enough to hold data.
#  *  size : number of elements in input
#  *  elem_size : element size of typed data
#  *  block_size : Process in blocks of this many elements. Pass 0 to
#  *  select automatically (recommended).
#  *
#  * Returns
#  * -------
#  *  number of bytes used in output buffer, negative error-code if failed.
#
bshuf_compress_lz4 = bshuflib.bshuf_compress_lz4
bshuf_compress_lz4.argtypes = [c_void_p, c_void_p, c_size_t, c_size_t, c_size_t]
bshuf_compress_lz4.restype = c_int64


def compress_lz4(arr: NDArray) -> bytes:
    """Compress a NumPy array using Bitshuffle and LZ4.

    :param arr: Input array to compress.
    :returns: Compressed byte buffer.
    :raises MemoryError: If Bitshuffle fails to allocate memory.
    :raises ValueError: If the input or block size is not a multiple of 8.
    :raises RuntimeError: If required SIMD instructions are missing or an internal
        compression error occurs.
    """

    output = create_string_buffer(arr.size * arr.dtype.itemsize)
    res = bshuf_compress_lz4(
        c_void_p(arr.ctypes.data),
        byref(output),
        c_size_t(arr.size),
        c_size_t(arr.dtype.itemsize),
        c_size_t(0)
    )
    if res > 0:
        return output[:res]
    elif res == -1:
        raise MemoryError('Failed to allocate memory.')
    elif res == -11:
        raise RuntimeError('Missing SSE')
    elif res == -12:
        raise RuntimeError('Missing AVX')
    elif res == -80:
        raise ValueError('Input size not a multiple of 8')
    elif res == -81:
        raise ValueError('Block size not a multiple of 8')
    else:
        raise RuntimeError(f'Internal error. Code: {res}')


# bshuf_decompress_lz4
# --------------------
# int64_t bshuf_decompress_lz4(
#     const void* in,
#     void* out,
#     const size_t size,
#     const size_t elem_size,
#     size_t block_size
# );
# * Parameters
#  * ----------
#  *  in : input buffer
#  *  out : output buffer, must be of size * elem_size bytes
#  *  size : number of elements in input
#  *  elem_size : element size of typed data
#  *  block_size : Process in blocks of this many elements. Pass 0 to
#  *  select automatically (recommended).
#  *
#  * Returns
#  * -------
#  *  number of bytes consumed in *input* buffer, negative error-code if failed.
bshuf_decompress_lz4 = bshuflib.bshuf_decompress_lz4
bshuf_decompress_lz4.argtypes = [c_void_p, c_void_p, c_size_t, c_size_t, c_size_t]
bshuf_decompress_lz4.restype = c_int64


def decompress_lz4(
    data: bytes,
    shape: tuple[int, ...],
    dtype: numpy.dtype,
    block_size: int = 0,
) -> NDArray:
    """Decompress and unshuffle a Bitshuffle-LZ4 byte buffer into an array.

    :param data: Compressed byte buffer.
    :param shape: Shape of the original uncompressed array.
    :param dtype: Element data type of the original array.
    :param block_size: Number of elements per Bitshuffle block; ``0`` selects automatically.
    :returns: Decompressed array with shape ``shape`` and data type ``dtype``.
    :raises MemoryError: If Bitshuffle fails to allocate memory.
    :raises ValueError: If sizes are not multiples of 8 or decompression byte count mismatches.
    :raises RuntimeError: If required SIMD instructions are missing or an internal
        decompression error occurs.
    """

    output = numpy.empty(shape=shape, dtype=dtype)
    input = numpy.frombuffer(data, dtype=numpy.uint8)

    res = bshuf_decompress_lz4(
        input.ctypes.data_as(c_void_p),
        output.ctypes.data_as(c_void_p),
        output.size,
        dtype.itemsize,
        block_size
    )
    if res > 0:
        return output
    elif res == -1:
        raise MemoryError('Failed to allocate memory.')
    elif res == -11:
        raise RuntimeError('Missing SSE')
    elif res == -12:
        raise RuntimeError('Missing AVX')
    elif res == -80:
        raise ValueError('Input size not a multiple of 8')
    elif res == -81:
        raise ValueError('Block size not a multiple of 8')
    elif res == -91:
        raise ValueError('Decompression error, wrong number of bytes processed.')
    else:
        raise RuntimeError(f'Internal error. Code: {res}')

