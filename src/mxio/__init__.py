"""X-ray area detector diffraction I/O library."""

from __future__ import annotations

import os.path
import sys
from collections.abc import Iterable
from os import PathLike
from pathlib import Path
from typing import Any, Optional, Union

from numpy.typing import NDArray

from mxio.dataset import ContainerDataSet, DataSet, FileSeriesDataSet
from mxio.sweep import compress_sweeps, find_sweep, parse_sweep_name, split_frame_path
from mxio.types import (
    DataSetAttrs,
    Geometry,
    HeaderAttrs,
    ImageFrame,
    UnknownDataFormat,
    XYPair,
    build_frame,
)

if sys.version_info < (3, 10):
    from importlib_metadata import PackageNotFoundError, version
else:
    from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mxio")
except PackageNotFoundError:
    __version__ = "unknown version"


__all__ = [
    "UnknownDataFormat",
    "read_image",
    "read_header",
    "save_dataset",
    "find_sweep",
    "parse_sweep_name",
    "compress_sweeps",
    "split_frame_path",
    "XYPair",
    "HeaderAttrs",
    "ImageFrame",
    "DataSetAttrs",
    "DataSet",
    "FileSeriesDataSet",
    "ContainerDataSet",
    "Geometry",
    "build_frame",
]


def read_image(
    path: Union[PathLike, str],
    frame: Optional[int] = None,
) -> DataSet:
    """Identify the file format and return an opened :class:`DataSet`.

    :param path: Path to a diffraction file or container pseudo-path.
    :param frame: Optional 1-based Frame index to load initially.
    :returns: Opened concrete :class:`DataSet` instance positioned at ``frame``.
    :raises UnknownDataFormat: If no registered format plugin recognizes ``path``.
    """
    return DataSet.new_from_file(path, frame=frame)


def read_header(
    path: Union[PathLike, str],
    frame: Optional[int] = None,
) -> dict[str, Any]:
    """Identify the file format and return header metadata without reading pixel data.

    :param path: Path to a diffraction file or container pseudo-path.
    :param frame: Optional 1-based Frame index to inspect.
    :returns: Serialized Frame metadata dictionary excluding pixel data.
    :raises UnknownDataFormat: If no registered format plugin recognizes ``path``.
    """
    real_path, target_frame = split_frame_path(path, frame)
    with open(real_path, "rb") as file:
        _, extension = os.path.splitext(real_path)
        format_cls, tags = DataSet.get_format(file, extension)
        if format_cls is None:
            raise UnknownDataFormat(
                f"File {real_path} not understood by any available file format plugins!"
            )
    return format_cls.read_header_from_file(real_path, frame=target_frame, tags=tags)


def save_dataset(
    path: Union[PathLike, str],
    data: Union[DataSet, Iterable[ImageFrame]],
    *,
    schema: str = "nxmx",
    frames_per_file: int = 200,
    compression: Optional[str] = "bitshuffle",
    overwrite: bool = False,
    pixel_mask: Optional[Union[NDArray, bool]] = None,
) -> Path:
    """Save a :class:`DataSet` or iterable of :class:`ImageFrame` objects as an HDF5/NXmx Container.

    :param path: Destination path for the master HDF5/NXmx file.
    :param data: Source :class:`DataSet` or iterable of :class:`ImageFrame` instances.
    :param schema: Target Container schema name (``"nxmx"`` or ``"hdf5"``).
    :param frames_per_file: Maximum number of Frames per external data chunk file.
    :param compression: Pixel compression filter (``"bitshuffle"``, ``"gzip"``, or ``None``).
    :param overwrite: If ``True``, overwrite existing master and chunk files.
    :returns: Path to the written master file.
    :raises ValueError: If ``frames_per_file < 1``, ``schema`` or ``compression`` is
        unsupported, ``data`` is empty, or any Frame lacks pixel data.
    :raises FileExistsError: If ``overwrite`` is ``False`` and an output file already exists.
    """
    from mxio.formats.hdf5 import HDF5DataSet

    return HDF5DataSet.save_dataset(
        path,
        data,
        schema=schema,
        frames_per_file=frames_per_file,
        compression=compression,
        overwrite=overwrite,
        pixel_mask=pixel_mask,
    )
