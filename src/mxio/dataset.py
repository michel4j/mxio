"""Abstract DataSet hierarchy for File Series and Container diffraction data."""

from __future__ import annotations

import hashlib
import os.path
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Optional, Union

import numpy
from numpy.typing import NDArray

from mxio.registry import identify_format
from mxio.sweep import compress_sweeps, find_sweep, split_frame_path
from mxio.types import (
    DataSetAttrs,
    Geometry,
    HeaderAttrs,
    ImageFrame,
    UnknownDataFormat,
    build_frame,
)

__all__ = [
    "DataSet",
    "FileSeriesDataSet",
    "ContainerDataSet",
]


class DataSet(ABC):
    """Abstract base class representing an ordered collection of diffraction Frames."""

    name: str
    directory: Path
    series: Union[Sequence[int], NDArray]
    identifier: str
    template: str
    reference: str
    glob: str
    index: int
    geometry: Geometry
    size: int
    tags: tuple[str, ...]
    frame: Optional[ImageFrame]

    def __init__(
        self,
        file_path: Optional[Union[PathLike, str]] = None,
        tags: tuple[str, ...] = (),
        attrs: Optional[DataSetAttrs] = None,
        initial_frame: Optional[int] = None,
    ) -> None:
        """Initialize a :class:`DataSet` from a file path or precomputed attributes.

        :param file_path: Optional path to a diffraction file or Container pseudo-path.
        :param tags: Format tags returned by :meth:`identify`.
        :param attrs: Optional precomputed attribute mapping when not loading from disk.
        :param initial_frame: Optional 1-based Frame index to load during :meth:`setup`.
        """
        self.name = ""
        self.directory = Path()
        self.series = numpy.array([], dtype=int)
        self.template = ""
        self.reference = ""
        self.glob = ""
        self.index = 0
        self.size = 0
        self.tags = tags
        self.frame = None
        self._initial_frame = initial_frame

        if file_path is not None:
            resolved_path, parsed_frame = split_frame_path(file_path, initial_frame)
            if self._initial_frame is None:
                self._initial_frame = parsed_frame
            abs_path = resolved_path.absolute()
            self.reference = abs_path.name
            self.directory = abs_path.parent
            self.setup()
        elif attrs is not None:
            self.name = attrs["name"]
            self.index = attrs["index"]
            self.template = attrs["template"]
            self.series = attrs.get("series", numpy.array([], dtype=int))

        self.identifier = hashlib.blake2s(
            bytes(self.directory) + self.name.encode("utf-8"), digest_size=16
        ).hexdigest()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(name={self.name!r}, "
            f"identifier={self.identifier!r}, "
            f"template={self.template!r}, "
            f"directory={self.directory!r})"
        )

    def close(self) -> None:
        """Release any open file handles held by this DataSet."""

    def __enter__(self) -> DataSet:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()

    @abstractmethod
    def setup(self) -> None:
        """Initialize DataSet metadata, Frame series, and load the initial Frame."""

    @abstractmethod
    def _load_frame(self, index: int) -> tuple[dict[str, Any], NDArray]:
        """Load raw ``(header, pixel_data)`` for the given integer Frame index."""

    @classmethod
    @abstractmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Determine whether a binary stream matches this DataSet format.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Non-empty tuple of format tags if recognized, otherwise ``()``.
        """

    @classmethod
    def read_header_from_file(
        cls,
        file_path: Path,
        frame: Optional[int] = None,
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Read header metadata only without decompressing pixel data.

        Subclasses may override this method for faster header-only access.

        :param file_path: Path to the target file.
        :param frame: Optional 1-based Frame index to inspect.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Serialized Frame metadata dictionary excluding pixel data.
        """
        with cls(file_path, tags=tags, initial_frame=frame) as dset:
            if dset.frame is None:
                return {}
            result = asdict(dset.frame)
            result.pop("data", None)
            return result

    @classmethod
    def save_frame(cls, file_path: Union[PathLike, str], frame: ImageFrame) -> None:
        """Save a single :class:`ImageFrame` to disk.

        :param file_path: Destination path for the written Frame file.
        :param frame: Diffraction Frame to write.
        :raises RuntimeWarning: By default when the format does not support exporting.
        """
        raise RuntimeWarning("This format does not support exporting")

    @classmethod
    def new_from_file(
        cls,
        filename: Union[PathLike, str],
        frame: Optional[int] = None,
    ) -> DataSet:
        """Create and return the appropriate concrete :class:`DataSet` for ``filename``.

        :param filename: Path to a diffraction file or Container pseudo-path.
        :param frame: Optional 1-based Frame index to load initially.
        :returns: Opened concrete :class:`DataSet` instance.
        :raises UnknownDataFormat: If no registered format plugin recognizes ``filename``.
        """
        real_path, target_frame = split_frame_path(filename, frame)
        with open(real_path, "rb") as file:
            _, extension = os.path.splitext(real_path)
            format_cls, tags = cls.get_format(file, extension)
            if format_cls is None:
                raise UnknownDataFormat(
                    f"File {real_path} not understood by any available file format plugins!"
                )
        return format_cls(real_path, tags=tags, initial_frame=target_frame)

    @classmethod
    def get_format(
        cls, file: BinaryIO, extension: str
    ) -> tuple[Optional[type[DataSet]], tuple[str, ...]]:
        """Find the best concrete :class:`DataSet` subclass and tags for ``file``.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Two-tuple of ``(format_cls, tags)``, or ``(None, ())`` if unrecognized.
        """
        return identify_format(cls, file, extension)

    def get_frame(self, index: int) -> Optional[ImageFrame]:
        """Fetch and return the Frame at ``index``.

        :param index: Integer Frame index to load.
        :returns: Loaded :class:`ImageFrame`, or ``None`` if ``index`` is not in ``self.series``.
        """
        if index == self.index and self.frame is not None:
            return self.frame
        if index in self.series:
            header, data = self._load_frame(int(index))
            self.set_frame(header, data, int(index))
            return self.frame
        return None

    def frames(self) -> Iterator[ImageFrame]:
        """Yield Frames across ``self.series``, updating ``self.index`` and ``self.frame``.

        :returns: Iterator over :class:`ImageFrame` instances in series order.
        """
        for index in self.series:
            frame = self.get_frame(index=int(index))
            if frame is not None:
                yield frame

    def next_frame(self) -> Optional[ImageFrame]:
        """Load and return the next Frame in ``self.series``.

        :returns: Next :class:`ImageFrame`, or ``None`` if already at the last Frame.
        """
        next_pos = int(numpy.searchsorted(self.series, self.index)) + 1
        if next_pos < len(self.series):
            return self.get_frame(int(self.series[next_pos]))
        return None

    def prev_frame(self) -> Optional[ImageFrame]:
        """Load and return the previous Frame in ``self.series``.

        :returns: Previous :class:`ImageFrame`, or ``None`` if already at the first Frame.
        """
        prev_pos = int(numpy.searchsorted(self.series, self.index)) - 1
        if prev_pos >= 0:
            return self.get_frame(int(self.series[prev_pos]))
        return None

    def set_frame(
        self, header: Mapping[str, Any], data: NDArray, index: int = 1
    ) -> None:
        """Build and set the current :class:`ImageFrame` and index.

        :param header: Normalized Frame header mapping.
        :param data: Two-dimensional pixel intensity array.
        :param index: Integer Frame index associated with ``header`` and ``data``.
        """
        frame = build_frame(header, data)
        self.geometry = frame.geometry
        self.frame = frame
        self.index = index

    def get_sweeps(self) -> list[tuple[int, int]]:
        """Compress ``self.series`` into contiguous ``(start, end)`` Sweeps.

        :returns: List of inclusive ``(start, end)`` Sweep index pairs.
        """
        return compress_sweeps(self.series)

    @property
    def pixel_mask(self) -> Optional[NDArray[numpy.uint32]]:
        """Per-pixel bitmask array of shape ``(ny, nx)``, or ``None`` if unavailable."""
        return None


class FileSeriesDataSet(DataSet):
    """Base :class:`DataSet` for one-file-per-Frame formats (CBF, SMV, MarCCD, MAR345, RAXIS, SFRM)."""

    def setup(self) -> None:
        """Discover sibling Frame files in the directory and load the initial Frame."""
        params = find_sweep(self.directory / self.reference)
        pattern = params["pattern"]
        if pattern:
            frames = numpy.array(
                [
                    int(frame_match.group(1))
                    for file_path in self.directory.iterdir()
                    for frame_match in [pattern.match(file_path.name)]
                    if frame_match
                ],
                dtype=int,
            )
            frames.sort()
        else:
            frames = numpy.array([], dtype=int)

        self.name = params["name"]
        self.glob = params["glob"]
        self.index = params["index"]
        self.template = params["template"]
        self.series = frames
        self.size = len(frames)

        target_index = self._initial_frame if self._initial_frame is not None else self.index
        if target_index != self.index and target_index in self.series:
            header, data = self._load_frame(target_index)
            self.set_frame(header, data, target_index)
        else:
            header, data = self.read_file(self.directory / self.reference)
            self.set_frame(header, data, self.index)

    def frame_path(self, index: int) -> Path:
        """Resolve the filesystem path for a Frame index.

        :param index: Integer Frame index within the File Series.
        :returns: Path to the corresponding Frame file.
        """
        return self.directory / self.template.format(field=index)

    def _load_frame(self, index: int) -> tuple[dict[str, Any], NDArray]:
        return self.read_file(self.frame_path(index))

    def read_file(self, filename: Union[PathLike, str]) -> tuple[dict[str, Any], NDArray]:
        """Open ``filename`` and delegate reading to :meth:`read_stream`.

        :param filename: Path to the Frame file to read.
        :returns: Two-tuple of ``(header, data)`` where ``header`` is normalized metadata
            and ``data`` is a 2D pixel intensity array.
        """
        file_path = Path(filename)
        with open(file_path, "rb") as stream:
            return self.read_stream(stream, filename=file_path.name)

    def read_stream(
        self, stream: BinaryIO, filename: str = ""
    ) -> tuple[dict[str, Any], NDArray]:
        """Read normalized header metadata and pixel array from an open binary stream.

        :param stream: Open binary stream for a single Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :returns: Two-tuple of ``(header, data)``.
        :raises NotImplementedError: If neither :meth:`read_stream` nor :meth:`read_file`
            is implemented by the subclass.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement read_stream or read_file"
        )

    @classmethod
    def parse_header_stream(
        cls,
        stream: BinaryIO,
        filename: str = "",
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Parse normalized header metadata only from an open binary stream.

        :param stream: Open binary stream for a single Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Normalized Frame header metadata dictionary.
        :raises NotImplementedError: If not implemented by the subclass.
        """
        raise NotImplementedError(
            f"{cls.__name__} must implement parse_header_stream"
        )

    @classmethod
    def read_header_from_file(
        cls,
        file_path: Path,
        frame: Optional[int] = None,
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Read normalized header metadata from a File Series member without decoding pixels.

        :param file_path: Path to a Frame file in the File Series.
        :param frame: Optional Frame index within the File Series to inspect.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Serialized Frame metadata dictionary excluding pixel data.
        """
        target_path = file_path
        if frame is not None:
            params = find_sweep(file_path)
            if params["pattern"]:
                target_path = file_path.parent / params["template"].format(field=frame)
        with open(target_path, "rb") as stream:
            header = cls.parse_header_stream(stream, filename=target_path.name, tags=tags)
        frame_obj = build_frame(header, data=None)
        result = asdict(frame_obj)
        result.pop("data", None)
        return result


class ContainerDataSet(DataSet):
    """Base :class:`DataSet` for multi-Frame Container formats (e.g. HDF5 / NXmx)."""
