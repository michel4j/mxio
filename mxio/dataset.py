from __future__ import annotations

import hashlib
import os.path
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import asdict
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO, Optional, Sequence, Union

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
    name: str
    directory: Path
    series: Sequence
    identifier: str
    template: str
    reference: str
    glob: str
    index: int
    geometry: Geometry
    size: int
    tags: tuple[str, ...]
    frame: Union[ImageFrame, None]

    def __init__(
        self,
        file_path: Union[PathLike, str, None] = None,
        tags: tuple[str, ...] = (),
        attrs: Union[DataSetAttrs, None] = None,
        initial_frame: Optional[int] = None,
    ):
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

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @abstractmethod
    def setup(self) -> None:
        """Initialize dataset metadata, frame series, and load the initial frame."""

    @abstractmethod
    def _load_frame(self, index: int) -> tuple[dict[str, Any], NDArray]:
        """Load raw (header, pixel_data) for the given integer frame index."""

    @classmethod
    @abstractmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Return non-empty tags if ``file`` matches this format, else ``()``."""

    @classmethod
    def read_header_from_file(
        cls,
        file_path: Path,
        frame: Optional[int] = None,
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Read header metadata only without decompressing pixel data (override for speed)."""
        with cls(file_path, tags=tags, initial_frame=frame) as dset:
            if dset.frame is None:
                return {}
            result = asdict(dset.frame)
            result.pop("data", None)
            return result

    @classmethod
    def save_frame(cls, file_path: Union[PathLike, str], frame: ImageFrame):
        """Save an ImageFrame to disk."""
        raise RuntimeWarning("This format does not support exporting")

    @classmethod
    def new_from_file(
        cls,
        filename: Union[PathLike, str],
        frame: Optional[int] = None,
    ) -> DataSet:
        """Create and return the appropriate concrete DataSet for ``filename``."""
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
    ) -> tuple[Union[type[DataSet], None], tuple[str, ...]]:
        """Find the best concrete DataSet subclass and tags for ``file``."""
        return identify_format(cls, file, extension)

    def get_frame(self, index: int) -> Union[ImageFrame, None]:
        """Fetch and return the frame at ``index``, or None if not in ``self.series``."""
        if index == self.index and self.frame is not None:
            return self.frame
        if index in self.series:
            header, data = self._load_frame(int(index))
            self.set_frame(header, data, int(index))
            return self.frame
        return None

    def frames(self) -> Iterator[ImageFrame]:
        """Yield frames across ``self.series``, updating ``self.index`` and ``self.frame``."""
        for index in self.series:
            frame = self.get_frame(index=int(index))
            if frame is not None:
                yield frame

    def next_frame(self) -> Union[ImageFrame, None]:
        """Load and return the next frame in ``self.series``."""
        next_pos = int(numpy.searchsorted(self.series, self.index)) + 1
        if next_pos < len(self.series):
            return self.get_frame(int(self.series[next_pos]))
        return None

    def prev_frame(self) -> Union[ImageFrame, None]:
        """Load and return the previous frame in ``self.series``."""
        prev_pos = int(numpy.searchsorted(self.series, self.index)) - 1
        if prev_pos >= 0:
            return self.get_frame(int(self.series[prev_pos]))
        return None

    def set_frame(self, header: HeaderAttrs, data: NDArray, index: int = 1) -> None:
        """Build and set the current ImageFrame and index."""
        frame = build_frame(header, data)
        self.geometry = frame.geometry
        self.frame = frame
        self.index = index

    def get_sweeps(self) -> list[tuple[int, int]]:
        """Compress ``self.series`` into contiguous ``(start, end)`` sweeps."""
        return compress_sweeps(self.series)


class FileSeriesDataSet(DataSet):
    """Base DataSet for one-file-per-frame formats (CBF, SMV, MarCCD, MAR345, RAXIS)."""

    def setup(self) -> None:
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
        """Resolve the filesystem path for frame ``index``."""
        return self.directory / self.template.format(field=index)

    def _load_frame(self, index: int) -> tuple[dict[str, Any], NDArray]:
        return self.read_file(self.frame_path(index))

    def read_file(self, filename: Union[PathLike, str]) -> tuple[dict[str, Any], NDArray]:
        """Open ``filename`` once and delegate to ``read_stream``."""
        file_path = Path(filename)
        with open(file_path, "rb") as stream:
            return self.read_stream(stream, filename=file_path.name)

    def read_stream(
        self, stream: BinaryIO, filename: str = ""
    ) -> tuple[dict[str, Any], NDArray]:
        """Read header and pixel array from an open binary stream."""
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
        """Parse header metadata only from an open binary stream."""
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
    """Base DataSet for multi-frame archive formats (e.g. HDF5 / NXmx)."""
