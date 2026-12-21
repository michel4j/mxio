"""Live Eiger ZeroMQ multipart Stream parser."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Optional, Union

import numpy
from numpy.typing import NDArray

from mxio.misc import bshuf
from mxio.types import Geometry, ImageFrame, SIGNED_PIXEL_DTYPES, XYPair, build_frame

logger = logging.getLogger(__name__)

__all__ = [
    "EigerStream",
    "TYPES",
    "HEADER_FIELDS",
    "CONVERTERS",
]

TYPES = SIGNED_PIXEL_DTYPES

HEADER_FIELDS: dict[str, Any] = {
    "detector": "description",
    "serial_number": "detector_number",
    "two_theta": "two_theta_start",
    "pixel_size": ("x_pixel_size", "y_pixel_size"),
    "exposure": "count_time",
    "wavelength": "wavelength",
    "distance": "detector_distance",
    "center": ("beam_center_x", "beam_center_y"),
    "sensor_thickness": "sensor_thickness",
    "size": ("x_pixels_in_detector", "y_pixels_in_detector"),
    "count_cutoff": ("bit_depth_readout", "nframes_sum"),
}

CONVERTERS: dict[str, Callable[[Any], Any]] = {
    "pixel_size": lambda v: float(v) * 1000.0,
    "exposure": float,
    "wavelength": float,
    "distance": lambda v: float(v) * 1000.0,
    "center": float,
    "num_frames": int,
    "sensor_thickness": lambda v: float(v) * 1000.0,
    "size": int,
}


class EigerStream:
    """Standalone parser for live Eiger ZeroMQ multipart stream messages."""

    name: str
    directory: Path
    size: int
    index: int
    series: NDArray
    identifier: str
    global_header: dict[str, Any]
    geometry: Optional[Geometry]
    frame: Optional[ImageFrame]

    def __init__(self, directory: Optional[Union[PathLike, str]] = None) -> None:
        """Initialize an empty :class:`EigerStream`.

        :param directory: Optional base directory used to derive the stream identifier.
        """
        self.name = ""
        self.directory = Path() if directory is None else Path(directory)
        self.size = 0
        self.index = 0
        self.series = numpy.array([], dtype=int)
        self.identifier = ""
        self.global_header = {}
        self.geometry = None
        self.frame = None

    def set_frame(
        self, header: Mapping[str, Any], data: Optional[NDArray], index: int = 1
    ) -> ImageFrame:
        """Build and store the current :class:`ImageFrame` and Frame index.

        :param header: Normalized Frame header mapping.
        :param data: Two-dimensional pixel intensity array, or ``None`` if decoding failed.
        :param index: 1-based Frame index within the Stream.
        :returns: Constructed :class:`ImageFrame`.
        """
        frame = build_frame(header, data)
        self.geometry = frame.geometry
        self.frame = frame
        self.index = index
        return frame

    def parse_header(self, message: Sequence[bytes]) -> dict[str, Any]:
        """Parse a multipart ``dheader-1.0`` message and initialize Stream metadata.

        :param message: Multipart ZeroMQ message frames containing JSON preamble and header.
        :returns: Normalized global header metadata dictionary for the Stream.
        """
        preamble = json.loads(message[0])
        info = json.loads(message[1])

        metadata: dict[str, Any] = {}
        for key, field in HEADER_FIELDS.items():
            converter = CONVERTERS.get(key, lambda v: v)
            try:
                if not isinstance(field, (tuple, list)):
                    metadata[key] = converter(info[field])
                else:
                    metadata[key] = tuple(converter(info[sub_field]) for sub_field in field)
            except (ValueError, KeyError, TypeError):
                pass

        for axis in ("chi", "kappa", "omega", "phi"):
            if info.get(f"{axis}_increment", 0) > 0:
                metadata["start_angle"] = info[f"{axis}_start"]
                metadata["delta_angle"] = info[f"{axis}_increment"]
                break

        if "count_cutoff" in metadata:
            metadata["count_cutoff"] = (
                2 ** metadata["count_cutoff"][0] * metadata["count_cutoff"][1]
            )

        self.name = f'series-{preamble["series"]}'
        self.size = int(info["nimages"]) * int(info["ntrigger"])
        self.series = numpy.arange(self.size, dtype=int) + 1
        self.global_header = metadata
        self.identifier = hashlib.blake2s(
            bytes(self.directory) + self.name.encode("utf-8"), digest_size=16
        ).hexdigest()
        return metadata

    def parse_image(self, message: Sequence[bytes]) -> ImageFrame:
        """Parse a multipart ``dimage-1.0`` message and update ``self.frame``.

        :param message: Multipart ZeroMQ message frames containing Frame info, pixel
            metadata, and compressed pixel bytes.
        :returns: Constructed :class:`ImageFrame` for the received message.
        """
        info = json.loads(message[0])
        metadata = json.loads(message[1])
        img_data = message[2]

        data_type = numpy.dtype(metadata["type"])
        shape = tuple(metadata["shape"][::-1])
        size = int(numpy.prod(shape))
        encoding = metadata["encoding"]
        if encoding[-1] in ("<", ">"):
            data_type = data_type.newbyteorder(encoding[-1])

        index = int(info["frame"]) + 1
        header: dict[str, Any] = {
            "format": "Eiger Stream",
            "detector": self.global_header["detector"],
            "two_theta": self.global_header["two_theta"],
            "pixel_size": XYPair(*self.global_header["pixel_size"]),
            "size": XYPair(*self.global_header["size"]),
            "exposure": self.global_header["exposure"],
            "cutoff_value": 2.8e6,
            "filename": self.name,
            "wavelength": self.global_header["wavelength"],
            "distance": self.global_header["distance"],
            "center": XYPair(*self.global_header["center"]),
            "start_angle": self.global_header["start_angle"]
            + index * self.global_header["delta_angle"],
            "delta_angle": self.global_header["delta_angle"],
            "sensor_thickness": self.global_header["sensor_thickness"],
        }

        data: Optional[NDArray]
        try:
            if encoding.startswith("lz4"):
                import lz4.block

                arr_bytes = lz4.block.decompress(
                    img_data, uncompressed_size=size * data_type.itemsize
                )
                raw_data = numpy.frombuffer(arr_bytes, dtype=data_type).reshape(*shape)
            elif encoding.startswith("bs"):
                raw_data = bshuf.decompress_lz4(img_data[12:], shape, data_type)
            else:
                raise RuntimeError(f"Unknown encoding {encoding}")
            signed_dtype = TYPES.get(metadata["type"], raw_data.dtype)
            data = raw_data.view(signed_dtype)
        except Exception as exc:
            logger.error("Error parsing frame data: %s", exc)
            data = None

        return self.set_frame(header, data, index)
