"""MarCCD / Rayonix TIFF diffraction Frame reader."""

from __future__ import annotations

import math
import struct
from typing import Any, BinaryIO

import tifffile as tiff
from numpy.typing import NDArray

from mxio.dataset import FileSeriesDataSet
from mxio.types import Geometry, XYPair

__all__ = [
    "MarCCDDataSet",
]

HEADER_FORMAT = "I16s39I80x"  # 256 bytes
STATISTICS_FORMAT = "3Q7I9I40x128H"  # 128 + 256 bytes
GONIO_FORMAT = "28i16x"  # 128 bytes
DETECTOR_FORMAT = "5i9i9i9i"  # 128 bytes
SOURCE_FORMAT = "10i16x10i32x"  # 128 bytes


class MarCCDDataSet(FileSeriesDataSet):
    """Reader for MarCCD / Rayonix TIFF diffraction Frames."""

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Identify whether a binary stream contains the MarCCD ``MMX`` header signature.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Non-empty tuple of descriptive format tags if recognized, otherwise ``()``.
        """
        magic = b"MMX\0\0\0\0\0\0\0\0\0\0\0\0\0"
        file.seek(0x404)
        if file.read(len(magic)) == magic:
            return ("MAR Area Detector Image",)
        return ()

    @classmethod
    def parse_header_stream(
        cls,
        stream: BinaryIO,
        filename: str = "",
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Parse normalized header metadata from a MarCCD binary stream.

        :param stream: Open binary stream for a MarCCD Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Normalized Frame header metadata dictionary.
        """
        stream.seek(1024)
        header_fields = struct.unpack(HEADER_FORMAT, stream.read(256))
        statistics_fields = struct.unpack(STATISTICS_FORMAT, stream.read(128 + 256))
        gonio_fields = struct.unpack(GONIO_FORMAT, stream.read(128))
        detector_fields = struct.unpack(DETECTOR_FORMAT, stream.read(128))
        source_fields = struct.unpack(SOURCE_FORMAT, stream.read(128))

        pixel_size = XYPair(detector_fields[1] / 1e6, detector_fields[1] / 1e6)
        size = XYPair(header_fields[17], header_fields[18])
        det_mm = int(round(pixel_size.x * size.x))

        return {
            "detector": f"Rayonix MX{det_mm:d}",
            "serial_number": "",
            "format": "TIFF",
            "sensor_thickness": 0.040,
            "geometry": Geometry(),
            "sigma": 0.0,
            "pixel_size": pixel_size,
            "center": XYPair(gonio_fields[1] / 1e3, gonio_fields[2] / 1e3),
            "size": size,
            "distance": gonio_fields[0] / 1e3,
            "two_theta": (gonio_fields[7] / 1e3) * math.pi / -180.0,
            "exposure": gonio_fields[4] / 1e3,
            "wavelength": source_fields[3] / 1e5,
            "start_angle": gonio_fields[(7 + gonio_fields[23])] / 1e3,
            "delta_angle": gonio_fields[24] / 1e3,
            "minimum": statistics_fields[3],
            "maximum": statistics_fields[4],
            "average": statistics_fields[5] / 1e3,
            "overloads": statistics_fields[8],
            "cutoff_value": header_fields[23],
            "filename": filename,
        }

    def read_stream(
        self, stream: BinaryIO, filename: str = ""
    ) -> tuple[dict[str, Any], NDArray]:
        """Read normalized header metadata and TIFF pixel intensities from a stream.

        :param stream: Open binary stream for a MarCCD Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :returns: Two-tuple of ``(header, data)``.
        """
        header = self.parse_header_stream(stream, filename=filename, tags=self.tags)
        stream.seek(0)
        data = tiff.imread(stream)
        return header, data
