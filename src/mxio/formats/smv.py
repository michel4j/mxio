"""SMV (ADSC / Saturn / Brandeis) diffraction Frame reader."""

from __future__ import annotations

import re
from typing import Any, BinaryIO

import numpy
from numpy.typing import NDArray

from mxio.dataset import FileSeriesDataSet
from mxio.formats._binary import decode_pixels
from mxio.types import XYPair

__all__ = [
    "SMVDataSet",
]

DATA_TYPES: dict[str, str] = {
    "unsigned_short": "u2",
    "unsigned_int": "u4",
    "signed_short": "i2",
    "signed_int": "i4",
}

DETECTOR_TABLE: dict[tuple[int, float], str] = {
    (2048, 0.050): "ADSC Q105",
    (2048, 0.102): "ADSC Q210",
    (4096, 0.051): "ADSC Q210",
    (2304, 0.082): "ADSC Q4",
    (1152, 0.163): "ADSC Q4",
    (3072, 0.103): "ADSC Q315",
    (6144, 0.051): "ADSC Q315",
    (2048, 0.078): "NOIR-1",
    (1500, 0.200): "RAXIS4",
    (3000, 0.100): "RAXIS4",
    (6000, 0.050): "RAXIS4",
    (1024, 0.090): "SATURN 92",
    (1042, 0.090): "SATURN 92",
    (1024, 0.100): "BRANDEIS CCD",
    (2080, 0.050): "BRANDEIS CCD",
}


def _parse_smv_header(
    stream: BinaryIO, filename: str = ""
) -> tuple[dict[str, Any], int, numpy.dtype, str]:
    stream.seek(0)
    stream.readline()
    header_line = stream.readline().decode("utf-8")
    match = re.match(r"^HEADER_BYTES=\s+(?P<size>\d+);$", header_line)
    if match is None:
        raise ValueError(f"Invalid SMV HEADER_BYTES line: {header_line!r}")
    header_size = int(match.group("size"))

    stream.seek(0)
    header_text = stream.read(header_size).decode("utf-8")
    pattern = re.compile(r"\n(?P<key>\w+)=(?P<value>.+);")
    info = {
        m.groupdict()["key"].lower(): m.groupdict()["value"].strip()
        for m in pattern.finditer(header_text)
    }

    data_type_str = DATA_TYPES[info.get("type", "unsigned_short")]
    endian = ">" if info.get("byte_order") == "big_endian" else "<"
    data_type = numpy.dtype(data_type_str)
    pixel_size = float(info["pixel_size"])
    x_center = float(info["beam_center_x"]) / pixel_size
    y_center = float(info["beam_center_y"]) / pixel_size
    size = XYPair(int(info["size1"]), int(info["size2"]))

    header: dict[str, Any] = {
        "format": "SMV",
        "delta_angle": float(info["osc_range"]),
        "distance": float(info["distance"]),
        "wavelength": float(info["wavelength"]),
        "exposure": float(info["time"]),
        "pixel_size": XYPair(pixel_size, pixel_size),
        "size": size,
        "center": XYPair(x_center, size.y - y_center),
        "start_angle": float(info["osc_start"]),
        "two_theta": float(info.get("twotheta", 0.0)),
        "filename": filename,
        "cutoff_value": int(info.get("ccd_image_saturation", 2 ** (8 * data_type.itemsize) - 1)),
        "detector": DETECTOR_TABLE.get((int(size.x), round(pixel_size, 3)), "UNKNOWN"),
    }
    return header, header_size, data_type, endian


class SMVDataSet(FileSeriesDataSet):
    """Reader for SMV (ADSC / Saturn / Brandeis) diffraction Frames."""

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Identify whether a binary stream starts with the SMV ``HEADER_BYTES`` prefix.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Non-empty tuple of descriptive format tags if recognized, otherwise ``()``.
        """
        magic = b"{\nHEADER_BYTES="
        if file.read(len(magic)) == magic:
            return ("SMV Area Detector Image",)
        return ()

    @classmethod
    def parse_header_stream(
        cls,
        stream: BinaryIO,
        filename: str = "",
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Parse normalized header metadata from an SMV binary stream.

        :param stream: Open binary stream for an SMV Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Normalized Frame header metadata dictionary.
        :raises ValueError: If the ``HEADER_BYTES`` line is invalid.
        """
        header, _, _, _ = _parse_smv_header(stream, filename=filename)
        return header

    def read_stream(
        self, stream: BinaryIO, filename: str = ""
    ) -> tuple[dict[str, Any], NDArray]:
        """Read normalized header metadata and pixel intensities from an SMV stream.

        :param stream: Open binary stream for an SMV Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :returns: Two-tuple of ``(header, data)``.
        :raises ValueError: If the ``HEADER_BYTES`` line is invalid.
        """
        header, header_size, data_type, endian = _parse_smv_header(stream, filename=filename)
        num_elements = int(header["size"].x) * int(header["size"].y)
        data_size = num_elements * data_type.itemsize
        stream.seek(header_size)
        raw_data = stream.read(data_size)
        data = decode_pixels(raw_data, header["size"], data_type, endian)
        return header, data
