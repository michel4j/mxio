"""Rigaku R-AXIS diffraction Frame reader."""

from __future__ import annotations

import struct
from typing import Any, BinaryIO

import numpy
from numpy.typing import NDArray

from mxio.dataset import FileSeriesDataSet
from mxio.formats._binary import decode_pixels, unpack_specs
from mxio.types import Geometry, XYPair

__all__ = [
    "RAXISDataSet",
]

HEADER_SPECS: dict[str, str] = {
    "instrument": "10s",
    "version": "10s",
    "sample": "20s",
    "lattice": "12s6f12s",
    "mosaicity": "1f",
    "comments": "80s",
    "reserved_1": "84s",
    "date": "12s",
    "user": "20s",
    "src_target": "4s",
    "wavelength": "1f",
    "monochromator": "20s1f",
    "collimator": "20s",
    "filter": "4s",
    "distance": "f",
    "src_voltage": "1f",
    "src_current": "1f",
    "focus": "12s",
    "optics": "80s",
    "ip_shape": "1l",
    "weissenberg": "1f",
    "reserved_2": "56s",
    "mount_axes": "4s4s",
    "angle": "1f",
    "start_angle": "1f",
    "end_angle": "1f",
    "index": "1l",
    "exposure": "1f",
    "center": "2f",
    "omega": "1f",
    "chi": "1f",
    "two_theta": "1f",
    "mu": "1f",
    "scan_template": "204s",
    "size": "2l",
    "pixel_size": "2f",
    "record_length": "1l",
    "record_count": "1l",
    "read_start": "1l",
    "ip_number": "1l",
    "photomultiplier_ratio": "1f",
    "fade_times": "2f",
    "host_type": "10s",
    "ip_type": "10s",
    "scan_codes": "3l",
    "pixel_shift": "1f",
    "intensity_ratio": "1f",
    "magic": "1l",
    "num_axes": "1l",
    "gonio_axes": "15f",
    "gonio_starts": "5f",
    "gonio_ends": "5f",
    "gonio_offsets": "5f",
    "scan_axis": "1l",
    "axis_names": "40s",
    "common": "16s20s20s9l20l20l1l768s",
}


def _parse_raxis_header(
    stream: BinaryIO, filename: str = ""
) -> tuple[dict[str, Any], numpy.dtype, str]:
    stream.seek(796)
    endian_test = struct.unpack(">l", stream.read(struct.calcsize(">l")))[0]
    endian = ">" if endian_test < 20 else "<"
    stream.seek(0)

    info = unpack_specs(stream, HEADER_SPECS, endian)
    data_type = numpy.dtype("u2")
    two_theta = float(info["two_theta"][0])
    two_theta_rad = float(numpy.radians(two_theta))

    gonio_axis_arr = numpy.reshape(info["gonio_axes"], (-1, 3))[int(info["scan_axis"][0])]
    gonio_axis = (float(gonio_axis_arr[0]), float(gonio_axis_arr[1]), float(gonio_axis_arr[2]))

    header: dict[str, Any] = {
        "format": "RAXIS",
        "filename": filename,
        "pixel_size": XYPair(*info["pixel_size"]),
        "center": XYPair(*info["center"]),
        "size": XYPair(*info["size"]),
        "distance": float(info["distance"][0]),
        "two_theta": two_theta,
        "exposure": float(info["exposure"][0]),
        "wavelength": float(info["wavelength"][0]),
        "start_angle": float(info["start_angle"][0]),
        "delta_angle": float(info["end_angle"][0] - info["start_angle"][0]),
        "detector": info["instrument"][0].decode("utf-8", errors="replace").strip(),
        "cutoff_value": int(2 ** (8 * data_type.itemsize) - 1),
        "geometry": Geometry(
            detector=(
                (0.0, -1.0, 0.0),
                (float(numpy.cos(two_theta_rad)), 0.0, float(numpy.sin(two_theta_rad))),
            ),
            goniometer=gonio_axis,
            beam=(0.0, 0.0, 1.0),
            polarization=(1.0, 0.0, 0.0),
        ),
    }
    return header, data_type, endian


class RAXISDataSet(FileSeriesDataSet):
    """Reader for Rigaku R-AXIS diffraction Frames."""

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Identify whether a binary stream starts with the ``RAXIS`` magic prefix.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Non-empty tuple of descriptive format tags if recognized, otherwise ``()``.
        """
        magic = b"RAXIS"
        if file.read(len(magic)) == magic:
            return ("RAXIS Area Detector Image",)
        return ()

    @classmethod
    def parse_header_stream(
        cls,
        stream: BinaryIO,
        filename: str = "",
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Parse normalized header metadata from an R-AXIS binary stream.

        :param stream: Open binary stream for an R-AXIS Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Normalized Frame header metadata dictionary.
        """
        header, _, _ = _parse_raxis_header(stream, filename=filename)
        return header

    def read_stream(
        self, stream: BinaryIO, filename: str = ""
    ) -> tuple[dict[str, Any], NDArray]:
        """Read normalized header metadata and pixel intensities from an R-AXIS stream.

        :param stream: Open binary stream for an R-AXIS Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :returns: Two-tuple of ``(header, data)``.
        """
        header, data_type, endian = _parse_raxis_header(stream, filename=filename)
        num_elements = int(header["size"].x) * int(header["size"].y)
        data_size = num_elements * data_type.itemsize
        stream.seek(-data_size, 2)
        raw_data = stream.read(data_size)
        data = decode_pixels(raw_data, header["size"], data_type, endian)
        return header, data
