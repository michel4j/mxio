"""MAR345 image-plate diffraction Frame reader."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO, Union

from numpy.typing import NDArray
from parsefire import parser

from mxio.dataset import FileSeriesDataSet
from mxio.formats._pycbf import import_pycbf
from mxio.formats._binary import unpack_specs
from mxio.types import Geometry, XYPair

__all__ = [
    "MAR345DataSet",
]

HEADER_SPECS: dict[str, str] = {
    "magic": "1I",
    "width": "1i",
    "overloads": "1i",
    "compression": "1i",
    "mode": "1i",
    "size": "1i",
    "pixel_size": "2i",
    "wavelength": "1i",
    "distance": "1i",
    "start_phi": "1i",
    "end_phi": "1i",
    "start_omega": "1i",
    "end_omega": "1i",
    "chi": "1i",
    "two_theta": "1i",
    "description": "64s",
}

HEADER_LEXICON: dict[str, list[str]] = {
    "fields": [
        "PROGRAM        <str:software>",
        "DATE           <str:date>",
        "SCANNER        <int:scanner>",
        "FORMAT         <str:format>",
        "HIGH           <int:overloads>",
        "PIXEL          LENGTH <int:pixel_size> HEIGHT <int:pixel_size>",
        "GAIN           <float:gain>",
        "WAVELENGTH     <float:wavelength>",
        "DISTANCE       <float:distance>",
        "RESOLUTION     <float:resolution>",
        "PHI            START <float:start_phi>  END <float:end_phi>  OSC <int:phi_scan>",
        "OMEGA          START <float:start_omega>  END <float:end_omega>  OSC <int:omega_scan>",
        "CHI            <float:chi>",
        "TWOTHETA       <float:two_theta>",
        "CENTER         X <float:center>  Y <float:center>",
        "MODE           <str:exposure_mode>",
        "TIME           <float:exposure>",
        "INTENSITY      MIN <int:minimum>  MAX <int:maximum>  AVE <float:average>  SIG <float:sigma>",
        "COLLIMATOR     WIDTH <float:beam_size>  HEIGHT <float:beam_size>",
        "DETECTOR       <str:detector>",
    ]
}


def _detect_mar345_endian(stream: BinaryIO, tags: tuple[str, ...] = ()) -> str:
    if "Big-Endian" in tags:
        return ">"
    if "Little-Endian" in tags:
        return "<"
    pos = stream.tell()
    magic = stream.read(2)
    stream.seek(pos)
    return ">" if magic == b"\x04\xd2" else "<"


class MAR345DataSet(FileSeriesDataSet):
    """Reader for MAR345 image-plate diffraction Frames."""

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Identify whether a binary stream starts with the MAR345 magic bytes.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Non-empty tuple of format and endianness tags if recognized, otherwise ``()``.
        """
        magic = file.read(2)
        if magic == b"\x04\xd2":
            return "MAR345 Area Detector Image", "Big-Endian"
        if magic == b"\xd2\x04":
            return "MAR345 Area Detector Image", "Little-Endian"
        return ()

    @classmethod
    def parse_header_stream(
        cls,
        stream: BinaryIO,
        filename: str = "",
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Parse normalized header metadata from a MAR345 binary stream.

        :param stream: Open binary stream for a MAR345 Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Normalized Frame header metadata dictionary.
        """
        stream.seek(0)
        endian = _detect_mar345_endian(stream, tags=tags)
        info = unpack_specs(stream, HEADER_SPECS, endian)

        header_lines: list[str] = []
        line = ""
        while line.strip() != "END OF HEADER":
            raw_line = stream.readline()
            if not raw_line:
                break
            try:
                line = raw_line.decode("utf-8").strip()
            except UnicodeDecodeError:
                line = ""
            if line:
                header_lines.append(line)
        header_text = "\n".join(header_lines)

        keywords = parser.parse_text(HEADER_LEXICON, header_text)
        if keywords.get("phi_scan"):
            start_angle = keywords["start_phi"]
            delta_angle = keywords["end_phi"] - start_angle
        else:
            start_angle = keywords["start_omega"]
            delta_angle = keywords["end_omega"] - start_angle

        return {
            "format": "MAR345",
            "serial_number": str(keywords["scanner"]),
            "geometry": Geometry(),
            "sensor_thickness": 0.207,
            "filename": filename,
            "pixel_size": XYPair(info["pixel_size"][0] / 1000.0, info["pixel_size"][1] / 1000.0),
            "center": XYPair(*keywords["center"]),
            "size": XYPair(info["width"][0], info["width"][0]),
            "distance": info["distance"][0] / 1000.0,
            "two_theta": info["two_theta"][0] / 1000.0,
            "exposure": keywords["exposure"],
            "wavelength": keywords["wavelength"],
            "start_angle": start_angle,
            "delta_angle": delta_angle,
            "detector": keywords.get("detector", "MAR345").upper(),
            "cutoff_value": 65535 * 2,
            "overloads": info["overloads"][0],
            "average": keywords["average"],
            "maximum": keywords["maximum"],
            "sigma": keywords["sigma"],
            "minimum": keywords["minimum"],
        }

    def read_file(self, filename: Union[PathLike, str]) -> tuple[dict[str, Any], NDArray]:
        """Read normalized header metadata and pixel intensities from a MAR345 file.

        :param filename: Path to the MAR345 Frame file.
        :returns: Two-tuple of ``(header, data)``.
        """
        Img = import_pycbf("img").Img

        file_path = Path(filename)
        with open(file_path, "rb") as stream:
            header = self.parse_header_stream(stream, filename=file_path.name, tags=self.tags)
        img = Img.read_mar345(file_path)
        return header, img.image
