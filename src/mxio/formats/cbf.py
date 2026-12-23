"""CBF and mini-CBF X-ray diffraction frame reader and writer backed by ``pycbf``."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO, Optional, TypeVar, Union

import numpy
from numpy.typing import NDArray
from parsefire import parser

from mxio.dataset import FileSeriesDataSet
from mxio.formats._pycbf import import_pycbf
from mxio.sweep import find_sweep
from mxio.types import Geometry, ImageFrame, XYPair, build_frame

__all__ = [
    "CBFDataSet",
    "CBFError",
    "parse_mime_header",
    "parse_minicbf_header",
    "format_minicbf_header",
    "compute_two_theta",
]

_T = TypeVar("_T")

DATA_TYPES: dict[str, numpy.dtype] = {
    "unsigned 16-bit integer": numpy.dtype("u2"),
    "unsigned 32-bit integer": numpy.dtype("u4"),
    "signed 16-bit integer": numpy.dtype("i2"),
    "signed 32-bit integer": numpy.dtype("i4"),
    "unsigned 64-bit integer": numpy.dtype("u8"),
}

MIME_TOKENS: dict[str, type] = {
    "Content-Type": str,
    "Content-Transfer-Encoding": str,
    "Content-MD5": str,
    "X-Binary-Size": int,
    "X-Binary-ID": int,
    "X-Binary-Element-Type": str,
    "X-Binary-Element-Byte-Order": str,
    "X-Binary-Number-of-Elements": int,
    "X-Binary-Size-Fastest-Dimension": int,
    "X-Binary-Size-Second-Dimension": int,
    "X-Binary-Size-Third-Dimension": int,
    "X-Binary-Size-Padding": int,
}

HEADER_SPECS: dict[str, dict[str, list[str]]] = {
    "SLS_1.0": {
        "fields": [
            "# Detector: <str:detector> SN: <slug:serial_number>",
            "# Pixel_size <float:pixel_size> m x <float:pixel_size> m",
            "# Exposure_period <float:exposure> s",
            "# Count_cutoff <int:cutoff_value> counts",
            "# Wavelength <float:wavelength> A",
            "# Detector_distance <float:distance> m",
            "# Beam_xy (<float:center>, <float:center>) pixels",
            "# Start_angle <float:start_angle> deg",
            "# Angle_increment <float:delta_angle> deg.",
            "# Detector_2theta <float:two_theta> deg.",
            "# Silicon sensor, thickness <float:sensor_thickness> m",
        ]
    },
    "PILATUS_1.2": {
        "fields": [
            r"# Detector: <str:detector>, <slug:snl> <slug:serial_number>",
            "# Pixel_size <float:pixel_size> m x <float:pixel_size> m",
            "# Exposure_period <float:exposure> s",
            "# Count_cutoff <int:cutoff_value> counts",
            "# Wavelength <float:wavelength> A",
            "# Detector_distance <float:distance> m",
            "# Beam_xy (<float:center>, <float:center>) pixels",
            "# Start_angle <float:start_angle> deg",
            "# Angle_increment <float:delta_angle> deg.",
            "# Detector_2theta <float:two_theta> deg.",
            "# Silicon sensor, thickness <float:sensor_thickness>",
        ]
    },
}


class CBFError(RuntimeError):
    """Raised when a pycbf/CBFlib operation fails."""


def _try_cbf(fn: Callable[[], _T], default: _T) -> _T:
    try:
        return fn()
    except Exception:
        return default


# --- Pure in-process helpers ---


def parse_mime_header(stream: BinaryIO) -> dict[str, Any]:
    """Extract the ``--CIF-BINARY-FORMAT-SECTION--`` MIME header from a binary stream.

    :param stream: Binary stream positioned at or before the MIME section marker.
    :returns: Mapping of recognized MIME header keys to parsed values, or an empty
        mapping if no binary section marker is found.
    """
    kv_pattern = re.compile(r"^(.+?):\s+(.+)$")
    bin_start = re.compile(r"^--CIF-BINARY-FORMAT-SECTION--")
    mime_header: dict[str, Any] = {}

    bin_found = False
    for _ in range(512):
        raw = stream.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace")
        if bin_start.match(line):
            bin_found = True
            break

    if not bin_found:
        return mime_header

    while True:
        raw = stream.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace")
        if line.strip() == "":
            break
        match = kv_pattern.match(line)
        if match and match.group(1) in MIME_TOKENS:
            key = match.group(1)
            value = match.group(2).replace('"', "").strip()
            mime_header[key] = MIME_TOKENS[key](value)

    return mime_header


def parse_minicbf_header(convention: str, contents: str) -> dict[str, Any]:
    """Parse a mini-CBF text header into normalized frame metadata fields.

    Supports the ``SLS_1.0`` and ``PILATUS_1.2`` header conventions.

    :param convention: Header convention identifier from ``header_convention``.
    :param contents: Raw mini-CBF header text from ``header_contents``.
    :returns: Mapping of normalized metadata keys to parsed values, or an empty
        mapping if the convention is unsupported.
    """
    if convention == "XDS special" or convention not in HEADER_SPECS:
        return {}

    info = parser.parse_text(HEADER_SPECS[convention], contents)
    pixel_size = [v * 1000.0 for v in info["pixel_size"]]
    parsed: dict[str, Any] = {
        "detector": info["detector"].strip(),
        "pixel_size": XYPair(*pixel_size),
        "exposure": info["exposure"],
        "wavelength": info["wavelength"],
        "distance": info["distance"] * 1000.0,
        "center": XYPair(*info["center"]),
        "start_angle": info["start_angle"],
        "delta_angle": info["delta_angle"],
        "cutoff_value": info["cutoff_value"],
        "sensor_thickness": info["sensor_thickness"] * 1000.0,
    }
    if "serial_number" in info:
        parsed["serial_number"] = info["serial_number"]
    if "two_theta" in info:
        parsed["two_theta"] = round(info["two_theta"], 2)
    return parsed


def format_minicbf_header(frame: ImageFrame) -> bytes:
    """Format an ``ImageFrame`` into a 4096-byte null-padded ``PILATUS_1.2`` header.

    :param frame: Diffraction frame whose metadata will be serialized.
    :returns: UTF-8 encoded mini-CBF header padded with null bytes to at least 4096 bytes.
    """
    header_text = (
        f"\n"
        f"# Detector: {frame.detector}, S/N {frame.serial_number}\n"
        f"# Pixel_size {frame.pixel_size.x / 1000:0.4e} m x {frame.pixel_size.y / 1000:0.4e} m\n"
        f"# Silicon sensor, thickness {frame.sensor_thickness / 1000:0.6f} m\n"
        f"# Exposure_time {frame.exposure:0.7f} s\n"
        f"# Exposure_period {frame.exposure:0.7f} s\n"
        f"# Count_cutoff {frame.cutoff_value:0.0f} counts\n"
        f"# Wavelength {frame.wavelength:0.5f} A\n"
        f"# Flux 0.000000\n"
        f"# Filter_transmission 1.0000\n"
        f"# Detector_distance {frame.distance / 1000:0.5f} m\n"
        f"# Beam_xy ({frame.center.x:0.1f}, {frame.center.y:0.1f}) pixels\n"
        f"# Start_angle {frame.start_angle:0.4f} deg.\n"
        f"# Angle_increment {frame.delta_angle:0.4f} deg.\n"
        f"# Detector_2theta {frame.two_theta:0.4f} deg.\n"
    ).encode("utf-8")
    pad = max(0, 4096 - len(header_text))
    return header_text + pad * b"\0"


def compute_two_theta(geometry: Geometry) -> float:
    """Compute detector two-theta angle in degrees from detector axes and beam vector.

    :param geometry: Experimental geometry containing detector axes and incident beam vector.
    :returns: Detector two-theta angle in degrees.
    """
    detector_norm = numpy.cross(geometry.detector[0], geometry.detector[1])
    cos_angle = float(numpy.clip(numpy.dot(detector_norm, geometry.beam), -1.0, 1.0))
    return float(numpy.degrees(numpy.arccos(cos_angle)))


# --- pycbf handle helpers ---


@contextmanager
def _open_cbf_read(file_path: Path) -> Iterator[tuple[Any, Any, Any]]:
    pycbf = import_pycbf()

    if not file_path.exists():
        raise FileNotFoundError(f"CBF file not found: {file_path}")

    handle = pycbf.cbf_handle_struct()
    goniometer = None
    detector = None
    try:
        try:
            handle.read_template(str(file_path).encode("utf-8"))
        except Exception as exc:
            raise CBFError(f"pycbf failed during read_template: {exc}") from exc
        goniometer = _try_cbf(handle.construct_goniometer, None)
        detector = _try_cbf(lambda: handle.require_reference_detector(0), None)
        yield handle, goniometer, detector
    finally:
        # Release child structs before parent handle
        del detector, goniometer, handle


def _get_detector_id(handle: Any) -> str:
    try:
        handle.find_category(b"diffrn_detector")
        handle.find_column(b"id")
        raw = handle.get_value()
        if raw:
            return raw.decode("utf-8", errors="replace")
    except Exception:
        pass
    try:
        raw = handle.get_element_id(0)
        if raw:
            return raw.decode("utf-8", errors="replace")
    except Exception:
        pass
    return "UNKNOWN"


def _read_cbf_header_from_handle(
    handle: Any,
    goniometer: Any,
    detector: Any,
    mime_header: dict[str, Any],
    filename: str,
) -> dict[str, Any]:
    header: dict[str, Any] = {
        "format": "CBF",
        "two_theta": 0.0,
        "filename": filename,
    }

    header["wavelength"] = float(_try_cbf(handle.get_wavelength, 1.0))

    x_size = mime_header.get("X-Binary-Size-Fastest-Dimension", 0)
    y_size = mime_header.get("X-Binary-Size-Second-Dimension", 0)
    if x_size == 0 or y_size == 0:
        img_size = _try_cbf(lambda: handle.get_image_size(0), None)
        if img_size is not None:
            y_size, x_size = int(img_size[0]), int(img_size[1])
    header["size"] = XYPair(x_size, y_size)

    px_x = float(_try_cbf(lambda: handle.get_pixel_size(0, 1), 0.1))
    px_y = float(_try_cbf(lambda: handle.get_pixel_size(0, 2), px_x))
    header["pixel_size"] = XYPair(px_x, px_y)

    distance = 250.0
    if detector is not None:
        distance = float(_try_cbf(detector.get_detector_distance, 250.0))
    header["distance"] = distance

    ix, iy = x_size / 2.0, y_size / 2.0
    if detector is not None:
        beam_center = _try_cbf(detector.get_beam_center, None)
        if beam_center is not None:
            ix, iy = float(beam_center[0]), float(beam_center[1])
    header["center"] = XYPair(ix, iy)

    header["exposure"] = float(_try_cbf(handle.get_integration_time, 0.0))

    start_angle, delta_angle = 0.0, 0.0
    if goniometer is not None:
        rot_range = _try_cbf(goniometer.get_rotation_range, None)
        if rot_range is not None:
            start_angle, delta_angle = float(rot_range[0]), float(rot_range[1])
    header["start_angle"] = start_angle
    header["delta_angle"] = delta_angle

    header["cutoff_value"] = float(_try_cbf(lambda: handle.get_overload(0), 0.0))

    fast_axis = (1.0, 0.0, 0.0)
    slow_axis = (0.0, 1.0, 0.0)
    gonio_axis = (1.0, 0.0, 0.0)
    if detector is not None:
        fast = _try_cbf(detector.get_detector_axis_fast, None)
        if fast is not None:
            fast_axis = (float(fast[0]), float(fast[1]), float(fast[2]))
        slow = _try_cbf(detector.get_detector_axis_slow, None)
        if slow is not None:
            slow_axis = (float(slow[0]), float(slow[1]), float(slow[2]))
    if goniometer is not None:
        rot = _try_cbf(goniometer.get_rotation_axis, None)
        if rot is not None:
            gonio_axis = (float(rot[0]), float(rot[1]), float(rot[2]))

    geometry = Geometry(
        detector=(fast_axis, slow_axis),
        goniometer=gonio_axis,
        beam=(0.0, 0.0, 1.0),
    )
    header["geometry"] = geometry
    header["two_theta"] = compute_two_theta(geometry)
    header["detector"] = _get_detector_id(handle)

    # Fall back to mini-CBF text header when full-CBF rotation/exposure metadata is absent
    if header["delta_angle"] == 0.0 and header["exposure"] == 0.0:
        try:
            handle.select_datablock(0)
            handle.find_category(b"array_data")
            handle.find_column(b"header_convention")
            mini_cbf_type = handle.get_value()
            handle.find_column(b"header_contents")
            mini_cbf_header = handle.get_value()
            if mini_cbf_type and mini_cbf_header:
                mini_updates = parse_minicbf_header(
                    mini_cbf_type.decode("utf-8"),
                    mini_cbf_header.decode("utf-8", errors="replace"),
                )
                header.update(mini_updates)
        except Exception:
            pass

    return header


def _read_cbf_pixels_from_handle(
    handle: Any,
    header: dict[str, Any],
    mime_header: dict[str, Any],
) -> NDArray:
    nx = int(header["size"].x)
    ny = int(header["size"].y)
    fallback_dtype = DATA_TYPES[mime_header.get("X-Binary-Element-Type", "signed 32-bit integer")]

    try:
        handle.select_datablock(0)
        handle.find_category(b"array_data")
        handle.find_column(b"data")
        params = handle.get_integerarrayparameters_wdims()
        elsize, elsigned = int(params[2]), int(params[3])
        dimfast, dimmid = int(params[9]), int(params[10])
        dtype = numpy.dtype(f"{'i' if elsigned else 'u'}{elsize}")
        raw = handle.get_integerarray_as_string()
        shape = (dimmid or ny, dimfast or nx)
        return numpy.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    except Exception:
        pass

    try:
        raw = handle.get_image_as_string(
            0, fallback_dtype.itemsize, int(fallback_dtype.kind == "i"), ny, nx
        )
        return numpy.frombuffer(raw, dtype=fallback_dtype).reshape(ny, nx).copy()
    except Exception as exc:
        raise CBFError(f"pycbf failed reading pixel array: {exc}") from exc


class CBFDataSet(FileSeriesDataSet):
    """Reader and writer for full-CBF and mini-CBF diffraction frames."""

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Identify whether a binary stream starts with the CBF magic prefix.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with the stream.
        :returns: Non-empty tuple of descriptive format tags if recognized, otherwise
            an empty tuple.
        """
        magic = b"###CBF: "
        if file.read(len(magic)) == magic:
            return ("CBF Area Detector Image",)
        return ()

    @classmethod
    def save_frame(cls, file_path: Union[PathLike, str], frame: ImageFrame) -> None:
        """Write a single ``ImageFrame`` to disk as a byte-offset compressed mini-CBF file.

        :param file_path: Destination path for the written CBF file.
        :param frame: Diffraction frame containing metadata and pixel data to save.
        :raises ValueError: If ``frame.data`` is ``None``.
        :raises CBFError: If ``pycbf`` fails while encoding or writing the file.
        """
        if frame.data is None:
            raise ValueError("Cannot save ImageFrame with no pixel data")

        pycbf = import_pycbf()

        header_content = format_minicbf_header(frame)
        arr = numpy.ascontiguousarray(frame.data)
        if arr.dtype.byteorder not in ("=", "|"):
            arr = arr.astype(arr.dtype.newbyteorder("="))
        byte_order = pycbf.get_local_integer_byte_order()

        handle = pycbf.cbf_handle_struct()
        try:
            handle.new_datablock(b"image_1")
            handle.new_category(b"array_data")
            handle.new_column(b"header_convention")
            handle.set_value(b"PILATUS_1.2")
            handle.new_column(b"header_contents")
            handle.set_value(header_content)

            handle.new_category(b"array_data")
            handle.new_column(b"data")
            handle.set_integerarray_wdims_fs(
                pycbf.CBF_BYTE_OFFSET,
                1,
                arr.tobytes(),
                arr.itemsize,
                int(arr.dtype.kind == "i"),
                arr.size,
                byte_order,
                int(frame.size.x),
                int(frame.size.y),
                1,
                0,
            )
            handle.write_file(
                str(Path(file_path)).encode("utf-8"),
                pycbf.CBF,
                pycbf.MSG_DIGEST | pycbf.MIME_HEADERS | pycbf.PAD_4K,
                pycbf.ENC_NONE,
            )
        except Exception as exc:
            raise CBFError(f"pycbf failed while saving {file_path}: {exc}") from exc
        finally:
            del handle

    def read_file(self, filename: Union[PathLike, str]) -> tuple[dict[str, Any], NDArray]:
        """Read normalized header metadata and pixel intensities from a CBF file.

        :param filename: Path to the CBF file to read.
        :returns: Two-tuple of ``(header, data)`` where ``header`` is a normalized
            metadata dictionary and ``data`` is a writable 2D pixel array.
        :raises FileNotFoundError: If ``filename`` does not exist.
        :raises CBFError: If ``pycbf`` fails while parsing the file or decoding pixels.
        """
        file_path = Path(filename)
        with open(file_path, "rb") as stream:
            mime_header = parse_mime_header(stream)

        with _open_cbf_read(file_path) as (handle, goniometer, detector):
            header = _read_cbf_header_from_handle(
                handle, goniometer, detector, mime_header, file_path.name
            )
            data = _read_cbf_pixels_from_handle(handle, header, mime_header)
        return header, data

    @classmethod
    def read_header_from_file(
        cls,
        file_path: Path,
        frame: Optional[int] = None,
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Read normalized header metadata from a CBF file without decoding pixel data.

        :param file_path: Path to the CBF file or a member of a CBF file series.
        :param frame: Optional frame index within the file series to inspect.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Serialized frame metadata dictionary excluding pixel data.
        :raises FileNotFoundError: If the target CBF file does not exist.
        :raises CBFError: If ``pycbf`` fails while reading the file header.
        """
        target_path = file_path
        if frame is not None:
            params = find_sweep(file_path)
            if params["pattern"]:
                target_path = file_path.parent / params["template"].format(field=frame)
        with open(target_path, "rb") as stream:
            mime_header = parse_mime_header(stream)

        with _open_cbf_read(target_path) as (handle, goniometer, detector):
            header = _read_cbf_header_from_handle(
                handle, goniometer, detector, mime_header, target_path.name
            )
        frame_obj = build_frame(header, data=None)
        result = asdict(frame_obj)
        result.pop("data", None)
        return result
