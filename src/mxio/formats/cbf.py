from __future__ import annotations

import ctypes as ct
import ctypes.util
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Optional, Union

import numpy
from numpy.typing import NDArray
from parsefire import parser

from mxio.dataset import FileSeriesDataSet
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


class ErrorType:
    FORMAT = 0x00000001
    ALLOC = 0x00000002
    ARGUMENT = 0x00000004
    ASCII = 0x00000008
    BINARY = 0x00000010
    BIT_COUNT = 0x00000020
    END_OF_DATA = 0x00000040
    FILE_CLOSE = 0x00000080
    FILE_OPEN = 0x00000100
    FILE_READ = 0x00000200
    FILE_SEEK = 0x00000400
    FILE_TELL = 0x00000800
    FILE_WRITE = 0x00001000
    IDENTICAL = 0x00002000
    NOT_FOUND = 0x00004000
    OVERFLOW = 0x00008000
    UNDEFINED = 0x00010000
    NOT_IMPLEMENTED = 0x00020000
    NO_COMPRESSION = 0x00040000


class Flags:
    PLAIN_HEADERS = 0x0001
    MIME_HEADERS = 0x0002
    MSG_NO_DIGEST = 0x0004
    MSG_DIGEST = 0x0008
    MSG_DIGEST_NOW = 0x0010
    MSG_DIGEST_WARN = 0x0020
    PAD_1K = 0x0020
    PAD_2K = 0x0040
    BYTE_OFFSET = 0x0070
    PAD_4K = 0x0080


ERROR_MESSAGES: dict[int, str] = {
    ErrorType.FORMAT: "Invalid File Format",
    ErrorType.ALLOC: "Memory Allocation Error",
    ErrorType.ARGUMENT: "Invalid function arguments",
    ErrorType.ASCII: "Value is ASCII (not binary)",
    ErrorType.BINARY: "Value is binary (not ASCII)",
    ErrorType.BIT_COUNT: "Expected number of bits does not match actual number written",
    ErrorType.END_OF_DATA: "End of data was reached before end of array",
    ErrorType.FILE_CLOSE: "File close error",
    ErrorType.FILE_OPEN: "File open error",
    ErrorType.FILE_READ: "File read error",
    ErrorType.FILE_SEEK: "File seek error",
    ErrorType.FILE_TELL: "File tell error",
    ErrorType.FILE_WRITE: "File write error",
    ErrorType.IDENTICAL: "Data block with identical name already exists",
    ErrorType.NOT_FOUND: "Data block/category/column/row does not exist",
    ErrorType.OVERFLOW: "Value overflow error. The value has been truncated",
    ErrorType.UNDEFINED: "Requested number is undefined",
    ErrorType.NOT_IMPLEMENTED: "Requested functionality is not implemented",
    ErrorType.NO_COMPRESSION: "No compression",
}

DATA_TYPES: dict[str, numpy.dtype] = {
    "unsigned 16-bit integer": numpy.dtype("u2"),
    "unsigned 32-bit integer": numpy.dtype("u4"),
    "signed 16-bit integer": numpy.dtype("i2"),
    "signed 32-bit integer": numpy.dtype("i4"),
    "unsigned 64-bit integer": numpy.dtype("i8"),
}

BYTE_ORDERING: dict[str, str] = {
    ">": "big",
    "<": "little",
    "=": sys.byteorder,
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
    """Raised when a cbflib C call returns an error status."""


def _decode_cbf_error(code: int) -> str:
    messages = [msg for bit, msg in ERROR_MESSAGES.items() if code & bit]
    return "; ".join(messages) if messages else f"Unknown CBF error (0x{code:x})"


def _check_cbf(code: int, action: str) -> None:
    if code != 0:
        raise CBFError(f"cbflib failed during {action}: {_decode_cbf_error(code)}")


# --- Pure in-process helpers ---


def parse_mime_header(stream: BinaryIO) -> dict[str, Any]:
    """Extract the ``--CIF-BINARY-FORMAT-SECTION--`` MIME key-value header from a stream."""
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
    """Parse mini-CBF text header (``SLS_1.0`` / ``PILATUS_1.2``) into normalized fields."""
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
    """Format an ``ImageFrame`` into a 4096-byte null-padded ``PILATUS_1.2`` mini-CBF header."""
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
    """Compute detector two-theta angle in degrees from detector axes and beam vector."""
    detector_norm = numpy.cross(geometry.detector[0], geometry.detector[1])
    cos_angle = float(numpy.clip(numpy.dot(detector_norm, geometry.beam), -1.0, 1.0))
    return float(numpy.degrees(numpy.arccos(cos_angle)))


# --- Lazy portable C-FFI adapter ---


class _CBFLibAdapter:
    """Lazily loaded ctypes adapter around ``pycbf``'s shared library and ``libc``."""

    def __init__(self) -> None:
        import pycbf

        self.cbflib = ct.cdll.LoadLibrary(pycbf._pycbf.__file__)
        libc_name = ctypes.util.find_library("c")
        if not libc_name:
            libc_name = "msvcrt" if sys.platform == "win32" else "libc.so.6"
        self.libc = ct.cdll.LoadLibrary(libc_name)
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        libc = self.libc
        libc.fopen.argtypes = [ct.c_char_p, ct.c_char_p]
        libc.fopen.restype = ct.c_void_p
        libc.fclose.argtypes = [ct.c_void_p]
        libc.fclose.restype = ct.c_int

        lib = self.cbflib
        lib.cbf_make_handle.argtypes = [ct.c_void_p]
        lib.cbf_free_handle.argtypes = [ct.c_void_p]
        lib.cbf_free_goniometer.argtypes = [ct.c_void_p]
        lib.cbf_free_detector.argtypes = [ct.c_void_p]
        lib.cbf_read_file.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        lib.cbf_read_widefile.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        lib.cbf_read_template.argtypes = [ct.c_void_p, ct.c_void_p]
        lib.cbf_write_file.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int
        ]
        lib.cbf_construct_goniometer.argtypes = [ct.c_void_p, ct.c_void_p]
        lib.cbf_construct_detector.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint]
        lib.cbf_require_reference_detector.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint]
        lib.cbf_get_wavelength.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double)]
        lib.cbf_get_integration_time.argtypes = [ct.c_void_p, ct.c_uint, ct.POINTER(ct.c_double)]
        lib.cbf_get_rotation_range.argtypes = [
            ct.c_void_p, ct.c_uint, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)
        ]
        lib.cbf_get_pixel_size.argtypes = [
            ct.c_void_p, ct.c_uint, ct.c_int, ct.POINTER(ct.c_double)
        ]
        lib.cbf_get_detector_distance.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double)]
        lib.cbf_get_detector_id.argtypes = [ct.c_void_p, ct.c_uint, ct.c_void_p]
        lib.cbf_select_datablock.argtypes = [ct.c_void_p, ct.c_uint]
        lib.cbf_find_category.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.cbf_find_column.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.cbf_get_value.argtypes = [ct.c_void_p, ct.c_void_p]
        lib.cbf_get_overload.argtypes = [ct.c_void_p, ct.c_uint, ct.POINTER(ct.c_double)]
        lib.cbf_new_datablock.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.cbf_new_category.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.cbf_new_column.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.cbf_set_value.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.cbf_get_beam_center.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        lib.cbf_get_detector_axis_slow.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)
        ]
        lib.cbf_get_detector_axis_fast.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)
        ]
        lib.cbf_get_rotation_axis.argtypes = [
            ct.c_void_p, ct.c_uint, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)
        ]
        lib.cbf_get_image.argtypes = [
            ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_size_t, ct.c_size_t
        ]
        lib.cbf_get_integerarray.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_int), ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_size_t, ct.POINTER(ct.c_size_t)
        ]
        lib.cbf_set_integerarray_wdims.argtypes = [
            ct.c_void_p, ct.c_uint, ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_size_t,
            ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t,
        ]

    @contextmanager
    def open_read(self, file_path: Path) -> Iterator[tuple[ct.c_void_p, ct.c_void_p, ct.c_void_p]]:
        handle = ct.c_void_p()
        goniometer = ct.c_void_p()
        detector = ct.c_void_p()
        file_ptr = None
        handle_owns_file = False

        _check_cbf(self.cbflib.cbf_make_handle(ct.byref(handle)), "cbf_make_handle")
        try:
            file_ptr = self.libc.fopen(str(file_path).encode("utf-8"), b"rb")
            if not file_ptr:
                raise OSError(f"Failed to open CBF file for reading: {file_path}")
            # cbf_read_template takes ownership of file_ptr and closes it in cbf_free_handle
            handle_owns_file = True
            _check_cbf(self.cbflib.cbf_read_template(handle, file_ptr), "cbf_read_template")
            self.cbflib.cbf_construct_goniometer(handle, ct.byref(goniometer))
            self.cbflib.cbf_require_reference_detector(handle, ct.byref(detector), 0)
            yield handle, goniometer, detector
        finally:
            if goniometer.value:
                self.cbflib.cbf_free_goniometer(goniometer)
            if detector.value:
                self.cbflib.cbf_free_detector(detector)
            if handle.value:
                self.cbflib.cbf_free_handle(handle)
            if file_ptr and not handle_owns_file:
                self.libc.fclose(file_ptr)

    @contextmanager
    def open_write(self, file_path: Path) -> Iterator[tuple[ct.c_void_p, ct.c_void_p]]:
        handle = ct.c_void_p()
        file_ptr = None
        _check_cbf(self.cbflib.cbf_make_handle(ct.byref(handle)), "cbf_make_handle")
        try:
            file_ptr = self.libc.fopen(str(file_path).encode("utf-8"), b"wb")
            if not file_ptr:
                raise OSError(f"Failed to open CBF file for writing: {file_path}")
            yield handle, file_ptr
        finally:
            if handle.value:
                self.cbflib.cbf_free_handle(handle)
            # cbf_write_file with is_readable=1 does NOT close file_ptr on free; close safely?
            # Note: cbflib's cbf_write_file closes file_ptr when is_readable=1 only via cbf_free_handle if attached.
            # To avoid double-close, we pass is_readable=0 in write_frame and close explicitly here.
            if file_ptr:
                self.libc.fclose(file_ptr)


_ADAPTER: Optional[_CBFLibAdapter] = None


def _get_adapter() -> _CBFLibAdapter:
    global _ADAPTER
    if _ADAPTER is None:
        _ADAPTER = _CBFLibAdapter()
    return _ADAPTER


def _read_cbf_header_from_handle(
    adapter: _CBFLibAdapter,
    handle: ct.c_void_p,
    goniometer: ct.c_void_p,
    detector: ct.c_void_p,
    mime_header: dict[str, Any],
    filename: str,
) -> dict[str, Any]:
    lib = adapter.cbflib
    header: dict[str, Any] = {
        "format": "CBF",
        "two_theta": 0.0,
        "filename": filename,
    }

    wavelength = ct.c_double(1.0)
    lib.cbf_get_wavelength(handle, ct.byref(wavelength))
    header["wavelength"] = wavelength.value

    x_size = mime_header.get("X-Binary-Size-Fastest-Dimension", 0)
    y_size = mime_header.get("X-Binary-Size-Second-Dimension", 0)
    header["size"] = XYPair(x_size, y_size)

    pixel_size = ct.c_double(0.1)
    lib.cbf_get_pixel_size(handle, 0, 1, ct.byref(pixel_size))
    header["pixel_size"] = XYPair(pixel_size.value, pixel_size.value)

    distance = ct.c_double(250.0)
    if detector.value:
        lib.cbf_get_detector_distance(detector, ct.byref(distance))
    header["distance"] = distance.value

    x_center, y_center = ct.c_double(0.0), ct.c_double(0.0)
    ix, iy = ct.c_double(x_size / 2.0), ct.c_double(y_size / 2.0)
    if detector.value:
        lib.cbf_get_beam_center(
            detector, ct.byref(ix), ct.byref(iy), ct.byref(x_center), ct.byref(y_center)
        )
    header["center"] = XYPair(ix.value, iy.value)

    exposure = ct.c_double(0.0)
    lib.cbf_get_integration_time(handle, 0, ct.byref(exposure))
    header["exposure"] = exposure.value

    start_angle, delta_angle = ct.c_double(0.0), ct.c_double(0.0)
    if goniometer.value:
        lib.cbf_get_rotation_range(goniometer, 0, ct.byref(start_angle), ct.byref(delta_angle))
    header["start_angle"] = start_angle.value
    header["delta_angle"] = delta_angle.value

    ovl = ct.c_double(0.0)
    lib.cbf_get_overload(handle, 0, ct.byref(ovl))
    header["cutoff_value"] = ovl.value

    gonio_x, gonio_y, gonio_z = ct.c_double(1.0), ct.c_double(0.0), ct.c_double(0.0)
    xaxis_x, xaxis_y, xaxis_z = ct.c_double(1.0), ct.c_double(0.0), ct.c_double(0.0)
    yaxis_x, yaxis_y, yaxis_z = ct.c_double(0.0), ct.c_double(1.0), ct.c_double(0.0)
    if detector.value:
        lib.cbf_get_detector_axis_fast(detector, ct.byref(xaxis_x), ct.byref(xaxis_y), ct.byref(xaxis_z))
        lib.cbf_get_detector_axis_slow(detector, ct.byref(yaxis_x), ct.byref(yaxis_y), ct.byref(yaxis_z))
    if goniometer.value:
        lib.cbf_get_rotation_axis(
            goniometer, 0, ct.byref(gonio_x), ct.byref(gonio_y), ct.byref(gonio_z)
        )

    geometry = Geometry(
        detector=(
            (xaxis_x.value, xaxis_y.value, xaxis_z.value),
            (yaxis_x.value, yaxis_y.value, yaxis_z.value),
        ),
        goniometer=(gonio_x.value, gonio_y.value, gonio_z.value),
        beam=(0.0, 0.0, 1.0),
    )
    header["geometry"] = geometry
    header["two_theta"] = compute_two_theta(geometry)

    detector_name = ct.c_char_p()
    lib.cbf_get_detector_id(handle, 0, ct.byref(detector_name))
    header["detector"] = detector_name.value.decode("utf-8") if detector_name.value else "UNKNOWN"

    # Fall back to mini-CBF text header when full-CBF rotation/exposure metadata is absent
    if header["delta_angle"] == 0.0 and header["exposure"] == 0.0:
        mini_cbf_type = ct.c_char_p()
        mini_cbf_header = ct.c_char_p()
        status = lib.cbf_select_datablock(handle, ct.c_uint(0))
        status |= lib.cbf_find_category(handle, b"array_data")
        status |= lib.cbf_find_column(handle, b"header_convention")
        status |= lib.cbf_get_value(handle, ct.byref(mini_cbf_type))
        status |= lib.cbf_find_column(handle, b"header_contents")
        status |= lib.cbf_get_value(handle, ct.byref(mini_cbf_header))

        if status == 0 and mini_cbf_type.value and mini_cbf_header.value:
            mini_updates = parse_minicbf_header(
                mini_cbf_type.value.decode("utf-8"),
                mini_cbf_header.value.decode("utf-8", errors="replace"),
            )
            header.update(mini_updates)

    return header


def _read_cbf_pixels_from_handle(
    adapter: _CBFLibAdapter,
    handle: ct.c_void_p,
    header: dict[str, Any],
    mime_header: dict[str, Any],
) -> NDArray:
    lib = adapter.cbflib
    data_type = DATA_TYPES[mime_header.get("X-Binary-Element-Type", "signed 32-bit integer")]
    element_size = data_type.itemsize
    num_elements = header["size"].x * header["size"].y
    buf = ct.create_string_buffer(num_elements * element_size)

    status = lib.cbf_get_image(
        handle, 0, 0, ct.byref(buf), element_size, 1, header["size"].x, header["size"].y
    )
    if status != 0:
        status = lib.cbf_select_datablock(handle, ct.c_uint(0))
        status |= lib.cbf_find_category(handle, b"array_data")
        status |= lib.cbf_find_column(handle, b"data")
        binary_id = ct.c_int(mime_header.get("X-Binary-ID", 1))
        elements_read = ct.c_size_t()
        status |= lib.cbf_get_integerarray(
            handle,
            ct.byref(binary_id),
            ct.byref(buf),
            element_size,
            1,
            ct.c_size_t(num_elements),
            ct.byref(elements_read),
        )
        _check_cbf(status, "cbf_get_integerarray")

    return numpy.frombuffer(buf, dtype=data_type).reshape(header["size"].y, header["size"].x).copy()


class CBFDataSet(FileSeriesDataSet):
    """Reader/writer for full-CBF and mini-CBF diffraction images."""

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        magic = b"###CBF: "
        if file.read(len(magic)) == magic:
            return ("CBF Area Detector Image",)
        return ()

    @classmethod
    def save_frame(cls, file_path: Union[PathLike, str], frame: ImageFrame) -> None:
        if frame.data is None:
            raise ValueError("Cannot save ImageFrame with no pixel data")

        adapter = _get_adapter()
        lib = adapter.cbflib
        header_content = format_minicbf_header(frame)

        with adapter.open_write(Path(file_path)) as (cbf_data, file_pointer):
            _check_cbf(lib.cbf_new_datablock(cbf_data, b"image_1"), "cbf_new_datablock")
            _check_cbf(lib.cbf_new_category(cbf_data, b"array_data"), "cbf_new_category")
            _check_cbf(lib.cbf_new_column(cbf_data, b"header_convention"), "cbf_new_column")
            _check_cbf(lib.cbf_set_value(cbf_data, b"PILATUS_1.2"), "cbf_set_value")
            _check_cbf(lib.cbf_new_column(cbf_data, b"header_contents"), "cbf_new_column")
            _check_cbf(lib.cbf_set_value(cbf_data, header_content), "cbf_set_value")

            _check_cbf(lib.cbf_new_category(cbf_data, b"array_data"), "cbf_new_category")
            _check_cbf(lib.cbf_new_column(cbf_data, b"data"), "cbf_new_column")

            data_buf = ct.create_string_buffer(frame.data.tobytes())
            byte_order = f"{BYTE_ORDERING.get(frame.data.dtype.byteorder, 'little')}_endian".encode(
                "utf-8"
            )
            _check_cbf(
                lib.cbf_set_integerarray_wdims(
                    cbf_data,
                    Flags.BYTE_OFFSET,
                    1,
                    ct.byref(data_buf),
                    ct.c_size_t(frame.data.itemsize),
                    int(frame.data.dtype.kind == "i"),
                    frame.size.x * frame.size.y,
                    byte_order,
                    ct.c_size_t(frame.size.x),
                    ct.c_size_t(frame.size.y),
                    0,
                    0,
                ),
                "cbf_set_integerarray_wdims",
            )
            # Pass is_readable=0 so open_write's finally closes file_pointer cleanly
            _check_cbf(
                lib.cbf_write_file(
                    cbf_data,
                    file_pointer,
                    0,
                    0,
                    Flags.MSG_DIGEST | Flags.MIME_HEADERS | Flags.PAD_4K,
                    0,
                ),
                "cbf_write_file",
            )

    def read_file(self, filename: Union[PathLike, str]) -> tuple[dict[str, Any], NDArray]:
        file_path = Path(filename)
        with open(file_path, "rb") as stream:
            mime_header = parse_mime_header(stream)

        adapter = _get_adapter()
        with adapter.open_read(file_path) as (handle, goniometer, detector):
            header = _read_cbf_header_from_handle(
                adapter, handle, goniometer, detector, mime_header, file_path.name
            )
            data = _read_cbf_pixels_from_handle(adapter, handle, header, mime_header)
        return header, data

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
            mime_header = parse_mime_header(stream)

        adapter = _get_adapter()
        with adapter.open_read(target_path) as (handle, goniometer, detector):
            header = _read_cbf_header_from_handle(
                adapter, handle, goniometer, detector, mime_header, target_path.name
            )
        frame_obj = build_frame(header, data=None)
        result = asdict(frame_obj)
        result.pop("data", None)
        return result
