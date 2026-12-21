"""Bruker/Siemens SFRM (Format 86 and Format 100) diffraction Frame reader."""

from __future__ import annotations

import re
from typing import Any, BinaryIO, Optional

import numpy
from numpy.typing import NDArray

from mxio.dataset import FileSeriesDataSet
from mxio.types import Geometry, XYPair

__all__ = [
    "SFRMDataSet",
]

_FORMAT_MAGIC_RE = re.compile(rb"^FORMAT\s*:\s*(86|100)(?:\s|$)")
_MODEL_SN_RE = re.compile(r"\[([^\]]+)\]")

_PIXEL_DTYPES: dict[int, numpy.dtype] = {
    1: numpy.dtype("<u1"),
    2: numpy.dtype("<u2"),
    4: numpy.dtype("<u4"),
}

_UNDERFLOW_DTYPES: dict[int, numpy.dtype] = {
    1: numpy.dtype("<i1"),
    2: numpy.dtype("<i2"),
    4: numpy.dtype("<i4"),
}

# Bruker BISFrameFileFormats.pdf §A-8 fallback (Pix512PerCM, CmToGrid) ordered most-specific first
_DETTYPE_FALLBACKS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("CCD-PXL-2K", (56.02, 0.8)),
    ("CCD-PXL-ARR", (32.0, 0.4)),
    ("CCD-PXL-KAF1500", (51.2, 0.8)),
    ("CCD-PXL-L6500N", (32.0, 1.5)),
    ("CCD-PXL-L6500F", (32.0, 1.5)),
    ("CCD-PXL-L6000", (56.02, 0.3)),
    ("CCD-PXL-KAF2", (81.92, 0.8)),
    ("CCD-PXL-KAF", (81.92, 0.8)),
    ("CCD-PXL-MSPD", (81.92, 0.8)),
    ("CCD-PXL", (81.92, 0.8)),
    ("KAF", (81.92, 0.8)),
    ("MSPD", (81.92, 0.8)),
    ("CCD-LDI", (83.333, 0.8)),
    ("MULTIWIRE", (47.5, 2.0)),
)


def _parse_dettype(raw_dettype: str) -> tuple[str, float, float]:
    """Extract (detector_name, pix512percm, cm_to_grid) from a DETTYPE header value."""
    tokens = raw_dettype.split()
    detector = tokens[0] if tokens else "MULTIWIRE"

    pix512percm: Optional[float] = None
    cm_to_grid: Optional[float] = None

    # Check Version 8 named sub-mnemonics (PIXPERCM:<val>, CMTOGRID:<val>)
    for tok in tokens[1:]:
        upper = tok.upper()
        if upper.startswith("PIXPERCM:"):
            pix512percm = float(tok.split(":", 1)[1])
        elif upper.startswith("CMTOGRID:"):
            cm_to_grid = float(tok.split(":", 1)[1])

    # Check positional floats (Version 9+)
    if pix512percm is None and len(tokens) >= 2:
        try:
            pix512percm = float(tokens[1])
        except ValueError:
            pass
    if cm_to_grid is None and len(tokens) >= 3:
        try:
            cm_to_grid = float(tokens[2])
        except ValueError:
            pass

    if pix512percm is None or cm_to_grid is None:
        det_upper = detector.upper()
        fallback = (47.5, 2.0)  # MULTIWIRE default per Bruker §A-8
        for prefix, vals in _DETTYPE_FALLBACKS:
            if det_upper.startswith(prefix):
                fallback = vals
                break
        if pix512percm is None:
            pix512percm = fallback[0]
        if cm_to_grid is None:
            cm_to_grid = fallback[1]

    return detector, pix512percm, cm_to_grid


def _apply_format86_overflows(
    stream: BinaryIO, data: NDArray, fields: dict[str, str]
) -> None:
    noverfl_tokens = fields.get("NOVERFL", "0").split()
    n_over = int(noverfl_tokens[0]) if noverfl_tokens else 0
    if n_over <= 0:
        return

    expected_bytes = n_over * 16
    raw_table = stream.read(expected_bytes)
    if len(raw_table) < expected_bytes:
        raise ValueError(
            f"Truncated Format 86 overflow table: expected {expected_bytes} bytes, got {len(raw_table)}"
        )

    flat = data.ravel()
    total_pixels = flat.size
    for i in range(n_over):
        entry = raw_table[i * 16 : (i + 1) * 16].decode("ascii")
        val = int(entry[0:9])
        pos = int(entry[9:16])
        if pos < 0 or pos >= total_pixels:
            raise ValueError(
                f"Format 86 overflow pixel index out of range: {pos} (size={total_pixels})"
            )
        flat[pos] = val


def _padded16(n_bytes: int) -> int:
    return ((n_bytes + 15) // 16) * 16


def _read_table(stream: BinaryIO, count: int, dtype: numpy.dtype) -> NDArray:
    raw_bytes = count * dtype.itemsize
    padded = _padded16(raw_bytes)
    buf = stream.read(padded)
    if len(buf) < raw_bytes:
        raise ValueError(
            f"Truncated SFRM table: expected {raw_bytes} bytes, got {len(buf)}"
        )
    return numpy.frombuffer(buf[:raw_bytes], dtype=dtype).astype(numpy.int32)


def _baseline_offset(fields: dict[str, str], detector: str) -> int:
    nexp_tokens = fields.get("NEXP", "").split()
    if len(nexp_tokens) >= 3:
        return int(nexp_tokens[2])
    det = detector.upper()
    if det.startswith("CCD-PXL-2K"):
        return 64
    if det.startswith("CCD-PXL"):
        return 32
    return 0


def _replace_sentinel(
    data: NDArray, sentinel: int, values: NDArray, label: str
) -> None:
    mask = data == sentinel
    found = int(mask.sum())
    if found != values.size:
        raise ValueError(
            f"SFRM {label} count mismatch: header={values.size}, sentinels={found}"
        )
    data[mask] = values


def _apply_format100_tables(
    stream: BinaryIO,
    data: NDArray,
    fields: dict[str, str],
    detector: str,
    npixelb: list[int],
) -> None:
    bpp = npixelb[0]
    noverfl = [int(v) for v in fields.get("NOVERFL", "-1 0 0").split()]
    if len(noverfl) < 3:
        raise ValueError(f"Expected 3 NOVERFL values in Format 100, got: {noverfl!r}")
    n_under, n_over16, n_over32 = noverfl[0], noverfl[1], noverfl[2]

    under_vals: Optional[NDArray] = None
    if n_under > 0:
        if len(npixelb) < 2 or npixelb[1] not in _UNDERFLOW_DTYPES:
            underflow_bpp = npixelb[1] if len(npixelb) >= 2 else 0
            raise ValueError(f"Unsupported SFRM underflow width NPIXELB[1]: {underflow_bpp}")
        under_vals = _read_table(stream, n_under, _UNDERFLOW_DTYPES[npixelb[1]])

    over16_vals: Optional[NDArray] = None
    if n_over16 > 0:
        over16_vals = _read_table(stream, n_over16, numpy.dtype("<u2"))

    over32_vals: Optional[NDArray] = None
    if n_over32 > 0:
        over32_vals = _read_table(stream, n_over32, numpy.dtype("<u4"))

    if bpp == 1 and over16_vals is not None:
        _replace_sentinel(data, 255, over16_vals, "16-bit overflow")

    if bpp < 4 and over32_vals is not None:
        _replace_sentinel(data, 65535, over32_vals, "32-bit overflow")

    if n_under >= 0:
        under_mask = data == 0
        if int(under_mask.sum()) != n_under:
            raise ValueError(
                f"SFRM underflow count mismatch: header={n_under}, sentinels={int(under_mask.sum())}"
            )
        baseline = _baseline_offset(fields, detector)
        data[~under_mask] += baseline
        if under_vals is not None:
            data[under_mask] = under_vals


def _normalize_angle(angle: float) -> float:
    """Normalize an angle in degrees from [0, 360) into (-180.0, 180.0]."""
    normalized = ((angle + 180.0) % 360.0) - 180.0
    return 180.0 if normalized == -180.0 else normalized


def _rotate_vector(
    vec: tuple[float, float, float],
    axis: tuple[float, float, float],
    angle_deg: float,
) -> tuple[float, float, float]:
    """Rotate a 3D vector around a unit axis by angle_deg (right-hand rule)."""
    v = numpy.asarray(vec, dtype=float)
    k = numpy.asarray(axis, dtype=float)
    theta = float(numpy.radians(angle_deg))
    c = float(numpy.cos(theta))
    s = float(numpy.sin(theta))
    rotated = v * c + numpy.cross(k, v) * s + k * float(numpy.dot(k, v)) * (1.0 - c)
    return (float(rotated[0]), float(rotated[1]), float(rotated[2]))


def _build_sfrm_geometry(
    two_theta: float, axis: int, angles: list[float]
) -> Geometry:
    """Build detector Geometry and goniometer axis from SFRM header angles.

    The detector two-theta rotation axis is parallel to the vertical omega axis
    (0, 1, 0), so two-theta swings the detector horizontally along the fast axis.
    ANGLES is ordered [two_theta, omega, phi, chi] in degrees; AXIS is 1-based.
    """
    omega_axis = (0.0, 1.0, 0.0)
    two_theta_axis = omega_axis
    beam = (0.0, 0.0, 1.0)

    fast = _rotate_vector((1.0, 0.0, 0.0), two_theta_axis, -two_theta)
    slow = _rotate_vector((0.0, 1.0, 0.0), two_theta_axis, -two_theta)

    omega = _normalize_angle(angles[1]) if len(angles) >= 2 else 0.0
    chi = _normalize_angle(angles[3]) if len(angles) >= 4 else 0.0

    if axis in (1, 2):
        goniometer = omega_axis
    elif axis == 4:
        goniometer = _rotate_vector((0.0, 0.0, 1.0), omega_axis, omega)
    elif axis == 3:
        chi_axis = _rotate_vector((0.0, 0.0, 1.0), omega_axis, omega)
        goniometer = _rotate_vector(omega_axis, chi_axis, chi)
    else:
        goniometer = omega_axis

    return Geometry(
        detector=(fast, slow),
        goniometer=goniometer,
        beam=beam,
    )


def _transform_beam_center(
    center: XYPair,
    distance_mm: float,
    pixel_mm: float,
    geometry: Geometry,
) -> XYPair:
    """Project the zero-two-theta beam center onto the tilted detector plane."""
    fast = numpy.asarray(geometry.detector[0], dtype=float)
    slow = numpy.asarray(geometry.detector[1], dtype=float)
    beam = numpy.asarray(geometry.beam, dtype=float)
    normal = numpy.cross(fast, slow)

    denom = float(numpy.dot(beam, normal))
    if abs(denom) < 1e-12:
        return center

    hit = (distance_mm / denom) * beam
    dx_px = float(numpy.dot(hit, fast)) / pixel_mm
    dy_px = float(numpy.dot(hit, slow)) / pixel_mm
    return XYPair(center.x + dx_px, center.y + dy_px)


def _read_raw_header(stream: BinaryIO) -> tuple[dict[str, str], int]:
    """Read and parse the 80-char ASCII header records from an SFRM stream."""
    stream.seek(0)
    preamble = stream.read(240)
    if len(preamble) < 240:
        raise ValueError("Truncated SFRM header preamble")

    hdrblks_rec = preamble[160:240].decode("ascii", errors="replace")
    if not hdrblks_rec.startswith("HDRBLKS"):
        raise ValueError(f"Missing HDRBLKS record in SFRM header: {hdrblks_rec!r}")
    hdrblks = int(hdrblks_rec.split(":", 1)[1].strip().split()[0])
    if hdrblks <= 0:
        raise ValueError(f"Invalid HDRBLKS value: {hdrblks}")

    header_size = hdrblks * 512
    remaining = stream.read(header_size - 240)
    if len(remaining) < header_size - 240:
        raise ValueError(f"Truncated SFRM header: expected {header_size} bytes")

    header_bytes = preamble + remaining
    fields: dict[str, str] = {}
    for offset in range(0, header_size, 80):
        rec = header_bytes[offset : offset + 80]
        if not rec or rec[0] == 0x1A:
            break
        if len(rec) < 80:
            break
        text = rec.decode("ascii", errors="replace")
        if text.startswith("CFR:"):
            key, val = "CFR", text[4:].strip()
        elif ":" in text[:8]:
            key, val = text.split(":", 1)
            key = key.strip()
            val = val.strip()
        else:
            continue

        if key in fields:
            fields[key] = f"{fields[key]}\n{val}" if val else fields[key]
        else:
            fields[key] = val

    return fields, header_size


def _parse_sfrm_header(
    stream: BinaryIO, filename: str = ""
) -> tuple[dict[str, Any], dict[str, str], int, int]:
    fields, header_size = _read_raw_header(stream)

    fmt_num = int(fields.get("FORMAT", "0").split()[0])
    if fmt_num not in (86, 100):
        raise ValueError(f"Unsupported SFRM FORMAT: {fmt_num}")

    wordord = int(fields.get("WORDORD", "0").split()[0]) if fields.get("WORDORD") else 0
    longord = int(fields.get("LONGORD", "0").split()[0]) if fields.get("LONGORD") else 0
    if wordord != 0 or longord != 0:
        raise ValueError(
            f"Unsupported non-little-endian SFRM byte order: WORDORD={wordord}, LONGORD={longord}"
        )

    compres = fields.get("COMPRES", "none").strip()
    if compres and compres.lower() not in ["none", "0"]:
        raise ValueError(f"Unsupported SFRM COMPRES scheme: {compres!r}")

    nrows = int(fields["NROWS"].split()[0])
    ncols = int(fields["NCOLS"].split()[0])
    size = XYPair(ncols, nrows)

    detector, pix512percm, cm_to_grid = _parse_dettype(fields.get("DETTYPE", "MULTIWIRE"))
    pixel_mm = (10.0 / pix512percm) * (512.0 / nrows)

    dist_tokens = [float(v) for v in fields["DISTANC"].split()]
    distance_mm = 10.0 * dist_tokens[1] if len(dist_tokens) >= 2 else 10.0 * (dist_tokens[0] + cm_to_grid)

    center_vals = [float(v) for v in fields["CENTER"].split()]
    frame_type = fields.get("TYPE", "").upper()
    if len(center_vals) >= 4 and "UNWARP" in frame_type:
        cx, cy = center_vals[2], center_vals[3]
    else:
        cx, cy = center_vals[0], center_vals[1]
    center = XYPair(cx, size.y - cy)

    angles = [float(v) for v in fields.get("ANGLES", "0 0 0 0").split()]
    two_theta = _normalize_angle(angles[0]) if angles else 0.0

    axis = int(fields.get("AXIS", "2").split()[0])
    geometry = _build_sfrm_geometry(two_theta, axis, angles)
    center = _transform_beam_center(center, distance_mm, pixel_mm, geometry)
    if "START" in fields and fields["START"]:
        start_angle = float(fields["START"].split()[0])
    elif 1 <= axis <= len(angles):
        start_angle = angles[axis - 1]
    else:
        start_angle = 0.0

    if "INCREME" in fields and fields["INCREME"]:
        delta_angle = float(fields["INCREME"].split()[0])
    elif "RANGE" in fields and fields["RANGE"]:
        delta_angle = float(fields["RANGE"].split()[0])
    else:
        delta_angle = 0.0

    wavelength = float(fields["WAVELEN"].split()[0])

    version = int(fields.get("VERSION", "0").split()[0]) if fields.get("VERSION") else 0
    cumulat = float(fields.get("CUMULAT", "0").split()[0]) if fields.get("CUMULAT") else 0.0
    elapsda = [float(v) for v in fields.get("ELAPSDA", "0").split()]
    nexp_vals = [int(v) for v in fields.get("NEXP", "1").split()]
    if version == 5 and elapsda:
        exposure = elapsda[0]
    elif cumulat > 0.0:
        exposure = cumulat
    elif elapsda:
        exposure = elapsda[-1] * (nexp_vals[0] if nexp_vals else 1)
    else:
        exposure = 0.0

    autorng = [float(v) for v in fields.get("AUTORNG", "").split()]
    ccdparm = [float(v) for v in fields.get("CCDPARM", "").split()]
    if len(autorng) >= 5 and autorng[4] > 0.0:
        cutoff_value = autorng[4]
    elif len(ccdparm) >= 5 and ccdparm[4] > 0.0:
        cutoff_value = ccdparm[4]
    else:
        cutoff_value = 65535.0

    header: dict[str, Any] = {
        "format": "SFRM",
        "filename": filename,
        "detector": detector,
        "size": size,
        "pixel_size": XYPair(pixel_mm, pixel_mm),
        "distance": distance_mm,
        "center": center,
        "wavelength": wavelength,
        "two_theta": two_theta,
        "geometry": geometry,
        "start_angle": start_angle,
        "delta_angle": delta_angle,
        "exposure": exposure,
        "cutoff_value": cutoff_value,
    }

    model = fields.get("MODEL", "")
    sn_match = _MODEL_SN_RE.search(model)
    if sn_match:
        header["serial_number"] = sn_match.group(1).strip()

    return header, fields, header_size, fmt_num


class SFRMDataSet(FileSeriesDataSet):
    """Reader for Bruker/Siemens SFRM (Format 100 and Format 86) diffraction Frames."""

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Identify whether a binary stream starts with an SFRM ``FORMAT`` record.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Non-empty tuple of descriptive format tags if recognized, otherwise ``()``.
        """
        head = file.read(80)
        match = _FORMAT_MAGIC_RE.match(head)
        if match:
            fmt = match.group(1).decode("ascii")
            return (f"Bruker/Siemens SFRM Format {fmt}",)
        return ()

    @classmethod
    def parse_header_stream(
        cls,
        stream: BinaryIO,
        filename: str = "",
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Parse normalized header metadata from an SFRM binary stream.

        :param stream: Open binary stream for an SFRM Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Normalized Frame header metadata dictionary.
        :raises ValueError: If the header is truncated or uses an unsupported format,
            byte order, or compression scheme.
        """
        header, _, _, _ = _parse_sfrm_header(stream, filename=filename)
        return header

    def read_stream(
        self, stream: BinaryIO, filename: str = ""
    ) -> tuple[dict[str, Any], NDArray]:
        """Read normalized header metadata and decoded int32 pixel array from an SFRM stream.

        :param stream: Open binary stream for an SFRM Frame.
        :param filename: Optional filename recorded in the returned header metadata.
        :returns: Two-tuple of ``(header, data)``.
        :raises ValueError: If the header, pixel buffer, or overflow/underflow tables are
            truncated, inconsistent, or unsupported.
        """
        header, fields, header_size, fmt_num = _parse_sfrm_header(stream, filename=filename)
        npixelb = [int(v) for v in fields["NPIXELB"].split()]
        bpp = npixelb[0]
        if bpp not in _PIXEL_DTYPES:
            raise ValueError(f"Unsupported SFRM NPIXELB pixel width: {bpp}")

        size: XYPair = header["size"]
        pixel_bytes = int(size.x) * int(size.y) * bpp
        stream.seek(header_size)
        raw = stream.read(pixel_bytes)
        if len(raw) < pixel_bytes:
            raise ValueError(
                f"Truncated SFRM pixel data: expected {pixel_bytes} bytes, got {len(raw)}"
            )

        data = numpy.frombuffer(raw, dtype=_PIXEL_DTYPES[bpp]).reshape(
            int(size.y), int(size.x)
        ).astype(numpy.int32)

        if fmt_num == 100:
            _apply_format100_tables(stream, data, fields, header["detector"], npixelb)
        elif fmt_num == 86:
            _apply_format86_overflows(stream, data, fields)

        return header, data
