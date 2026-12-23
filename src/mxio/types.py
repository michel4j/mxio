"""Core data types, geometry models, and Frame construction helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TypedDict, Union

import numpy
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "UnknownDataFormat",
    "XYPair",
    "Geometry",
    "HeaderAttrs",
    "ImageFrame",
    "DataSetAttrs",
    "SIGNED_PIXEL_DTYPES",
    "default_geometry",
    "compute_frame_stats",
    "build_frame",
    "coerce_pixel_mask_uint32",
]


SIGNED_PIXEL_DTYPES: dict[str, numpy.dtype] = {
    "uint16": numpy.dtype(numpy.int16),
    "uint32": numpy.dtype(numpy.int32),
    "uint64": numpy.dtype(numpy.int64),
    "int32": numpy.dtype(numpy.int32),
    "int64": numpy.dtype(numpy.int32),
}


class UnknownDataFormat(Exception):
    """Raised when no registered format plugin recognizes a file."""


@dataclass
class XYPair:
    """Two-dimensional ``(x, y)`` coordinate or dimension pair."""

    x: Union[int, float]
    y: Union[int, float]


@dataclass
class Geometry:
    """Experimental detector, goniometer, incident beam, and polarization vectors."""

    detector: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )
    goniometer: tuple[float, float, float] = (1.0, 0.0, 0.0)
    beam: tuple[float, float, float] = (0.0, 0.0, 1.0)
    polarization: tuple[float, float, float] = (0.0, 1.0, 0.0)


class HeaderAttrs(TypedDict, total=False):
    """Typed dictionary describing normalized Frame header attributes."""

    detector: str
    serial_number: str
    format: str
    filename: str
    pixel_size: XYPair
    center: XYPair
    size: XYPair
    distance: float
    two_theta: float
    exposure: float
    wavelength: float
    start_angle: float
    delta_angle: float
    cutoff_value: float
    geometry: Geometry
    maximum: float
    minimum: float
    sigma: float
    average: float
    overloads: int
    sensor_thickness: float


@dataclass
class ImageFrame:
    """Single diffraction Frame combining header metadata, geometry, and pixel array."""

    detector: str
    format: str
    filename: str
    pixel_size: XYPair
    center: XYPair
    size: XYPair
    distance: float
    two_theta: float
    exposure: float
    wavelength: float
    start_angle: float
    delta_angle: float
    cutoff_value: float = field(repr=False)
    geometry: Geometry = field(repr=False)
    serial_number: str = field(repr=False, default="00-000")
    maximum: Optional[float] = field(repr=False, default=0.0)
    minimum: Optional[float] = field(repr=False, default=0.0)
    average: Optional[float] = field(repr=False, default=0.0)
    sigma: Optional[float] = field(repr=False, default=1.0)
    overloads: Optional[int] = field(repr=False, default=0)
    sensor_thickness: Optional[float] = field(repr=False, default=0.0)
    data: Optional[NDArray] = field(repr=False, default=None)


class DataSetAttrs(TypedDict):
    """Typed dictionary of metadata attributes used to initialize a :class:`DataSet`."""

    name: str
    directory: Optional[Path]
    template: str
    index: int
    series: ArrayLike
    identifier: str


def default_geometry(two_theta: float) -> Geometry:
    """Build default detector geometry for a given two-theta angle.

    :param two_theta: Detector two-theta angle in degrees.
    :returns: :class:`Geometry` with detector slow axis tilted by ``two_theta``.
    """
    two_theta_radians = float(numpy.radians(two_theta))
    return Geometry(
        detector=(
            (1.0, 0.0, 0.0),
            (0.0, float(numpy.cos(two_theta_radians)), float(-numpy.sin(two_theta_radians))),
        ),
        beam=(0.0, 0.0, 1.0),
        goniometer=(1.0, 0.0, 0.0),
    )


def compute_frame_stats(data: NDArray, cutoff_value: float) -> dict[str, Any]:
    """Compute quadrant intensity statistics and full-Frame overload count.

    :param data: Two-dimensional pixel intensity array.
    :param cutoff_value: Intensity threshold at or above which pixels count as overloads.
    :returns: Mapping containing ``"maximum"``, ``"average"``, ``"minimum"``, ``"sigma"``,
        and ``"overloads"``.
    """
    h, w = data.shape[0] // 2, data.shape[1] // 2
    quadrant_data = data[:h, :w] if (h > 0 and w > 0) else data
    mask = quadrant_data >= 0
    stats_data = quadrant_data[mask] if mask.sum() > 0 else quadrant_data

    average = float(stats_data.mean())
    maximum = float(stats_data.max())
    minimum = float(stats_data.min())
    residuals = (stats_data - average).ravel()
    sigma = float(numpy.sqrt(numpy.dot(residuals, residuals) / stats_data.size))
    overloads = int((data >= cutoff_value).sum())

    return {
        "maximum": maximum,
        "average": average,
        "minimum": minimum,
        "sigma": sigma,
        "overloads": overloads,
    }


def build_frame(header: Mapping[str, Any], data: Optional[NDArray] = None) -> ImageFrame:
    """Construct an :class:`ImageFrame`, filling default geometry and missing pixel statistics.

    :param header: Mapping of normalized Frame header fields.
    :param data: Optional 2D pixel intensity array for the Frame.
    :returns: Populated :class:`ImageFrame` instance.
    """
    attrs = dict(header)
    if "geometry" not in attrs:
        attrs["geometry"] = default_geometry(attrs["two_theta"])

    if data is not None and any(
        key not in attrs for key in ("average", "minimum", "maximum", "overloads", "sigma")
    ):
        attrs.update(compute_frame_stats(data, attrs["cutoff_value"]))

    return ImageFrame(**attrs, data=data)


def coerce_pixel_mask_uint32(arr: NDArray) -> NDArray[numpy.uint32]:
    """Coerce a ``bool`` or integer pixel mask array to ``uint32``."""
    if arr.dtype == numpy.bool_:
        return numpy.where(arr, numpy.uint32(0x2), numpy.uint32(0))
    if arr.dtype.kind in ("i", "u"):
        if arr.size > 0:
            if arr.dtype.kind == "i" and int(arr.min()) < 0:
                raise ValueError("pixel_mask contains negative values")
            if arr.dtype.itemsize > 4 and int(arr.max()) > 0xFFFFFFFF:
                raise ValueError("pixel_mask contains values exceeding uint32 range")
        return arr.astype(numpy.uint32, copy=False)
    raise ValueError(f"Unsupported pixel_mask dtype {arr.dtype!r}; expected bool or integer")
