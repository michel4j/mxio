"""Eiger HDF5 and NXmx multi-Frame Container reader and writer."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

import h5py
import hdf5plugin
import numpy
from numpy.typing import NDArray

from mxio.dataset import ContainerDataSet, DataSet
from mxio.sweep import compress_sweeps, split_frame_path
from mxio.types import (
    Geometry,
    ImageFrame,
    SIGNED_PIXEL_DTYPES,
    XYPair,
    build_frame,
    coerce_pixel_mask_uint32,
)

logger = logging.getLogger(__name__)

__all__ = [
    "HDF5DataSet",
    "HDF5Schema",
    "EIGER_HDF5_SCHEMA",
    "NXMX_SCHEMA",
    "hdf5_file_parts",
    "CONVERTERS",
    "NUMBER_FORMATS",
]

NUMBER_FORMATS = SIGNED_PIXEL_DTYPES
HDF5_MAGIC = b"\211HDF\r\n\032\n"


def _conv_str(v: Any) -> str:
    return v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)


def _conv_dist(v: Any) -> float:
    if isinstance(v, numpy.ndarray):
        return float(v.flat[0]) * 1000.0
    return float(v) * 1000.0


def _conv_two_theta(v: Any) -> float:
    if isinstance(v, numpy.ndarray):
        return float(v.flat[0])
    return float(v)


CONVERTERS: dict[str, Callable[[Any], Any]] = {
    "detector": _conv_str,
    "serial_number": _conv_str,
    "two_theta": _conv_two_theta,
    "pixel_size": lambda v: float(v) * 1000.0,
    "exposure": float,
    "wavelength": float,
    "distance": _conv_dist,
    "center": float,
    "cutoff_value": int,
    "sensor_thickness": lambda v: float(v) * 1000.0,
    "size": int,
}

BASE_HEADER_FIELDS: dict[str, Union[str, tuple[str, str]]] = {
    "detector": "/entry/instrument/detector/description",
    "two_theta": "/entry/instrument/detector/goniometer/two_theta",
    "pixel_size": (
        "/entry/instrument/detector/x_pixel_size",
        "/entry/instrument/detector/y_pixel_size",
    ),
    "exposure": "/entry/instrument/detector/count_time",
    "wavelength": "/entry/instrument/beam/incident_wavelength",
    "distance": "/entry/instrument/detector/detector_distance",
    "center": (
        "/entry/instrument/detector/beam_center_x",
        "/entry/instrument/detector/beam_center_y",
    ),
    "sensor_thickness": "/entry/instrument/detector/sensor_thickness",
    "size": (
        "/entry/instrument/detector/detectorSpecific/x_pixels_in_detector",
        "/entry/instrument/detector/detectorSpecific/y_pixels_in_detector",
    ),
}

ARRAY_FIELDS: tuple[str, ...] = ("two_theta", "omega", "chi", "phi", "kappa", "geometry")


@dataclass(frozen=True)
class HDF5Schema:
    """Declarative schema differences between Eiger HDF5 and NXmx containers."""

    format_name: str
    header_fields: dict[str, Union[str, tuple[str, str]]]
    oscillation_fields: dict[str, str]
    section_filter: Optional[re.Pattern[str]] = None


EIGER_HDF5_SCHEMA = HDF5Schema(
    format_name="HDF5",
    header_fields={
        **BASE_HEADER_FIELDS,
        "serial_number": "/entry/instrument/detector/detector_number",
        "cutoff_value": "/entry/instrument/detector/detectorSpecific/countrate_correction_count_cutoff",
    },
    oscillation_fields={
        "start": "/entry/sample/goniometer/{}",
        "delta": "/entry/sample/goniometer/{}_range_average",
    },
    section_filter=None,
)

NXMX_SCHEMA = HDF5Schema(
    format_name="NXmx",
    header_fields={
        **BASE_HEADER_FIELDS,
        "serial_number": "/entry/instrument/detector/serial_number",
        "cutoff_value": "/entry/instrument/detector/saturation_value",
    },
    oscillation_fields={
        "start": "/entry/sample/transformations/{}",
        "delta": "/entry/sample/transformations/{}_increment_set",
    },
    section_filter=re.compile(r"^data_\d{4,}$"),
)


def hdf5_file_parts(image_path: Union[PathLike, str]) -> tuple[int, str, Path]:
    """Split an HDF5 path or pseudo-path into ``(index, file_name, directory)``.

    :param image_path: Path to an HDF5/NXmx file or Container pseudo-path.
    :returns: Three-tuple of ``(frame_index, filename, parent_directory)``.
    """
    real_path, frame = split_frame_path(image_path)
    return (frame if frame is not None else 1), real_path.name, real_path.parent


def _resolve_master_info(
    directory: Path, reference: str, is_nxmx: bool
) -> tuple[str, str, str, str]:
    """Resolve ``(name, master_reference, template, glob)`` for an HDF5/NXmx container."""
    if is_nxmx:
        pattern = re.compile(
            r"^(?P<name>.+?)(?P<separator>[._-])?(?P<field>((data_)?\d{4,})|(master))?\.(?P<extension>\w+)$"
        )
    else:
        pattern = re.compile(
            r"^(?P<name>.+?)(?P<separator>[._-]?)(?P<field>((data_)?\d{4,})|(master))\.(?P<extension>\w+)$"
        )

    matched = pattern.match(reference)
    if matched:
        params = matched.groupdict()
        name = params["name"]
        sep = params["separator"] or ""
        ext = params["extension"]
        if is_nxmx:
            if ext.lower() == "nxs":
                sep = "_"
            candidate = f"{name}{sep}master.h5"
        else:
            candidate = f"{name}{sep}master.{ext}"

        if (directory / candidate).exists():
            master_ref = candidate
        else:
            master_ref = reference
        template = f"{master_ref}/{{field:>06}}"
        glob = master_ref.replace("master", "??????")
        return name, master_ref, template, glob

    name = Path(reference).stem
    return name, reference, f"{reference}/{{field:>06}}", reference


def _extract_field(
    h5file: h5py.File, field: str, array: bool = False, index: Union[slice, int, tuple] = ()
) -> Any:
    dataset = h5file[field]
    raw_value = dataset[index]
    if dataset.shape == () and array:
        raw_value = numpy.array([raw_value])
    return raw_value


def _parse_hdf5_header(
    h5file: h5py.File,
    reference: str,
    schema: HDF5Schema,
) -> tuple[dict[str, Any], NDArray]:
    """Parse static HDF5/NXmx header metadata and the per-frame start-angle array."""
    header: dict[str, Any] = {
        "filename": reference,
        "format": schema.format_name,
        "two_theta": 0.0,
    }

    for key, field in schema.header_fields.items():
        converter = CONVERTERS.get(key, lambda v: v)
        is_array = key in ARRAY_FIELDS
        try:
            if not isinstance(field, (tuple, list)):
                header[key] = converter(_extract_field(h5file, field, array=is_array))
            else:
                header[key] = tuple(
                    converter(_extract_field(h5file, sub_field, array=is_array))
                    for sub_field in field
                )
        except (ValueError, KeyError, TypeError):
            pass

    start_angles: NDArray = numpy.array([0.0], dtype=float)
    active_axis = "omega"
    for axis in ("omega", "phi", "chi", "kappa"):
        try:
            angles = _extract_field(
                h5file, schema.oscillation_fields["start"].format(axis), array=True
            )
            value_varies = len(angles) > 1 and bool(numpy.any(numpy.diff(angles) != 0))
            if len(angles) == 1 or value_varies:
                active_axis = axis
                start_angles = numpy.asarray(angles, dtype=float)
                delta = _extract_field(
                    h5file, schema.oscillation_fields["delta"].format(axis), array=True
                )
                header["start_angle"] = float(start_angles[0])
                header["delta_angle"] = float(numpy.asarray(delta).flat[0])
                break
        except KeyError:
            pass

    geometry = _parse_nxmx_geometry(h5file, schema, active_axis)
    if geometry is not None:
        header["geometry"] = geometry

    header["size"] = XYPair(*header["size"])
    header["pixel_size"] = XYPair(*header["pixel_size"])
    header["center"] = XYPair(*header["center"])
    return header, start_angles


def _to_mcstas(vec: tuple[float, float, float]) -> numpy.ndarray:
    """Convert an mxio vector to the NXmx McStas frame (negating x and y)."""
    return numpy.array([-float(vec[0]), -float(vec[1]), float(vec[2])], dtype=float)


def _from_mcstas(vec: Any) -> tuple[float, float, float]:
    """Convert an NXmx McStas-frame vector back to the mxio frame."""
    arr = numpy.asarray(vec, dtype=float).ravel()
    return (-float(arr[0]), -float(arr[1]), float(arr[2]))


def _parse_nxmx_geometry(
    h5file: h5py.File,
    schema: HDF5Schema,
    axis_name: str,
) -> Optional[Geometry]:
    """Read Geometry vectors from NXmx/HDF5 metadata if any are present."""
    found = False
    fast_vec: tuple[float, float, float] = (1.0, 0.0, 0.0)
    slow_vec: tuple[float, float, float] = (0.0, 1.0, 0.0)
    goniometer_vec: tuple[float, float, float] = (1.0, 0.0, 0.0)
    beam_vec: tuple[float, float, float] = (0.0, 0.0, 1.0)
    polarization_vec: tuple[float, float, float] = (0.0, 1.0, 0.0)

    module_path = "/entry/instrument/detector/module"
    if module_path in h5file:
        module = h5file[module_path]
        if "fast_pixel_direction" in module and "vector" in module["fast_pixel_direction"].attrs:
            fast_vec = _from_mcstas(module["fast_pixel_direction"].attrs["vector"])
            found = True
        if "slow_pixel_direction" in module and "vector" in module["slow_pixel_direction"].attrs:
            slow_vec = _from_mcstas(module["slow_pixel_direction"].attrs["vector"])
            found = True

    axis_path = schema.oscillation_fields["start"].format(axis_name)
    if axis_path in h5file and "vector" in h5file[axis_path].attrs:
        goniometer_vec = _from_mcstas(h5file[axis_path].attrs["vector"])
        found = True

    beam_path = "/entry/instrument/beam"
    if beam_path in h5file:
        beam_group = h5file[beam_path]
        if "direction" in beam_group:
            beam_vec = _from_mcstas(beam_group["direction"][()])
            found = True
        if "polarization" in beam_group:
            polarization_vec = _from_mcstas(beam_group["polarization"][()])
            found = True

    if not found:
        return None
    return Geometry(
        detector=(fast_vec, slow_vec),
        goniometer=goniometer_vec,
        beam=beam_vec,
        polarization=polarization_vec,
    )


def _select_schema(tags: tuple[str, ...]) -> HDF5Schema:
    return NXMX_SCHEMA if "NEXUS" in tags else EIGER_HDF5_SCHEMA


def _schema_by_name(name: str) -> HDF5Schema:
    normalized = name.lower()
    if normalized == "nxmx":
        return NXMX_SCHEMA
    if normalized == "hdf5":
        return EIGER_HDF5_SCHEMA
    raise ValueError(f"Unsupported schema {name!r}; expected 'nxmx' or 'hdf5'")


def _data_file_prefix(master_path: Path) -> str:
    """Derive chunk filename prefix from a master HDF5/NXmx path."""
    stem = master_path.stem
    for suffix in ("_master", "-master", ".master"):
        if stem.endswith(suffix):
            stripped = stem[: -len(suffix)]
            if stripped:
                return stripped
    return stem


def _compression_kwargs(
    compression: Optional[str], shape: tuple[int, int, int]
) -> dict[str, Any]:
    if compression is None:
        return {}
    if compression == "bitshuffle":
        return {
            **hdf5plugin.Bitshuffle(cname="lz4"),
            "chunks": (1, shape[1], shape[2]),
        }
    if compression == "gzip":
        return {
            "compression": "gzip",
            "chunks": (1, shape[1], shape[2]),
        }
    raise ValueError(
        f"Unsupported compression {compression!r}; expected 'bitshuffle', 'gzip', or None"
    )


def _write_chunk_file(
    chunk_path: Path,
    frames: list[ImageFrame],
    low_index: int,
    high_index: int,
    compression: Optional[str],
) -> None:
    arrays = [f.data for f in frames]
    if any(a is None for a in arrays):
        raise ValueError("Cannot save ImageFrame with no pixel data")
    stack = numpy.stack(arrays, axis=0)
    ds_kwargs = _compression_kwargs(compression, stack.shape)
    with h5py.File(chunk_path, "w") as chunk_file:
        data_group = chunk_file.create_group("/entry/data")
        data_group.attrs["NX_class"] = b"NXdata"
        ds = data_group.create_dataset("data", data=stack, **ds_kwargs)
        ds.attrs["image_nr_low"] = int(low_index)
        ds.attrs["image_nr_high"] = int(high_index)


_PIXEL_MASK_PATHS: tuple[str, ...] = (
    "/entry/instrument/detector/pixel_mask",
    "/entry/instrument/detector/detectorSpecific/pixel_mask",
)
_SIGNED_VIEW_FORMATS: tuple[str, ...] = ("HDF5", "NXmx", "Eiger Stream")


def _validate_pixel_mask_override(
    pixel_mask: Union[NDArray, bool],
) -> Union[bool, NDArray[numpy.uint32]]:
    """Validate an explicit ``pixel_mask`` override before touching the filesystem."""
    if isinstance(pixel_mask, bool):
        if pixel_mask:
            raise ValueError("pixel_mask=True is not supported; pass False or a 2D ndarray")
        return False
    if not isinstance(pixel_mask, numpy.ndarray):
        raise ValueError(
            f"pixel_mask must be a 2D numpy.ndarray, False, or None; got {type(pixel_mask).__name__}"
        )
    if pixel_mask.ndim != 2:
        raise ValueError(
            f"pixel_mask must be 2D; got {pixel_mask.ndim}D array with shape {pixel_mask.shape}"
        )
    return coerce_pixel_mask_uint32(pixel_mask)


def _derive_pixel_mask(first_frame: ImageFrame) -> NDArray[numpy.uint32]:
    """Derive a uint32 pixel mask from ``first_frame.data`` using negative pixels only."""
    data = first_frame.data
    if data is None:
        raise ValueError("Cannot derive pixel_mask from ImageFrame with no pixel data")
    mask = numpy.zeros(data.shape, dtype=numpy.uint32)
    if data.dtype.kind == "i":
        mask[data == -1] = numpy.uint32(0x1)
        if first_frame.format not in _SIGNED_VIEW_FORMATS:
            mask[data <= -2] = numpy.uint32(0x2)
    return mask


def _resolve_pixel_mask(
    validated_override: Union[bool, NDArray[numpy.uint32], None],
    data: Union[DataSet, Iterable[ImageFrame]],
    first_frame: ImageFrame,
) -> NDArray[numpy.uint32]:
    """Resolve the final ``uint32`` ``(ny, nx)`` mask to emit in the master file."""
    if first_frame.data is None:
        raise ValueError("Cannot save ImageFrame with no pixel data")
    expected_shape = first_frame.data.shape

    if validated_override is False:
        return numpy.zeros(expected_shape, dtype=numpy.uint32)
    if isinstance(validated_override, numpy.ndarray):
        if validated_override.shape != expected_shape:
            raise ValueError(
                f"pixel_mask shape {validated_override.shape} does not match frame shape {expected_shape}"
            )
        return validated_override

    source_mask = getattr(data, "pixel_mask", None)
    if source_mask is not None:
        coerced = _validate_pixel_mask_override(source_mask)
        if isinstance(coerced, numpy.ndarray):
            if coerced.shape != expected_shape:
                raise ValueError(
                    f"source pixel_mask shape {coerced.shape} does not match frame shape {expected_shape}"
                )
            return coerced

    return _derive_pixel_mask(first_frame)


def _write_master_file(
    master_path: Path,
    first_frame: ImageFrame,
    start_angles: list[float],
    section_links: list[tuple[str, str]],
    schema: HDF5Schema,
    pixel_mask: NDArray[numpy.uint32],
) -> None:
    is_nxmx = schema is NXMX_SCHEMA
    geom = first_frame.geometry
    pixel_size_x_m = float(first_frame.pixel_size.x) / 1000.0
    pixel_size_y_m = float(first_frame.pixel_size.y) / 1000.0
    distance_m = float(first_frame.distance) / 1000.0
    sensor_thickness_m = float(first_frame.sensor_thickness or 0.0) / 1000.0

    with h5py.File(master_path, "w") as h5f:
        h5f.attrs["default"] = b"entry"
        entry = h5f.create_group("/entry")
        entry.attrs["NX_class"] = b"NXentry"
        entry.attrs["default"] = b"data"
        if is_nxmx:
            entry.create_dataset("definition", data=b"NXmx")

        instrument = entry.create_group("instrument")
        instrument.attrs["NX_class"] = b"NXinstrument"

        beam = instrument.create_group("beam")
        beam.attrs["NX_class"] = b"NXbeam"
        wl = beam.create_dataset("incident_wavelength", data=float(first_frame.wavelength))
        wl.attrs["units"] = b"angstrom"
        beam.create_dataset("direction", data=_to_mcstas(geom.beam))
        beam.create_dataset("polarization", data=_to_mcstas(geom.polarization))

        detector = instrument.create_group("detector")
        detector.attrs["NX_class"] = b"NXdetector"
        detector.create_dataset("description", data=first_frame.detector.encode("utf-8"))
        sn_field = "serial_number" if is_nxmx else "detector_number"
        detector.create_dataset(
            sn_field, data=str(first_frame.serial_number).encode("utf-8")
        )
        px = detector.create_dataset("x_pixel_size", data=pixel_size_x_m)
        px.attrs["units"] = b"m"
        py = detector.create_dataset("y_pixel_size", data=pixel_size_y_m)
        py.attrs["units"] = b"m"
        ct = detector.create_dataset("count_time", data=float(first_frame.exposure))
        ct.attrs["units"] = b"s"
        dd = detector.create_dataset("detector_distance", data=distance_m)
        dd.attrs["units"] = b"m"
        bx = detector.create_dataset("beam_center_x", data=float(first_frame.center.x))
        bx.attrs["units"] = b"pixels"
        by = detector.create_dataset("beam_center_y", data=float(first_frame.center.y))
        by.attrs["units"] = b"pixels"
        st = detector.create_dataset("sensor_thickness", data=sensor_thickness_m)
        st.attrs["units"] = b"m"
        detector.create_dataset("sensor_material", data=b"Si")

        det_spec = detector.create_group("detectorSpecific")
        det_spec.create_dataset("x_pixels_in_detector", data=int(first_frame.size.x))
        det_spec.create_dataset("y_pixels_in_detector", data=int(first_frame.size.y))
        if is_nxmx:
            detector.create_dataset("saturation_value", data=int(first_frame.cutoff_value))
        else:
            det_spec.create_dataset(
                "countrate_correction_count_cutoff", data=int(first_frame.cutoff_value)
            )
        mask_ds = detector.create_dataset(
            "pixel_mask",
            data=numpy.asarray(pixel_mask, dtype=numpy.uint32),
            chunks=None,
            compression=None,
        )
        det_spec["pixel_mask"] = mask_ds
        detector.create_dataset("pixel_mask_applied", data=numpy.uint8(0))

        det_gonio = detector.create_group("goniometer")
        tt = det_gonio.create_dataset("two_theta", data=float(first_frame.two_theta))
        tt.attrs["units"] = b"deg"

        det_transforms = detector.create_group("transformations")
        det_transforms.attrs["NX_class"] = b"NXtransformations"
        det_z = det_transforms.create_dataset("det_z", data=distance_m)
        det_z.attrs["transformation_type"] = b"translation"
        det_z.attrs["vector"] = numpy.array([0.0, 0.0, -1.0], dtype=float)
        det_z.attrs["units"] = b"m"
        det_z.attrs["depends_on"] = b"."
        if is_nxmx:
            detector.attrs["depends_on"] = b"/entry/instrument/detector/transformations/det_z"

        module = detector.create_group("module")
        module.attrs["NX_class"] = b"NXdetector_module"
        module.create_dataset("data_origin", data=numpy.array([0, 0], dtype=int))
        module.create_dataset(
            "data_size",
            data=numpy.array([int(first_frame.size.y), int(first_frame.size.x)], dtype=int),
        )
        fast_ds = module.create_dataset("fast_pixel_direction", data=pixel_size_x_m)
        fast_ds.attrs["transformation_type"] = b"translation"
        fast_ds.attrs["vector"] = _to_mcstas(geom.detector[0])
        fast_ds.attrs["units"] = b"m"
        fast_ds.attrs["depends_on"] = b"/entry/instrument/detector/module/module_offset"
        slow_ds = module.create_dataset("slow_pixel_direction", data=pixel_size_y_m)
        slow_ds.attrs["transformation_type"] = b"translation"
        slow_ds.attrs["vector"] = _to_mcstas(geom.detector[1])
        slow_ds.attrs["units"] = b"m"
        slow_ds.attrs["depends_on"] = b"/entry/instrument/detector/module/module_offset"
        mod_off = module.create_dataset("module_offset", data=0.0)
        mod_off.attrs["transformation_type"] = b"translation"
        mod_off.attrs["vector"] = numpy.array([0.0, 0.0, 0.0], dtype=float)
        mod_off.attrs["units"] = b"m"
        mod_off.attrs["depends_on"] = b"/entry/instrument/detector/transformations/det_z"

        sample = entry.create_group("sample")
        sample.attrs["NX_class"] = b"NXsample"
        axis_group_name = "transformations" if is_nxmx else "goniometer"
        axis_group = sample.create_group(axis_group_name)
        if is_nxmx:
            axis_group.attrs["NX_class"] = b"NXtransformations"
            sample.attrs["depends_on"] = b"/entry/sample/transformations/omega"
        omega_ds = axis_group.create_dataset(
            "omega", data=numpy.asarray(start_angles, dtype=float)
        )
        omega_ds.attrs["transformation_type"] = b"rotation"
        omega_ds.attrs["vector"] = _to_mcstas(geom.goniometer)
        omega_ds.attrs["units"] = b"deg"
        omega_ds.attrs["depends_on"] = b"."
        delta_name = "omega_increment_set" if is_nxmx else "omega_range_average"
        delta_ds = axis_group.create_dataset(delta_name, data=float(first_frame.delta_angle))
        delta_ds.attrs["units"] = b"deg"

        data_group = entry.create_group("data")
        data_group.attrs["NX_class"] = b"NXdata"
        for section_name, chunk_filename in section_links:
            data_group[section_name] = h5py.ExternalLink(chunk_filename, "/entry/data/data")


def _parse_hdf5_sections(
    h5file: h5py.File,
    schema: HDF5Schema,
    reference: str = "",
) -> tuple[dict[str, range], NDArray]:
    """Read `/entry/data` sections into `(data_sections, sorted_series)`."""
    data_group = h5file["/entry/data"]
    all_keys = list(data_group.keys())
    if schema.section_filter is not None:
        section_keys = [k for k in all_keys if schema.section_filter.match(k)]
    else:
        section_keys = all_keys

    data_sections: dict[str, range] = {}
    all_indices: list[int] = []
    for section in section_keys:
        try:
            ds = h5file[f"/entry/data/{section}"]
            attrs = ds.attrs
            if "image_nr_low" in attrs and "image_nr_high" in attrs:
                low = int(attrs["image_nr_low"])
                high = int(attrs["image_nr_high"])
                sec_range = range(low, high + 1)
            else:
                n_frames = int(ds.shape[0])
                start = (all_indices[-1] + 1) if all_indices else 1
                sec_range = range(start, start + n_frames)
            data_sections[section] = sec_range
            all_indices.extend(sec_range)
        except KeyError:
            logger.warning("Section %s not found in %s", section, reference)

    return data_sections, numpy.array(sorted(all_indices), dtype=int)


class HDF5DataSet(ContainerDataSet):
    """Reader and writer for Eiger HDF5 and NXmx multi-Frame Containers."""

    file: Optional[h5py.File]
    data_sections: dict[str, range]
    format: str
    schema: HDF5Schema
    start_angles: NDArray
    _base_header: dict[str, Any]
    _pixel_mask_loaded: bool = False
    _pixel_mask_cache: Optional[NDArray[numpy.uint32]] = None

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        """Identify whether a binary stream is an HDF5 or NXmx Container.

        :param file: Open binary stream positioned at the beginning of the file.
        :param extension: File extension associated with ``file``.
        :returns: Non-empty tuple of descriptive format tags if recognized, otherwise ``()``.
        """
        if file.read(len(HDF5_MAGIC)) != HDF5_MAGIC:
            return ()

        if extension.lower() == ".nxs":
            return "HDF5 Area Detector Data", "NEXUS"

        file.seek(0)
        try:
            with h5py.File(file, "r") as h5f:
                if "/entry/definition" in h5f:
                    return "HDF5 Area Detector Data", "NEXUS"
        except Exception:
            pass
        return ("HDF5 Area Detector Data",)

    def setup(self) -> None:
        """Open the master HDF5/NXmx file, index data sections, and load the initial Frame."""
        is_nxmx = "NEXUS" in self.tags
        self.schema = _select_schema(self.tags)
        self.format = self.schema.format_name

        self.name, self.reference, self.template, self.glob = _resolve_master_info(
            self.directory, self.reference, is_nxmx=is_nxmx
        )
        self.file = h5py.File(self.directory / self.reference, "r")

        self.data_sections, self.series = _parse_hdf5_sections(
            self.file, self.schema, self.reference
        )
        self.size = len(self.series)

        self._base_header, self.start_angles = _parse_hdf5_header(
            self.file, self.reference, self.schema
        )
        self._pixel_mask_loaded = False
        self._pixel_mask_cache = None

        target_index = (
            self._initial_frame
            if self._initial_frame is not None
            else (int(self.series[0]) if self.size > 0 else 1)
        )
        self.index = target_index
        if self.size > 0:
            self.get_frame(target_index)

    def close(self) -> None:
        """Close the open ``h5py.File`` handle if present."""
        if getattr(self, "file", None) is not None:
            self.file.close()
            self.file = None

    @property
    def pixel_mask(self) -> Optional[NDArray[numpy.uint32]]:
        """Lazily read and cache the 2D ``uint32`` pixel mask from the master file."""
        if self._pixel_mask_loaded:
            return self._pixel_mask_cache
        if self.file is None:
            raise RuntimeError("HDF5DataSet file handle is closed")

        self._pixel_mask_loaded = True
        self._pixel_mask_cache = None

        mask_path: Optional[str] = None
        for candidate in _PIXEL_MASK_PATHS:
            if candidate in self.file:
                mask_path = candidate
                break
        if mask_path is None:
            return None

        try:
            raw_mask = numpy.asarray(self.file[mask_path][()])
            if raw_mask.ndim != 2:
                logger.warning(
                    "Ignoring pixel_mask at %s in %s: expected 2D array, got %dD with shape %s",
                    mask_path,
                    self.reference,
                    raw_mask.ndim,
                    raw_mask.shape,
                )
                return None
            size = self._base_header.get("size")
            if size is not None:
                expected_shape = (int(size.y), int(size.x))
                if raw_mask.shape != expected_shape:
                    logger.warning(
                        "Ignoring pixel_mask at %s in %s: shape %s does not match detector size %s",
                        mask_path,
                        self.reference,
                        raw_mask.shape,
                        expected_shape,
                    )
                    return None
            self._pixel_mask_cache = coerce_pixel_mask_uint32(raw_mask)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            logger.warning(
                "Ignoring unreadable/invalid pixel_mask at %s in %s: %s",
                mask_path,
                self.reference,
                exc,
            )
            self._pixel_mask_cache = None
        return self._pixel_mask_cache

    def extract_field(
        self, field: str, array: bool = False, index: Union[slice, int, tuple] = ()
    ) -> Any:
        """Read a dataset value from the open HDF5 master file.

        :param field: HDF5 dataset path within the master file.
        :param array: If ``True``, wrap scalar HDF5 datasets in a 1-element NumPy array.
        :param index: Slice, integer, or tuple index applied to the HDF5 dataset.
        :returns: Extracted scalar or array value from ``field``.
        :raises RuntimeError: If the underlying HDF5 file handle is closed.
        """
        if self.file is None:
            raise RuntimeError("HDF5DataSet file handle is closed")
        return _extract_field(self.file, field, array=array, index=index)

    def _locate_section(self, index: int) -> tuple[str, int]:
        for name, frame_range in self.data_sections.items():
            if index in frame_range:
                return name, frame_range.index(index)
        raise IndexError(f"Frame {index} does not exist in {self.reference}")

    def _frame_header(self, index: int) -> dict[str, Any]:
        header = dict(self._base_header)
        if self.size > 0:
            pos = int(numpy.searchsorted(self.series, index))
            if pos < len(self.series) and self.series[pos] == index and pos < len(self.start_angles):
                header["start_angle"] = float(self.start_angles[pos])
        elif 0 <= index - 1 < len(self.start_angles):
            header["start_angle"] = float(self.start_angles[index - 1])
        return header

    def _load_frame(self, index: int) -> tuple[dict[str, Any], NDArray]:
        if self.file is None:
            raise RuntimeError("HDF5DataSet file handle is closed")
        if index not in self.series:
            raise IndexError(f"Frame {index} does not exist in {self.reference}")

        section_name, local_offset = self._locate_section(index)
        key = f"/entry/data/{section_name}"
        link = self.file.get(key, getlink=True)
        if isinstance(link, h5py.ExternalLink):
            ext_path = self.directory / link.filename
            if not ext_path.exists():
                raise FileNotFoundError(
                    f"External data link file {link.filename} could not be found"
                )

        raw_data = self.extract_field(key, array=True, index=local_offset)
        signed_dtype = SIGNED_PIXEL_DTYPES.get(str(raw_data.dtype), raw_data.dtype)
        data = raw_data.view(signed_dtype)
        return self._frame_header(index), data

    @classmethod
    def read_header_from_file(
        cls,
        file_path: Path,
        frame: Optional[int] = None,
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Read normalized header metadata from an HDF5/NXmx Container without loading pixels.

        :param file_path: Path to the master or data file of the Container.
        :param frame: Optional 1-based Frame index to inspect.
        :param tags: Optional format tags returned by :meth:`identify`.
        :returns: Serialized Frame metadata dictionary excluding pixel data.
        """
        schema = _select_schema(tags)
        is_nxmx = "NEXUS" in tags
        _, master_ref, _, _ = _resolve_master_info(
            file_path.parent, file_path.name, is_nxmx=is_nxmx
        )
        master_path = file_path.parent / master_ref
        with h5py.File(master_path, "r") as h5f:
            header, start_angles = _parse_hdf5_header(h5f, master_ref, schema)
            _, series = _parse_hdf5_sections(h5f, schema, master_ref)
        target_index = frame if frame is not None else (int(series[0]) if len(series) > 0 else 1)
        pos = int(numpy.searchsorted(series, target_index))
        if pos < len(series) and series[pos] == target_index and pos < len(start_angles):
            header["start_angle"] = float(start_angles[pos])
        elif 0 <= target_index - 1 < len(start_angles):
            header["start_angle"] = float(start_angles[target_index - 1])
        frame_obj = build_frame(header, data=None)
        result = asdict(frame_obj)
        result.pop("data", None)
        return result

    @classmethod
    def save_dataset(
        cls,
        path: Union[PathLike, str],
        data: Union[DataSet, Iterable[ImageFrame]],
        *,
        schema: str = "nxmx",
        frames_per_file: int = 200,
        compression: Optional[str] = "bitshuffle",
        overwrite: bool = False,
        pixel_mask: Optional[Union[NDArray, bool]] = None,
    ) -> Path:
        """Save a :class:`DataSet` or iterable of :class:`ImageFrame` objects as an HDF5/NXmx Container.

        Writes the master file at ``path`` and external chunk files named
        ``<prefix>_data_XXXXXX.h5`` in the same directory, linked via relative
        ``h5py.ExternalLink`` entries under ``/entry/data/data_XXXXXX``.

        :param path: Destination path for the master HDF5/NXmx file.
        :param data: Source :class:`DataSet` or iterable of :class:`ImageFrame` instances.
        :param schema: Target Container schema name (``"nxmx"`` or ``"hdf5"``).
        :param frames_per_file: Maximum number of Frames per external chunk file.
        :param compression: Pixel compression filter (``"bitshuffle"``, ``"gzip"``, or ``None``).
        :param overwrite: If ``True``, overwrite existing master and chunk files.
        :returns: Path to the written master file.
        :raises ValueError: If ``frames_per_file < 1``, ``schema`` or ``compression`` is
            unsupported, ``data`` is empty, or any Frame lacks pixel data.
        :raises FileExistsError: If ``overwrite`` is ``False`` and an output file already exists.
        """
        if frames_per_file < 1:
            raise ValueError(f"frames_per_file must be >= 1, got {frames_per_file}")
        if compression not in (None, "bitshuffle", "gzip"):
            raise ValueError(
                f"Unsupported compression {compression!r}; expected 'bitshuffle', 'gzip', or None"
            )

        validated_override: Union[bool, NDArray[numpy.uint32], None] = None
        if pixel_mask is not None:
            validated_override = _validate_pixel_mask_override(pixel_mask)

        selected_schema = _schema_by_name(schema)
        master_path = Path(path)
        prefix = _data_file_prefix(master_path)

        if not overwrite and master_path.exists():
            raise FileExistsError(f"Output file already exists: {master_path}")

        start_angles: list[float] = []
        section_links: list[tuple[str, str]] = []
        first_frame: Optional[ImageFrame] = None
        resolved_mask: Optional[NDArray[numpy.uint32]] = None

        if isinstance(data, DataSet):
            series = numpy.asarray(data.series, dtype=int)
            if series.size == 0:
                raise ValueError("Cannot save an empty DataSet")

            chunk_plan: list[tuple[str, Path, int, int]] = []
            section_idx = 1
            for sweep_start, sweep_end in compress_sweeps(series):
                cur = sweep_start
                while cur <= sweep_end:
                    high = min(cur + frames_per_file - 1, sweep_end)
                    section_name = f"data_{section_idx:06d}"
                    chunk_name = f"{prefix}_{section_name}.h5"
                    chunk_path = master_path.parent / chunk_name
                    if not overwrite and chunk_path.exists():
                        raise FileExistsError(f"Output chunk file already exists: {chunk_path}")
                    chunk_plan.append((section_name, chunk_path, cur, high))
                    section_idx += 1
                    cur = high + 1

            first_idx = chunk_plan[0][2]
            first_frame = data.get_frame(first_idx)
            if first_frame is None:
                raise ValueError(f"Frame {first_idx} could not be loaded from DataSet")
            resolved_mask = _resolve_pixel_mask(validated_override, data, first_frame)

            master_path.parent.mkdir(parents=True, exist_ok=True)
            for section_name, chunk_path, low, high in chunk_plan:
                chunk_frames: list[ImageFrame] = []
                for frame_idx in range(low, high + 1):
                    frame = data.get_frame(frame_idx)
                    if frame is None:
                        raise ValueError(f"Frame {frame_idx} could not be loaded from DataSet")
                    chunk_frames.append(frame)
                    start_angles.append(float(frame.start_angle))
                _write_chunk_file(chunk_path, chunk_frames, low, high, compression)
                section_links.append((section_name, chunk_path.name))
        else:
            section_idx = 1
            next_index = 1
            batch: list[ImageFrame] = []
            for frame in data:
                if first_frame is None:
                    first_frame = frame
                    resolved_mask = _resolve_pixel_mask(validated_override, data, first_frame)
                    master_path.parent.mkdir(parents=True, exist_ok=True)
                batch.append(frame)
                start_angles.append(float(frame.start_angle))
                if len(batch) >= frames_per_file:
                    section_name = f"data_{section_idx:06d}"
                    chunk_name = f"{prefix}_{section_name}.h5"
                    chunk_path = master_path.parent / chunk_name
                    if not overwrite and chunk_path.exists():
                        raise FileExistsError(f"Output chunk file already exists: {chunk_path}")
                    low = next_index
                    high = next_index + len(batch) - 1
                    _write_chunk_file(chunk_path, batch, low, high, compression)
                    section_links.append((section_name, chunk_name))
                    next_index = high + 1
                    section_idx += 1
                    batch = []
            if batch:
                section_name = f"data_{section_idx:06d}"
                chunk_name = f"{prefix}_{section_name}.h5"
                chunk_path = master_path.parent / chunk_name
                if not overwrite and chunk_path.exists():
                    raise FileExistsError(f"Output chunk file already exists: {chunk_path}")
                low = next_index
                high = next_index + len(batch) - 1
                _write_chunk_file(chunk_path, batch, low, high, compression)
                section_links.append((section_name, chunk_name))

        if first_frame is None or resolved_mask is None:
            raise ValueError("Cannot save an empty sequence of frames")

        _write_master_file(
            master_path,
            first_frame,
            start_angles,
            section_links,
            selected_schema,
            resolved_mask,
        )
        return master_path
