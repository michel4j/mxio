from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

import h5py
import hdf5plugin  # noqa: F401 - registers bitshuffle/lz4 HDF5 filters
import numpy
from numpy.typing import NDArray

from mxio.dataset import ContainerDataSet
from mxio.sweep import split_frame_path
from mxio.types import SIGNED_PIXEL_DTYPES, XYPair, build_frame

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


CONVERTERS: dict[str, Any] = {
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


def hdf5_file_parts(image_path: Union[Path, str]) -> tuple[int, str, Path]:
    """Split an HDF5 path (or pseudo-path) into ``(index, file_name, directory)``."""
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
    for axis in ("omega", "phi", "chi", "kappa"):
        try:
            angles = _extract_field(
                h5file, schema.oscillation_fields["start"].format(axis), array=True
            )
            value_varies = angles.mean() != 0.0 and numpy.diff(angles).sum() != 0
            if len(angles) == 1 or value_varies:
                start_angles = numpy.asarray(angles, dtype=float)
                delta = _extract_field(
                    h5file, schema.oscillation_fields["delta"].format(axis), array=True
                )
                header["start_angle"] = float(start_angles[0])
                header["delta_angle"] = float(numpy.asarray(delta).flat[0])
                header["two_theta"] = 0.0
                break
        except KeyError:
            pass

    header["size"] = XYPair(*header["size"])
    header["pixel_size"] = XYPair(*header["pixel_size"])
    header["center"] = XYPair(*header["center"])
    return header, start_angles


def _select_schema(tags: tuple[str, ...]) -> HDF5Schema:
    return NXMX_SCHEMA if "NEXUS" in tags else EIGER_HDF5_SCHEMA


class HDF5DataSet(ContainerDataSet):
    """Deep reader for both Eiger HDF5 and NXmx multi-frame containers."""

    file: Optional[h5py.File]
    data_sections: dict[str, range]
    format: str
    schema: HDF5Schema
    start_angles: NDArray
    _base_header: dict[str, Any]

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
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
        self.file = None
        is_nxmx = "NEXUS" in self.tags
        self.schema = _select_schema(self.tags)
        self.format = self.schema.format_name

        self.name, self.reference, self.template, self.glob = _resolve_master_info(
            self.directory, self.reference, is_nxmx=is_nxmx
        )
        self.file = h5py.File(self.directory / self.reference, "r")

        data_group = self.file["/entry/data"]
        all_keys = list(data_group.keys())
        if self.schema.section_filter is not None:
            section_keys = [k for k in all_keys if self.schema.section_filter.match(k)]
        else:
            section_keys = all_keys

        frame_count = 0
        self.data_sections = {}
        for section in section_keys:
            try:
                ds = self.file[f"/entry/data/{section}"]
                attrs = ds.attrs
                if "image_nr_low" in attrs and "image_nr_high" in attrs:
                    low = int(attrs["image_nr_low"])
                    high = int(attrs["image_nr_high"])
                    self.data_sections[section] = range(low, high + 1)
                else:
                    n_frames = int(ds.shape[0])
                    self.data_sections[section] = range(
                        frame_count + 1, frame_count + n_frames + 1
                    )
                frame_count += len(self.data_sections[section])
            except KeyError:
                logger.warning("Section %s not found in %s", section, self.reference)

        self._base_header, self.start_angles = _parse_hdf5_header(
            self.file, self.reference, self.schema
        )
        self.series = numpy.arange(frame_count, dtype=int) + 1
        self.size = frame_count

        target_index = self._initial_frame if self._initial_frame is not None else 1
        self.index = target_index
        if frame_count > 0:
            self.get_frame(target_index)

    def close(self) -> None:
        if getattr(self, "file", None) is not None:
            self.file.close()
            self.file = None

    def extract_field(
        self, field: str, array: bool = False, index: Union[slice, int, tuple] = ()
    ) -> Any:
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
        if 0 <= index - 1 < len(self.start_angles):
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
        schema = _select_schema(tags)
        is_nxmx = "NEXUS" in tags
        _, master_ref, _, _ = _resolve_master_info(
            file_path.parent, file_path.name, is_nxmx=is_nxmx
        )
        master_path = file_path.parent / master_ref
        with h5py.File(master_path, "r") as h5f:
            header, start_angles = _parse_hdf5_header(h5f, master_ref, schema)
        target_index = frame if frame is not None else 1
        if 0 <= target_index - 1 < len(start_angles):
            header["start_angle"] = float(start_angles[target_index - 1])
        frame_obj = build_frame(header, data=None)
        result = asdict(frame_obj)
        result.pop("data", None)
        return result
