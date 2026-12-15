from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Union, BinaryIO

import math
import tifffile as tiff
from numpy.typing import NDArray

from mxio import DataSet, XYPair, HeaderAttrs, Geometry

__all__ = [
    "MarCCDDataSet"
]


class MarCCDDataSet(DataSet):

    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        magic = b'MMX\0\0\0\0\0\0\0\0\0\0\0\0\0'
        file.seek(0x404)
        if file.read(len(magic)) == magic:
            return "MAR Area Detector Image",
        return ()

    def read_file(self, filename: Union[str, Path]) -> tuple[HeaderAttrs, NDArray]:
        # Read MarCCD header
        header_format = 'I16s39I80x'  # 256 bytes
        statistics_format = '3Q7I9I40x128H'  # 128 + 256 bytes
        gonio_format = '28i16x'  # 128 bytes
        detector_format = '5i9i9i9i'  # 128 bytes
        source_format = '10i16x10i32x'  # 128 bytes

        file_path = Path(filename)
        with open(file_path, 'rb') as file:
            file.seek(1024)
            header_fields = struct.unpack(header_format, file.read(256))
            statistics_fields = struct.unpack(statistics_format, file.read(128 + 256))
            gonio_fields = struct.unpack(gonio_format, file.read(128))
            detector_fields = struct.unpack(detector_format, file.read(128))
            source_fields = struct.unpack(source_format, file.read(128))

        header: HeaderAttrs = {
            'detector': '',
            'serial_number': '',
            'format': 'TIFF',
            'sensor_thickness': 0.040,
            'geometry': Geometry(),
            'sigma': 0.0,
            'pixel_size': XYPair(detector_fields[1] / 1e6, detector_fields[1] / 1e6),
            'center': XYPair(gonio_fields[1] / 1e3, gonio_fields[2] / 1e3),
            'size': XYPair(header_fields[17], header_fields[18]),
            'distance': gonio_fields[0] / 1e3,
            'two_theta': (gonio_fields[7] / 1e3) * math.pi / -180.0,
            'exposure': gonio_fields[4] / 1e3,
            'wavelength': source_fields[3] / 1e5,
            'start_angle': gonio_fields[(7 + gonio_fields[23])] / 1e3,
            'delta_angle': gonio_fields[24] / 1e3,
            'minimum': statistics_fields[3],
            'maximum': statistics_fields[4],
            'average': statistics_fields[5] / 1e3,
            'overloads': statistics_fields[8],
            'cutoff_value': header_fields[23],
            'filename': file_path.name,
        }

        det_mm = int(round(header['pixel_size'].x * header['size'].x))
        header['detector'] = f'Rayonix MX{det_mm:d}'
        header['format'] = 'TIFF'

        data = tiff.imread(str(filename))
        return HeaderAttrs(**header), data

