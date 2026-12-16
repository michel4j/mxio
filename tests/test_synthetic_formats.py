import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy
import tifffile

from mxio import DataSet, Geometry, ImageFrame, XYPair, read_header
from mxio.formats import cbf
from mxio.formats.eiger import EigerStream
from mxio.formats.hdf5 import HDF5DataSet
from mxio.formats.mar345 import MAR345DataSet
from mxio.formats.marccd import MarCCDDataSet
from mxio.formats.raxis import HEADER_SPECS as RAXIS_SPECS, RAXISDataSet
from mxio.formats.smv import SMVDataSet


def _make_smv_bytes(
    pixels: numpy.ndarray,
    *,
    byte_order: str = "little_endian",
    pixel_size: float = 0.102,
    size_x: int | None = None,
    osc_start: float = 10.0,
) -> bytes:
    h, w = pixels.shape
    sx = size_x or w
    raw_header = (
        "{\n"
        "HEADER_BYTES=  512;\n"
        "DIM=2;\n"
        f"BYTE_ORDER={byte_order};\n"
        "TYPE=unsigned_short;\n"
        f"SIZE1={sx};\n"
        f"SIZE2={h};\n"
        f"PIXEL_SIZE={pixel_size};\n"
        "TIME=1.5;\n"
        "DISTANCE=250.0;\n"
        "WAVELENGTH=0.9795;\n"
        "BEAM_CENTER_X=10.2;\n"
        "BEAM_CENTER_Y=5.1;\n"
        f"OSC_START={osc_start};\n"
        "OSC_RANGE=0.5;\n"
        "TWOTHETA=0.0;\n"
        "CCD_IMAGE_SATURATION=65535;\n"
        "}\n"
    ).encode("utf-8")
    header_bytes = raw_header.ljust(512, b" ")
    arr = pixels.astype(numpy.uint16)
    if byte_order == "big_endian":
        arr = arr.byteswap()
    return header_bytes + arr.tobytes()


def _make_marccd_bytes(pixels: numpy.ndarray) -> bytes:
    tiff_buf = io.BytesIO()
    tifffile.imwrite(tiff_buf, pixels.astype(numpy.uint16))
    raw = bytearray(tiff_buf.getvalue())
    # Ensure buffer is at least 2048 bytes so MarCCD 1024-byte header fits cleanly
    if len(raw) < 2048:
        raw.extend(b"\x00" * (2048 - len(raw)))

    # Write MarCCD header at offset 1024 (magic MMX\0... at 0x404)
    h, w = pixels.shape
    header_vals = [0] * 41
    header_vals[0] = 1
    header_vals[1] = b"MMX" + b"\x00" * 13
    header_vals[17] = w
    header_vals[18] = h
    header_vals[23] = 65535
    hdr_block = struct.pack("I16s39I80x", *header_vals)

    stats_vals = [0] * (3 + 7 + 9 + 128)
    stats_vals[3] = int(pixels.min())
    stats_vals[4] = int(pixels.max())
    stats_vals[5] = int(round(float(pixels.mean()) * 1000))
    stats_vals[8] = 0
    stats_block = struct.pack("3Q7I9I40x128H", *stats_vals)

    gonio_vals = [0] * 28
    gonio_vals[0] = 300_000  # distance 300 mm
    gonio_vals[1] = 100_000  # center x 100 px
    gonio_vals[2] = 100_000  # center y 100 px
    gonio_vals[4] = 2_000  # exposure 2 s
    gonio_vals[7] = 0  # two_theta
    gonio_vals[23] = 1  # axis index -> gonio_vals[8]
    gonio_vals[8] = 45_000  # start_angle 45 deg
    gonio_vals[24] = 1_000  # delta_angle 1 deg
    gonio_block = struct.pack("28i16x", *gonio_vals)

    det_vals = [0] * 32
    det_vals[1] = 100_000  # 0.1 mm pixel size
    det_block = struct.pack("5i9i9i9i", *det_vals)

    src_vals = [0] * 20
    src_vals[3] = 97950  # wavelength 0.9795 A
    src_block = struct.pack("10i16x10i32x", *src_vals)

    mar_block = hdr_block + stats_block + gonio_block + det_block + src_block
    raw[1024 : 1024 + len(mar_block)] = mar_block
    return bytes(raw)


def _make_raxis_bytes(pixels: numpy.ndarray) -> bytes:
    h, w = pixels.shape
    endian = ">"
    chunks: list[bytes] = []
    values = {
        "instrument": (b"RAXIS4    ",),
        "version": (b"1.0       ",),
        "wavelength": (1.5418,),
        "distance": (180.0,),
        "start_angle": (15.0,),
        "end_angle": (16.0,),
        "exposure": (10.0,),
        "center": (w / 2.0, h / 2.0),
        "two_theta": (0.0,),
        "size": (w, h),
        "pixel_size": (0.1, 0.1),
        "num_axes": (3,),  # at byte offset 796 -> < 20 triggers big-endian detection
        "gonio_axes": (1.0, 0.0, 0.0) + (0.0,) * 12,
        "scan_axis": (0,),
    }
    for key, fmt in RAXIS_SPECS.items():
        if key in values:
            chunks.append(struct.pack(f"{endian}{fmt}", *values[key]))
        else:
            chunks.append(b"\x00" * struct.calcsize(f"{endian}{fmt}"))
    header = b"".join(chunks)
    arr = pixels.astype(numpy.uint16).byteswap()
    return header + arr.tobytes()


def _make_mar345_header_bytes() -> bytes:
    endian = "<"
    bin_vals = [
        (1234,),  # magic 0xd2 0x04 in little-endian uint32
        (2300,),  # width
        (3,),  # overloads
        (0,),
        (0,),
        (2300 * 2300,),
        (150, 150),  # pixel_size 0.15 mm
        (154180,),
        (200000,),  # distance 200 mm
        (0,),
        (1000,),
        (0,),
        (0,),
        (0,),
        (0,),
        (b"MAR345".ljust(64, b"\x00"),),
    ]
    from mxio.formats.mar345 import HEADER_SPECS as MAR345_SPECS

    raw = b"".join(
        struct.pack(f"{endian}{fmt}", *vals)
        for (_, fmt), vals in zip(MAR345_SPECS.items(), bin_vals)
    )
    text = (
        "\n"
        "PROGRAM        mar345\n"
        "DATE           2026-01-01\n"
        "SCANNER        42\n"
        "FORMAT         2300 MAR345\n"
        "HIGH           3\n"
        "PIXEL          LENGTH 150 HEIGHT 150\n"
        "GAIN           1.0\n"
        "WAVELENGTH     1.5418\n"
        "DISTANCE       200.0\n"
        "RESOLUTION     2.0\n"
        "PHI            START 10.0  END 11.0  OSC 1\n"
        "OMEGA          START 0.0  END 0.0  OSC 0\n"
        "CHI            0.0\n"
        "TWOTHETA       0.0\n"
        "CENTER         X 1150.0  Y 1150.0\n"
        "MODE           TIME\n"
        "TIME           5.0\n"
        "INTENSITY      MIN 0  MAX 5000  AVE 12.5  SIG 3.2\n"
        "COLLIMATOR     WIDTH 0.3  HEIGHT 0.3\n"
        "DETECTOR       mar345\n"
        "END OF HEADER\n"
    ).encode("utf-8")
    return raw + text


def _create_synthetic_hdf5(path: Path, *, nxmx: bool = False) -> None:
    with h5py.File(path, "w") as f:
        if nxmx:
            f.create_dataset("/entry/definition", data=b"NXmx")
        f.create_dataset("/entry/instrument/detector/description", data=b"Dectris Eiger 9M")
        f.create_dataset("/entry/instrument/detector/x_pixel_size", data=0.000075)
        f.create_dataset("/entry/instrument/detector/y_pixel_size", data=0.000075)
        f.create_dataset("/entry/instrument/detector/count_time", data=0.1)
        f.create_dataset("/entry/instrument/beam/incident_wavelength", data=0.9795)
        f.create_dataset("/entry/instrument/detector/detector_distance", data=0.25)
        f.create_dataset("/entry/instrument/detector/beam_center_x", data=8.0)
        f.create_dataset("/entry/instrument/detector/beam_center_y", data=6.0)
        f.create_dataset("/entry/instrument/detector/sensor_thickness", data=0.00045)
        f.create_dataset("/entry/instrument/detector/detectorSpecific/x_pixels_in_detector", data=16)
        f.create_dataset("/entry/instrument/detector/detectorSpecific/y_pixels_in_detector", data=12)

        if nxmx:
            f.create_dataset("/entry/instrument/detector/serial_number", data=b"E-18-0100")
            f.create_dataset("/entry/instrument/detector/saturation_value", data=100000)
            f.create_dataset("/entry/sample/transformations/omega", data=numpy.array([0.0, 0.5, 1.0]))
            f.create_dataset("/entry/sample/transformations/omega_increment_set", data=0.5)
        else:
            f.create_dataset("/entry/instrument/detector/detector_number", data=b"E-18-0200")
            f.create_dataset(
                "/entry/instrument/detector/detectorSpecific/countrate_correction_count_cutoff",
                data=200000,
            )
            f.create_dataset("/entry/sample/goniometer/omega", data=numpy.array([10.0, 10.2, 10.4]))
            f.create_dataset("/entry/sample/goniometer/omega_range_average", data=0.2)

        stack = numpy.stack(
            [
                numpy.full((12, 16), 10, dtype=numpy.uint32),
                numpy.full((12, 16), 20, dtype=numpy.uint32),
                numpy.full((12, 16), 30, dtype=numpy.uint32),
            ]
        )
        ds = f.create_dataset("/entry/data/data_000001", data=stack)
        ds.attrs["image_nr_low"] = 1
        ds.attrs["image_nr_high"] = 3


class TestSyntheticBinaryFormats(unittest.TestCase):
    def test_smv_stream_and_series(self):
        pixels = numpy.arange(64, dtype=numpy.uint16).reshape(8, 8)
        raw_le = _make_smv_bytes(pixels, byte_order="little_endian")
        raw_be = _make_smv_bytes(pixels, byte_order="big_endian")

        self.assertTrue(SMVDataSet.identify(io.BytesIO(raw_le), ".img"))
        hdr = SMVDataSet.parse_header_stream(io.BytesIO(raw_le), filename="test_001.img")
        self.assertEqual(hdr["detector"], "UNKNOWN")
        self.assertAlmostEqual(hdr["wavelength"], 0.9795)

        smv = SMVDataSet()
        _, data_le = smv.read_stream(io.BytesIO(raw_le), filename="test_001.img")
        _, data_be = smv.read_stream(io.BytesIO(raw_be), filename="test_001.img")
        numpy.testing.assert_array_equal(data_le, pixels)
        numpy.testing.assert_array_equal(data_be, pixels)

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "run_001.img"
            p2 = Path(tmpdir) / "run_002.img"
            p1.write_bytes(_make_smv_bytes(pixels, osc_start=0.0))
            p2.write_bytes(_make_smv_bytes(pixels + 1, osc_start=0.5))

            dset = DataSet.new_from_file(p1)
            self.assertEqual(list(dset.series), [1, 2])
            self.assertEqual(dset.get_sweeps(), [(1, 2)])
            self.assertEqual(dset.frame.start_angle, 0.0)
            nxt = dset.next_frame()
            self.assertEqual(nxt.start_angle, 0.5)
            self.assertEqual(dset.prev_frame().start_angle, 0.0)

            hdr_only = read_header(p1, frame=2)
            self.assertNotIn("data", hdr_only)
            self.assertEqual(hdr_only["start_angle"], 0.5)

    def test_raxis_stream_and_header(self):
        pixels = numpy.arange(48, dtype=numpy.uint16).reshape(6, 8)
        raw = _make_raxis_bytes(pixels)
        self.assertTrue(RAXISDataSet.identify(io.BytesIO(raw), ".osc"))
        hdr = RAXISDataSet.parse_header_stream(io.BytesIO(raw), filename="test_001.osc")
        self.assertEqual(hdr["detector"], "RAXIS4")
        self.assertEqual(hdr["size"], XYPair(8, 6))
        self.assertAlmostEqual(hdr["delta_angle"], 1.0)

        raxis = RAXISDataSet()
        _, data = raxis.read_stream(io.BytesIO(raw), filename="test_001.osc")
        numpy.testing.assert_array_equal(data, pixels)

    def test_marccd_stream_single_open(self):
        pixels = numpy.arange(64, dtype=numpy.uint16).reshape(8, 8)
        raw = _make_marccd_bytes(pixels)
        self.assertTrue(MarCCDDataSet.identify(io.BytesIO(raw), ".img"))
        hdr = MarCCDDataSet.parse_header_stream(io.BytesIO(raw), filename="mar_001.img")
        self.assertEqual(hdr["format"], "TIFF")
        self.assertAlmostEqual(hdr["distance"], 300.0)
        self.assertAlmostEqual(hdr["wavelength"], 0.9795, places=4)
        self.assertAlmostEqual(hdr["start_angle"], 45.0)

        mar = MarCCDDataSet()
        _, data = mar.read_stream(io.BytesIO(raw), filename="mar_001.img")
        numpy.testing.assert_array_equal(data, pixels)

    def test_mar345_header_stream(self):
        raw = _make_mar345_header_bytes()
        tags = MAR345DataSet.identify(io.BytesIO(raw), ".mar2300")
        self.assertIn("Little-Endian", tags)
        hdr = MAR345DataSet.parse_header_stream(io.BytesIO(raw), filename="ex.mar2300", tags=tags)
        self.assertEqual(hdr["format"], "MAR345")
        self.assertEqual(hdr["serial_number"], "42")
        self.assertEqual(hdr["size"], XYPair(2300, 2300))
        self.assertAlmostEqual(hdr["distance"], 200.0)
        self.assertAlmostEqual(hdr["start_angle"], 10.0)
        self.assertAlmostEqual(hdr["delta_angle"], 1.0)


class TestSyntheticCBF(unittest.TestCase):
    def test_pure_cbf_helpers(self):
        mime_stream = io.BytesIO(
            b"###CBF: VERSION 1.5\n"
            b"--CIF-BINARY-FORMAT-SECTION--\n"
            b"Content-Type: application/octet-stream;\n"
            b'X-Binary-Element-Type: "signed 32-bit integer"\n'
            b"X-Binary-Size-Fastest-Dimension: 16\n"
            b"X-Binary-Size-Second-Dimension: 12\n"
            b"X-Binary-ID: 1\n"
            b"\n"
        )
        mime = cbf.parse_mime_header(mime_stream)
        self.assertEqual(mime["X-Binary-Size-Fastest-Dimension"], 16)
        self.assertEqual(mime["X-Binary-Size-Second-Dimension"], 12)
        self.assertEqual(mime["X-Binary-Element-Type"], "signed 32-bit integer")

        geom = Geometry(detector=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), beam=(0.0, 0.0, 1.0))
        self.assertAlmostEqual(cbf.compute_two_theta(geom), 0.0)

    def test_cbf_roundtrip_and_header_only(self):
        pixels = numpy.arange(12 * 16, dtype=numpy.int32).reshape(12, 16)
        frame = ImageFrame(
            detector="PILATUS 6M",
            serial_number="60-0100",
            format="CBF",
            filename="synth_0001.cbf",
            pixel_size=XYPair(0.172, 0.172),
            center=XYPair(8.0, 6.0),
            size=XYPair(16, 12),
            distance=250.0,
            two_theta=0.0,
            exposure=0.5,
            wavelength=0.9795,
            start_angle=12.5,
            delta_angle=0.25,
            cutoff_value=1048500,
            sensor_thickness=0.32,
            geometry=Geometry(),
            data=pixels,
        )
        raw_hdr = cbf.format_minicbf_header(frame)
        self.assertEqual(len(raw_hdr), 4096)
        parsed = cbf.parse_minicbf_header("PILATUS_1.2", raw_hdr.rstrip(b"\0").decode("utf-8"))
        self.assertAlmostEqual(parsed["wavelength"], 0.9795, places=4)
        self.assertAlmostEqual(parsed["distance"], 250.0, places=2)
        self.assertAlmostEqual(parsed["start_angle"], 12.5, places=3)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "synth_0001.cbf"
            cbf.CBFDataSet.save_frame(out_path, frame)

            dset = DataSet.new_from_file(out_path)
            numpy.testing.assert_array_equal(dset.frame.data, pixels)
            self.assertAlmostEqual(dset.frame.wavelength, 0.9795, places=4)
            self.assertAlmostEqual(dset.frame.distance, 250.0, places=2)

            hdr_only = read_header(out_path)
            self.assertNotIn("data", hdr_only)
            self.assertAlmostEqual(hdr_only["wavelength"], 0.9795, places=4)


class TestSyntheticHDF5AndNXmx(unittest.TestCase):
    def test_eiger_hdf5_and_nxmx_unified(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "eiger_master.h5"
            nxs_path = Path(tmpdir) / "beamline.nxs"
            _create_synthetic_hdf5(h5_path, nxmx=False)
            _create_synthetic_hdf5(nxs_path, nxmx=True)

            # Eiger HDF5: explicit frame + context manager closes handle
            with DataSet.new_from_file(h5_path, frame=2) as dset:
                self.assertIsInstance(dset, HDF5DataSet)
                self.assertEqual(dset.format, "HDF5")
                self.assertEqual(dset.size, 3)
                self.assertEqual(dset.index, 2)
                self.assertAlmostEqual(dset.frame.start_angle, 10.2)
                self.assertEqual(int(dset.frame.data[0, 0]), 20)
                f3 = dset.get_frame(3)
                self.assertAlmostEqual(f3.start_angle, 10.4)
                self.assertEqual(int(f3.data[0, 0]), 30)
            self.assertIsNone(dset.file)

            # Backwards-compatible pseudo-path
            with DataSet.new_from_file(f"{h5_path}/000003") as dset_pseudo:
                self.assertEqual(dset_pseudo.index, 3)
                self.assertEqual(int(dset_pseudo.frame.data[0, 0]), 30)

            # NXmx via unified HDF5DataSet
            with DataSet.new_from_file(nxs_path, frame=2) as nxs:
                self.assertIsInstance(nxs, HDF5DataSet)
                self.assertEqual(nxs.format, "NXmx")
                self.assertEqual(nxs.frame.serial_number, "E-18-0100")
                self.assertEqual(nxs.frame.cutoff_value, 100000)
                self.assertAlmostEqual(nxs.frame.start_angle, 0.5)
                self.assertEqual(int(nxs.frame.data[0, 0]), 20)

            # Header-only read skips pixel data
            hdr_only = read_header(nxs_path, frame=3)
            self.assertNotIn("data", hdr_only)
            self.assertEqual(hdr_only["format"], "NXmx")
            self.assertAlmostEqual(hdr_only["start_angle"], 1.0)


class TestStandaloneEigerStream(unittest.TestCase):
    def test_eiger_stream_is_standalone_and_decodes_lz4(self):
        import lz4.block

        stream = EigerStream()
        self.assertNotIsInstance(stream, DataSet)

        preamble = json.dumps({"series": 7}).encode("utf-8")
        header_info = json.dumps(
            {
                "description": "Eiger 9M",
                "detector_number": "E-18-01",
                "two_theta_start": 0.0,
                "x_pixel_size": 0.000075,
                "y_pixel_size": 0.000075,
                "count_time": 0.05,
                "wavelength": 0.98,
                "detector_distance": 0.2,
                "beam_center_x": 4.0,
                "beam_center_y": 3.0,
                "sensor_thickness": 0.00045,
                "x_pixels_in_detector": 8,
                "y_pixels_in_detector": 6,
                "bit_depth_readout": 16,
                "nframes_sum": 1,
                "omega_start": 0.0,
                "omega_increment": 0.25,
                "nimages": 10,
                "ntrigger": 1,
            }
        ).encode("utf-8")
        stream.parse_header([preamble, header_info])
        self.assertEqual(stream.name, "series-7")
        self.assertEqual(stream.size, 10)

        pixels = numpy.arange(48, dtype=numpy.uint16).reshape(6, 8)
        compressed = lz4.block.compress(pixels.tobytes(), store_size=False)
        img_info = json.dumps({"frame": 2}).encode("utf-8")
        img_meta = json.dumps({"type": "uint16", "shape": [8, 6], "encoding": "lz4<"}).encode("utf-8")

        frame = stream.parse_image([img_info, img_meta, compressed])
        self.assertEqual(stream.index, 3)
        self.assertAlmostEqual(frame.start_angle, 0.75)
        numpy.testing.assert_array_equal(frame.data, pixels.view(numpy.int16))


if __name__ == "__main__":
    unittest.main()
