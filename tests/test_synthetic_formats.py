import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy
import tifffile

from mxio import DataSet, Geometry, ImageFrame, XYPair, read_header, read_image, save_dataset
from mxio.formats import cbf
from mxio.formats.eiger import EigerSeries, EigerStream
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

    def test_cbf_roundtrip_dtypes_big_endian_and_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for dtype in (numpy.int32, numpy.uint32, numpy.int16, numpy.uint16, numpy.dtype(">i4")):
                pixels = numpy.arange(12 * 16, dtype=dtype).reshape(12, 16)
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
                out_path = Path(tmpdir) / f"synth_{numpy.dtype(dtype).str.lstrip('><=|')}_0001.cbf"
                cbf.CBFDataSet.save_frame(out_path, frame)

                with DataSet.new_from_file(out_path) as dset:
                    self.assertTrue(dset.frame.data.flags.writeable)
                    numpy.testing.assert_array_equal(dset.frame.data, pixels)

            bad_path = Path(tmpdir) / "corrupt_0001.cbf"
            bad_path.write_bytes(b"###CBF: VERSION 1.5\nnot valid cbf\n")
            with self.assertRaises(cbf.CBFError):
                cbf.CBFDataSet().read_file(bad_path)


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

    def test_save_dataset_nxmx_round_trip_and_mcstas_geometry(self):
        geom = Geometry(
            detector=((0.98, 0.1, 0.17), (-0.1, 0.99, 0.05)),
            goniometer=(0.0, 1.0, 0.0),
            beam=(0.02, -0.01, 0.9997),
            polarization=(1.0, 0.0, 0.0),
        )
        frames = [
            ImageFrame(
                detector="Custom Detector",
                format="SMV",
                filename=f"run_{i:04d}.img",
                pixel_size=XYPair(0.075, 0.075),
                center=XYPair(8.5, 6.25),
                size=XYPair(16, 12),
                distance=180.0,
                two_theta=12.5,
                exposure=0.25,
                wavelength=1.05,
                start_angle=-0.5 + i * 1.0,  # symmetric around 0.0 for 2 frames
                delta_angle=1.0,
                cutoff_value=50000,
                geometry=geom,
                serial_number="SN-42",
                sensor_thickness=0.45,
                data=numpy.full((12, 16), 100 + i * 10, dtype=numpy.int32),
            )
            for i in range(2)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            master_path = Path(tmpdir) / "run_master.h5"
            out = save_dataset(master_path, frames)
            self.assertEqual(out, master_path)
            chunk_path = Path(tmpdir) / "run_data_000001.h5"
            self.assertTrue(master_path.exists())
            self.assertTrue(chunk_path.exists())

            # Verify on-disk NXmx / McStas / relative link / dtype invariants
            with h5py.File(master_path, "r") as h5f:
                self.assertEqual(h5f["/entry/definition"][()], b"NXmx")
                self.assertEqual(h5f["/entry/instrument/detector/sensor_material"][()], b"Si")
                link = h5f.get("/entry/data/data_000001", getlink=True)
                self.assertIsInstance(link, h5py.ExternalLink)
                self.assertEqual(link.filename, "run_data_000001.h5")
                self.assertEqual(link.path, "/entry/data/data")
                fast_vec = h5f["/entry/instrument/detector/module/fast_pixel_direction"].attrs["vector"]
                numpy.testing.assert_allclose(fast_vec, [-0.98, -0.1, 0.17])
                gonio_vec = h5f["/entry/sample/transformations/omega"].attrs["vector"]
                numpy.testing.assert_allclose(gonio_vec, [0.0, -1.0, 0.0])

            with h5py.File(chunk_path, "r") as cf:
                self.assertEqual(cf["/entry/data/data"].dtype, numpy.int32)
                self.assertEqual(int(cf["/entry/data/data"].attrs["image_nr_low"]), 1)
                self.assertEqual(int(cf["/entry/data/data"].attrs["image_nr_high"]), 2)

            # Read back and verify lossless round-trip including symmetric omega crossing 0
            with DataSet.new_from_file(master_path, frame=1) as dset:
                self.assertIsInstance(dset, HDF5DataSet)
                self.assertEqual(dset.format, "NXmx")
                self.assertEqual(dset.size, 2)
                numpy.testing.assert_array_equal(dset.series, numpy.array([1, 2]))
                self.assertAlmostEqual(dset.frame.distance, 180.0)
                self.assertAlmostEqual(dset.frame.pixel_size.x, 0.075)
                self.assertAlmostEqual(dset.frame.sensor_thickness, 0.45)
                self.assertAlmostEqual(dset.frame.two_theta, 12.5)
                self.assertAlmostEqual(dset.frame.start_angle, -0.5)
                self.assertAlmostEqual(dset.frame.delta_angle, 1.0)
                self.assertEqual(dset.frame.serial_number, "SN-42")
                self.assertEqual(dset.frame.cutoff_value, 50000)
                self.assertEqual(int(dset.frame.data[0, 0]), 100)
                numpy.testing.assert_allclose(dset.frame.geometry.detector[0], geom.detector[0])
                numpy.testing.assert_allclose(dset.frame.geometry.detector[1], geom.detector[1])
                numpy.testing.assert_allclose(dset.frame.geometry.goniometer, geom.goniometer)
                numpy.testing.assert_allclose(dset.frame.geometry.beam, geom.beam)
                numpy.testing.assert_allclose(dset.frame.geometry.polarization, geom.polarization)

                f2 = dset.get_frame(2)
                self.assertAlmostEqual(f2.start_angle, 0.5)
                self.assertEqual(int(f2.data[0, 0]), 110)

            # Overwrite protection
            with self.assertRaises(FileExistsError):
                save_dataset(master_path, frames)
            save_dataset(master_path, frames, overwrite=True)

    def test_save_dataset_multichunk_sparse_sweeps_and_options(self):
        class _SparseMemDataSet(DataSet):
            def __init__(self, frames_by_idx: dict[int, ImageFrame]):
                super().__init__()
                self._frames = frames_by_idx
                self.series = numpy.array(sorted(frames_by_idx), dtype=int)
                self.size = len(self.series)

            def setup(self) -> None:
                pass

            def _load_frame(self, index: int):
                f = self._frames[index]
                return {}, f.data

            @classmethod
            def identify(cls, file, extension):
                return ()

            def get_frame(self, index: int):
                return self._frames.get(index)

        def _make_frame(val: int, angle: float, dtype=numpy.uint16) -> ImageFrame:
            return ImageFrame(
                detector="TestDet",
                format="SMV",
                filename=f"f_{val}.img",
                pixel_size=XYPair(0.1, 0.1),
                center=XYPair(4.0, 4.0),
                size=XYPair(8, 8),
                distance=100.0,
                two_theta=0.0,
                exposure=0.1,
                wavelength=1.0,
                start_angle=angle,
                delta_angle=0.5,
                cutoff_value=65000,
                geometry=Geometry(),
                data=numpy.full((8, 8), val, dtype=dtype),
            )

        sparse = _SparseMemDataSet(
            {
                1: _make_frame(1, 0.0),
                2: _make_frame(2, 0.5),
                3: _make_frame(3, 1.0),
                10: _make_frame(10, 5.0),
                11: _make_frame(11, 5.5),
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Sparse sweeps + frames_per_file=2 -> data_000001 (1..2), data_000002 (3..3), data_000003 (10..11)
            master_path = Path(tmpdir) / "sparse_master.h5"
            HDF5DataSet.save_dataset(
                master_path, sparse, frames_per_file=2, compression="gzip"
            )
            self.assertTrue((Path(tmpdir) / "sparse_data_000001.h5").exists())
            self.assertTrue((Path(tmpdir) / "sparse_data_000002.h5").exists())
            self.assertTrue((Path(tmpdir) / "sparse_data_000003.h5").exists())

            with DataSet.new_from_file(master_path) as dset:
                numpy.testing.assert_array_equal(dset.series, numpy.array([1, 2, 3, 10, 11]))
                self.assertEqual(dset.size, 5)
                self.assertEqual(dset.index, 1)
                self.assertEqual(dset.frame.sensor_thickness, 0.0)
                self.assertAlmostEqual(dset.get_frame(10).start_angle, 5.0)
                self.assertEqual(int(dset.get_frame(10).data[0, 0]), 10)
                self.assertAlmostEqual(dset.get_frame(11).start_angle, 5.5)
                self.assertIsNone(dset.get_frame(5))

            hdr_10 = read_header(master_path, frame=10)
            self.assertAlmostEqual(hdr_10["start_angle"], 5.0)

            # Eiger HDF5 schema + uncompressed + float32 dtype preserved
            eiger_path = Path(tmpdir) / "eiger_out.h5"
            f_float = _make_frame(7, 2.0, dtype=numpy.float32)
            save_dataset(eiger_path, [f_float], schema="hdf5", compression=None)
            with h5py.File(Path(tmpdir) / "eiger_out_data_000001.h5", "r") as cf:
                self.assertEqual(cf["/entry/data/data"].dtype, numpy.float32)
                self.assertIsNone(cf["/entry/data/data"].compression)
            with DataSet.new_from_file(eiger_path) as edset:
                self.assertEqual(edset.format, "HDF5")
                self.assertEqual(int(edset.frame.data[0, 0]), 7)

            # Empty input raises ValueError
            with self.assertRaises(ValueError):
                save_dataset(Path(tmpdir) / "empty.h5", [])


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


class TestHighLevelEigerStream(unittest.TestCase):
    @staticmethod
    def _make_header_parts(series: int = 1, nimages: int = 2) -> list[bytes]:
        preamble = json.dumps({"htype": "dheader-1.0", "series": series}).encode("utf-8")
        info = json.dumps(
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
                "nimages": nimages,
                "ntrigger": 1,
            }
        ).encode("utf-8")
        return [preamble, info]

    @staticmethod
    def _make_image_parts(frame_idx: int, value_offset: int = 0) -> tuple[list[bytes], numpy.ndarray]:
        import lz4.block

        pixels = (numpy.arange(48, dtype=numpy.uint16) + value_offset).reshape(6, 8)
        compressed = lz4.block.compress(pixels.tobytes(), store_size=False)
        info = json.dumps({"htype": "dimage-1.0", "frame": frame_idx}).encode("utf-8")
        meta = json.dumps({"type": "uint16", "shape": [8, 6], "encoding": "lz4<"}).encode("utf-8")
        return [info, meta, compressed], pixels

    @staticmethod
    def _make_series_end_parts(series: int = 1) -> list[bytes]:
        return [json.dumps({"htype": "dseries_end-1.0", "series": series}).encode("utf-8")]

    def test_legacy_directory_arg_remains_offline(self):
        stream_str = EigerStream("/tmp/eiger-data")
        self.assertEqual(stream_str.directory, Path("/tmp/eiger-data"))
        self.assertFalse(stream_str.is_connected)
        self.assertIsNone(stream_str.endpoint)

        stream_path = EigerStream(Path("/tmp/eiger-path"))
        self.assertEqual(stream_path.directory, Path("/tmp/eiger-path"))
        self.assertFalse(stream_path.is_connected)

        with self.assertRaises(ValueError):
            EigerStream("/tmp/a", directory="/tmp/b")

        with self.assertRaises(RuntimeError):
            stream_str.next_frame()

    def test_pull_iteration_and_context_manager(self):
        import zmq

        ctx = zmq.Context()
        endpoint = "inproc://eiger-pull-iter"
        push = ctx.socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 0)
        push.bind(endpoint)
        try:
            with EigerStream(endpoint, socket_type="PULL", timeout=1.0, context=ctx) as stream:
                self.assertTrue(stream.is_connected)

                push.send_multipart(self._make_header_parts(series=3, nimages=2))
                img0, px0 = self._make_image_parts(0, value_offset=10)
                img1, px1 = self._make_image_parts(1, value_offset=20)
                push.send_multipart(img0)
                push.send_multipart([json.dumps({"htype": "dconfig-1.0"}).encode("utf-8")])
                push.send_multipart(img1)
                push.send_multipart(self._make_series_end_parts(series=3))

                frames = list(stream)
                self.assertEqual(len(frames), 2)
                self.assertEqual(stream.name, "series-3")
                self.assertEqual(stream.size, 2)
                numpy.testing.assert_array_equal(frames[0].data, px0.view(numpy.int16))
                numpy.testing.assert_array_equal(frames[1].data, px1.view(numpy.int16))

            self.assertFalse(stream.is_connected)
        finally:
            push.close(linger=0)
            ctx.term()

    def test_mid_series_join_skips_frames_until_header(self):
        import zmq

        ctx = zmq.Context()
        endpoint = "inproc://eiger-mid-join"
        push = ctx.socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 0)
        push.bind(endpoint)
        try:
            with EigerStream(endpoint, "PULL", timeout=1.0, context=ctx) as stream:
                orphan_img, _ = self._make_image_parts(9, value_offset=99)
                push.send_multipart(orphan_img)
                push.send_multipart(self._make_series_end_parts(series=0))
                push.send_multipart(self._make_header_parts(series=2, nimages=1))
                valid_img, valid_px = self._make_image_parts(0, value_offset=5)
                push.send_multipart(valid_img)
                push.send_multipart(self._make_series_end_parts(series=2))

                with self.assertLogs("mxio.formats.eiger", level="WARNING"):
                    frames = list(stream)

                self.assertEqual(len(frames), 1)
                self.assertEqual(stream.name, "series-2")
                numpy.testing.assert_array_equal(frames[0].data, valid_px.view(numpy.int16))
        finally:
            push.close(linger=0)
            ctx.term()

    def test_continuous_frames_across_multiple_series(self):
        import zmq

        ctx = zmq.Context()
        endpoint = "inproc://eiger-continuous"
        push = ctx.socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 0)
        push.bind(endpoint)
        try:
            with EigerStream(endpoint, socket_type="PULL", timeout=1.0, context=ctx) as stream:
                push.send_multipart(self._make_header_parts(series=1, nimages=1))
                img1, _ = self._make_image_parts(0, value_offset=1)
                push.send_multipart(img1)
                push.send_multipart(self._make_series_end_parts(series=1))

                push.send_multipart(self._make_header_parts(series=2, nimages=1))
                img2, _ = self._make_image_parts(0, value_offset=2)
                push.send_multipart(img2)
                push.send_multipart(self._make_series_end_parts(series=2))

                collected = []
                for frame in stream.frames(continuous=True):
                    collected.append((stream.name, frame))
                    if len(collected) == 2:
                        break

                self.assertEqual([name for name, _ in collected], ["series-1", "series-2"])
        finally:
            push.close(linger=0)
            ctx.term()

    def test_iter_series_and_early_break_draining(self):
        import zmq

        ctx = zmq.Context()
        endpoint = "inproc://eiger-iter-series"
        push = ctx.socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 0)
        push.bind(endpoint)
        try:
            with EigerStream(endpoint, socket_type="PULL", timeout=1.0, context=ctx) as stream:
                push.send_multipart(self._make_header_parts(series=10, nimages=2))
                s10_f0, _ = self._make_image_parts(0, value_offset=100)
                s10_f1, _ = self._make_image_parts(1, value_offset=101)
                push.send_multipart(s10_f0)
                push.send_multipart(s10_f1)
                push.send_multipart(self._make_series_end_parts(series=10))

                push.send_multipart(self._make_header_parts(series=11, nimages=1))
                s11_f0, px11 = self._make_image_parts(0, value_offset=200)
                push.send_multipart(s11_f0)
                push.send_multipart(self._make_series_end_parts(series=11))

                seen = []
                for s in stream.iter_series():
                    self.assertIsInstance(s, EigerSeries)
                    if s.name == "series-10":
                        first = next(iter(s))
                        seen.append((s.name, s.size, [first]))
                    else:
                        frames = list(s)
                        seen.append((s.name, s.size, frames))
                        break

                self.assertEqual(len(seen), 2)
                self.assertEqual(seen[0][0], "series-10")
                self.assertEqual(seen[0][1], 2)
                self.assertEqual(len(seen[0][2]), 1)
                self.assertEqual(seen[1][0], "series-11")
                self.assertEqual(seen[1][1], 1)
                numpy.testing.assert_array_equal(seen[1][2][0].data, px11.view(numpy.int16))
        finally:
            push.close(linger=0)
            ctx.term()

    def test_sub_socket_and_timeout(self):
        import zmq

        ctx = zmq.Context()
        endpoint = "inproc://eiger-sub-timeout"
        pub = ctx.socket(zmq.XPUB)
        pub.setsockopt(zmq.LINGER, 0)
        pub.setsockopt(zmq.RCVTIMEO, 1000)
        pub.bind(endpoint)
        try:
            with EigerStream(
                endpoint,
                socket_type="SUB",
                timeout=0.05,
                context=ctx,
            ) as stream:
                sub_event = pub.recv()
                self.assertEqual(sub_event, b"\x01")

                with self.assertRaises(TimeoutError):
                    stream.next_frame()

                pub.send_multipart(self._make_header_parts(series=5, nimages=1))
                img, px = self._make_image_parts(0, value_offset=33)
                pub.send_multipart(img)
                pub.send_multipart(self._make_series_end_parts(series=5))

                frame = stream.next_frame()
                self.assertIsNotNone(frame)
                numpy.testing.assert_array_equal(frame.data, px.view(numpy.int16))
                self.assertIsNone(stream.next_frame())
        finally:
            pub.close(linger=0)
            ctx.term()

    def test_pull_bind_mode_and_reconnect(self):
        import zmq

        ctx = zmq.Context()
        endpoint = "inproc://eiger-pull-bind"
        try:
            stream = EigerStream(
                endpoint,
                socket_type=zmq.PULL,
                timeout=1.0,
                bind=True,
                context=ctx,
            )
            push = ctx.socket(zmq.PUSH)
            push.setsockopt(zmq.LINGER, 0)
            push.connect(endpoint)
            try:
                push.send_multipart(self._make_header_parts(series=8, nimages=1))
                img, px = self._make_image_parts(0, value_offset=7)
                push.send_multipart(img)
                push.send_multipart(self._make_series_end_parts(series=8))

                frames = list(stream)
                self.assertEqual(len(frames), 1)
                numpy.testing.assert_array_equal(frames[0].data, px.view(numpy.int16))
            finally:
                push.close(linger=0)
                stream.close()
            self.assertFalse(stream.is_connected)
        finally:
            ctx.term()

    def test_invalid_socket_type_and_timeout_and_missing_pyzmq(self):
        from unittest import mock

        with self.assertRaises(ValueError):
            EigerStream("inproc://bad-type", socket_type="REQ")

        with self.assertRaises(ValueError):
            EigerStream("inproc://bad-timeout", timeout=-1.0)

        with mock.patch(
            "mxio.formats.eiger._import_zmq",
            side_effect=ImportError("pyzmq is required"),
        ):
            with self.assertRaises(ImportError):
                EigerStream("tcp://eiger-host:9999", socket_type="PULL")


class TestPixelMask(unittest.TestCase):
    @staticmethod
    def _make_frame(data: numpy.ndarray, fmt: str = "SMV", start_angle: float = 0.0) -> ImageFrame:
        ny, nx = data.shape
        return ImageFrame(
            filename="test_0001.img",
            format=fmt,
            detector="TEST",
            size=XYPair(nx, ny),
            pixel_size=XYPair(0.1, 0.1),
            exposure=1.0,
            wavelength=1.0,
            distance=100.0,
            center=XYPair(nx / 2.0, ny / 2.0),
            two_theta=0.0,
            start_angle=start_angle,
            delta_angle=0.5,
            cutoff_value=65535,
            geometry=Geometry(
                detector=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                goniometer=(1.0, 0.0, 0.0),
                beam=(0.0, 0.0, 1.0),
                polarization=(0.0, 1.0, 0.0),
            ),
            average=0.0,
            minimum=0.0,
            maximum=0.0,
            overloads=0,
            sigma=0.0,
            data=data,
        )

    @staticmethod
    def _stream_header(
        extra_parts: list[bytes] | None = None,
    ) -> list[bytes]:
        preamble = json.dumps({"series": 1}).encode("utf-8")
        info = json.dumps(
            {
                "description": "Eiger 4M",
                "detector_number": "E-01",
                "two_theta_start": 0.0,
                "x_pixel_size": 0.000075,
                "y_pixel_size": 0.000075,
                "count_time": 0.05,
                "wavelength": 0.98,
                "detector_distance": 0.2,
                "beam_center_x": 2.0,
                "beam_center_y": 1.5,
                "sensor_thickness": 0.00045,
                "x_pixels_in_detector": 4,
                "y_pixels_in_detector": 3,
                "bit_depth_readout": 16,
                "nframes_sum": 1,
                "omega_start": 0.0,
                "omega_increment": 0.5,
                "nimages": 2,
                "ntrigger": 1,
            }
        ).encode("utf-8")
        parts = [preamble, info]
        if extra_parts:
            parts.extend(extra_parts)
        return parts

    def test_master_file_layout_both_schemas(self):
        pixels = numpy.full((3, 4), 10, dtype=numpy.uint16)
        frame = self._make_frame(pixels, fmt="SMV")

        for schema in ("nxmx", "hdf5"):
            with self.subTest(schema=schema), tempfile.TemporaryDirectory() as tmpdir:
                master_path = Path(tmpdir) / f"run_{schema}_master.h5"
                save_dataset(
                    master_path,
                    [frame],
                    schema=schema,
                    compression="gzip",
                )
                with h5py.File(master_path, "r") as h5f:
                    ds = h5f["/entry/instrument/detector/pixel_mask"]
                    self.assertEqual(ds.dtype, numpy.uint32)
                    self.assertEqual(ds.shape, (3, 4))
                    self.assertIsNone(ds.chunks)
                    self.assertIsNone(ds.compression)
                    numpy.testing.assert_array_equal(ds[()], numpy.zeros((3, 4), dtype=numpy.uint32))

                    link = h5f.get("/entry/instrument/detector/detectorSpecific/pixel_mask", getlink=True)
                    self.assertIsInstance(link, h5py.HardLink)
                    self.assertEqual(
                        h5f["/entry/instrument/detector/detectorSpecific/pixel_mask"].id,
                        ds.id,
                    )

                    applied = h5f["/entry/instrument/detector/pixel_mask_applied"]
                    self.assertEqual(applied.shape, ())
                    self.assertEqual(applied.dtype, numpy.uint8)
                    self.assertEqual(int(applied[()]), 0)

                hdr = read_header(master_path)
                self.assertNotIn("pixel_mask", hdr)

    def test_derivation_rules_and_first_frame_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Unsigned uint16 with 65535 -> all-zero mask
            u16 = numpy.array([[0, 65535], [10, 65535]], dtype=numpy.uint16)
            m1 = Path(tmpdir) / "u16_master.h5"
            save_dataset(m1, [self._make_frame(u16, fmt="SMV")], compression=None)
            with read_image(m1) as dset:
                numpy.testing.assert_array_equal(dset.pixel_mask, numpy.zeros((2, 2), dtype=numpy.uint32))

            # 2. Signed view (HDF5/NXmx/Eiger Stream): -1 -> 0x1, <= -2 ignored
            for fmt in ("HDF5", "NXmx", "Eiger Stream"):
                arr = numpy.array([[-1, -2], [-100, 5]], dtype=numpy.int16)
                out = Path(tmpdir) / f"{fmt.replace(' ', '_')}_master.h5"
                save_dataset(out, [self._make_frame(arr, fmt=fmt)], compression=None)
                with read_image(out) as dset:
                    expected = numpy.array([[1, 0], [0, 0]], dtype=numpy.uint32)
                    numpy.testing.assert_array_equal(dset.pixel_mask, expected)

            # 3. Other signed format: -1 -> 0x1, <= -2 -> 0x2; first frame only
            f1 = self._make_frame(numpy.array([[-1, -2], [-5, 7]], dtype=numpy.int32), fmt="CBF", start_angle=0.0)
            f2 = self._make_frame(numpy.array([[1, 2], [3, -1]], dtype=numpy.int32), fmt="CBF", start_angle=0.5)
            m3 = Path(tmpdir) / "cbf_signed_master.h5"
            save_dataset(m3, [f1, f2], compression=None)
            with read_image(m3) as dset:
                expected = numpy.array([[1, 2], [2, 0]], dtype=numpy.uint32)
                numpy.testing.assert_array_equal(dset.pixel_mask, expected)

    def test_source_mask_preserved_verbatim_and_override_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_pixels = numpy.array([[-1, -2], [3, 4]], dtype=numpy.int32)
            src_mask = numpy.array([[0, 0x10], [0, 0]], dtype=numpy.uint32)
            src_path = Path(tmpdir) / "src_master.h5"
            save_dataset(
                src_path,
                [self._make_frame(src_pixels, fmt="CBF")],
                compression=None,
                pixel_mask=src_mask,
            )

            # Preserved verbatim without merging derived pixels
            dst_path = Path(tmpdir) / "dst_master.h5"
            with read_image(src_path) as src_ds:
                save_dataset(dst_path, src_ds, compression=None)
            with read_image(dst_path) as dst_ds:
                numpy.testing.assert_array_equal(dst_ds.pixel_mask, src_mask)

            # pixel_mask=False forces all-zero even when source has mask
            zero_path = Path(tmpdir) / "zero_master.h5"
            with read_image(src_path) as src_ds:
                save_dataset(zero_path, src_ds, compression=None, pixel_mask=False)
            with read_image(zero_path) as zero_ds:
                numpy.testing.assert_array_equal(zero_ds.pixel_mask, numpy.zeros((2, 2), dtype=numpy.uint32))

            # bool override maps True -> 0x2, False -> 0
            bool_path = Path(tmpdir) / "bool_master.h5"
            bool_mask = numpy.array([[True, False], [False, True]])
            save_dataset(bool_path, [self._make_frame(src_pixels, fmt="SMV")], compression=None, pixel_mask=bool_mask)
            with read_image(bool_path) as bool_ds:
                numpy.testing.assert_array_equal(
                    bool_ds.pixel_mask,
                    numpy.array([[2, 0], [0, 2]], dtype=numpy.uint32),
                )

            # Upfront ValueError checks — no output files created
            invalid_cases = [
                True,
                "bad",
                numpy.zeros((4,), dtype=numpy.uint32),
                numpy.zeros((2, 2), dtype=numpy.float32),
                numpy.array([[0, -1], [0, 0]], dtype=numpy.int32),
                numpy.array([[0, 2**32], [0, 0]], dtype=numpy.int64),
                numpy.zeros((3, 3), dtype=numpy.uint32),
            ]
            for idx, bad_mask in enumerate(invalid_cases):
                out_dir = Path(tmpdir) / f"invalid_{idx}"
                out_path = out_dir / "bad_master.h5"
                with self.subTest(bad_mask=bad_mask):
                    with self.assertRaises(ValueError):
                        save_dataset(
                            out_path,
                            [self._make_frame(src_pixels, fmt="SMV")],
                            compression=None,
                            pixel_mask=bad_mask,
                        )
                    self.assertFalse(out_dir.exists())

    def test_hdf5_pixel_mask_precedence_caching_and_anomalies(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_frame = self._make_frame(numpy.zeros((3, 4), dtype=numpy.uint16), fmt="SMV")
            master_path = Path(tmpdir) / "prec_master.h5"
            save_dataset(master_path, [base_frame], compression=None)

            # Distinct masks -> prefers detector/pixel_mask
            with h5py.File(master_path, "r+") as h5f:
                del h5f["/entry/instrument/detector/pixel_mask"]
                del h5f["/entry/instrument/detector/detectorSpecific/pixel_mask"]
                det_mask = numpy.full((3, 4), 1, dtype=numpy.uint32)
                spec_mask = numpy.full((3, 4), 2, dtype=numpy.uint32)
                h5f.create_dataset("/entry/instrument/detector/pixel_mask", data=det_mask)
                h5f.create_dataset("/entry/instrument/detector/detectorSpecific/pixel_mask", data=spec_mask)
            with read_image(master_path) as dset:
                cached = dset.pixel_mask
                numpy.testing.assert_array_equal(cached, det_mask)
            # Still returns cached array after close()
            numpy.testing.assert_array_equal(dset.pixel_mask, det_mask)

            # First access after close() raises RuntimeError
            closed_ds = read_image(master_path)
            closed_ds.close()
            with self.assertRaises(RuntimeError):
                _ = closed_ds.pixel_mask

            # Fallback to detectorSpecific/pixel_mask and safe cast from int64
            with h5py.File(master_path, "r+") as h5f:
                del h5f["/entry/instrument/detector/pixel_mask"]
                del h5f["/entry/instrument/detector/detectorSpecific/pixel_mask"]
                h5f.create_dataset(
                    "/entry/instrument/detector/detectorSpecific/pixel_mask",
                    data=numpy.full((3, 4), 4, dtype=numpy.int64),
                )
            with read_image(master_path) as dset:
                self.assertEqual(dset.pixel_mask.dtype, numpy.uint32)
                numpy.testing.assert_array_equal(dset.pixel_mask, numpy.full((3, 4), 4, dtype=numpy.uint32))

            # Anomalies log warning and cache None
            bad_arrays = [
                numpy.zeros((12,), dtype=numpy.uint32),
                numpy.zeros((2, 2), dtype=numpy.uint32),
                numpy.full((3, 4), -1, dtype=numpy.int32),
                numpy.full((3, 4), 2**32, dtype=numpy.int64),
                numpy.zeros((3, 4), dtype=numpy.float32),
            ]
            for bad_arr in bad_arrays:
                with h5py.File(master_path, "r+") as h5f:
                    if "/entry/instrument/detector/pixel_mask" in h5f:
                        del h5f["/entry/instrument/detector/pixel_mask"]
                    if "/entry/instrument/detector/detectorSpecific/pixel_mask" in h5f:
                        del h5f["/entry/instrument/detector/detectorSpecific/pixel_mask"]
                    h5f.create_dataset("/entry/instrument/detector/pixel_mask", data=bad_arr)
                with self.subTest(bad_dtype=bad_arr.dtype, bad_shape=bad_arr.shape):
                    with read_image(master_path) as dset:
                        with self.assertLogs("mxio.formats.hdf5", level="WARNING"):
                            self.assertIsNone(dset.pixel_mask)
                        self.assertIsNone(dset.pixel_mask)

    def test_file_series_pixel_mask_is_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            smv_path = Path(tmpdir) / "frame_0001.img"
            smv_path.write_bytes(_make_smv_bytes(numpy.zeros((4, 4), dtype=numpy.uint16)))
            with SMVDataSet(smv_path) as dset:
                self.assertIsNone(dset.pixel_mask)

    def test_eiger_stream_dpixelmask_and_anomalies(self):
        stream = EigerStream()
        mask = numpy.arange(12, dtype="<u4").reshape(3, 4)
        flatfield_hdr = json.dumps({"htype": "dflatfield-1.0", "shape": [4, 3], "type": "float32"}).encode("utf-8")
        flatfield_blob = numpy.ones((3, 4), dtype="<f4").tobytes()
        mask_hdr = json.dumps({"htype": "dpixelmask-1.0", "shape": [4, 3], "type": "uint32"}).encode("utf-8")
        mask_blob = mask.tobytes()

        # Reordered after flatfield
        stream.parse_header(self._stream_header([flatfield_hdr, flatfield_blob, mask_hdr, mask_blob]))
        self.assertEqual(stream.pixel_mask.dtype, numpy.uint32)
        numpy.testing.assert_array_equal(stream.pixel_mask, mask)

        # header_detail="basic" resets stale mask to None
        stream.parse_header(self._stream_header())
        self.assertIsNone(stream.pixel_mask)

        # header_detail="none" (< 2 parts) raises ValueError immediately
        with self.assertRaises(ValueError):
            stream.parse_header([json.dumps({"series": 1}).encode("utf-8")])

        # Malformed dpixelmask cases warn, set None, and finish parsing header
        malformed_cases = [
            [mask_hdr],  # missing payload
            [json.dumps({"htype": "dpixelmask-1.0", "shape": [], "type": "undefined"}).encode("utf-8"), b""],
            [mask_hdr, b"\x00" * 4],  # byte-length mismatch
            [json.dumps({"htype": "dpixelmask-1.0", "shape": [4], "type": "uint32"}).encode("utf-8"), b"\x00" * 16],
            [json.dumps({"htype": "dpixelmask-1.0", "shape": [4, 3], "type": "float32"}).encode("utf-8"), b"\x00" * 48],
        ]
        for extra in malformed_cases:
            with self.subTest(extra_len=len(extra)):
                with self.assertLogs("mxio.formats.eiger", level="WARNING"):
                    meta = stream.parse_header(self._stream_header(extra))
                self.assertIsNone(stream.pixel_mask)
                self.assertEqual(meta["detector"], "Eiger 4M")


class TestSyntheticSFRM(unittest.TestCase):
    @staticmethod
    def _make_sfrm_bytes(
        pixels: numpy.ndarray,
        *,
        fmt: int = 100,
        version: int = 15,
        hdrblks: int = 5,
        npixelb: tuple[int, ...] = (2, 1),
        noverfl: tuple[int, ...] = (-1, 0, 0),
        extra_records: list[tuple[str, str]] | None = None,
        overrides: dict[str, str] | None = None,
        tables: bytes = b"",
        trailing_after_eof: bytes = b"",
    ) -> bytes:
        h, w = pixels.shape
        records: list[tuple[str, str]] = [
            ("FORMAT", str(fmt)),
            ("VERSION", str(version)),
            ("HDRBLKS", str(hdrblks)),
            ("TYPE", "UNWARPED"),
            ("MODEL", "MACH3 [541-26-01] with KAPPA [49.99403]"),
            ("NOVERFL", " ".join(str(v) for v in noverfl)),
            ("NOVER64", "1 0 0"),
            ("CUMULAT", "10.000000"),
            ("ELAPSDA", "5.000000 5.000000"),
            ("RANGE", "0.500000"),
            ("START", "345.790009"),
            ("INCREME", "0.500000"),
            ("ANGLES", "344.500000 360.000000 345.790009 20.000000"),
            ("NPIXELB", " ".join(str(v) for v in npixelb)),
            ("NROWS", str(h)),
            ("NCOLS", str(w)),
            ("WORDORD", "0"),
            ("LONGORD", "0"),
            ("CENTER", f"1.0 2.0 {w / 2.0 + 0.5:.4f} {h / 2.0 - 0.25:.4f}"),
            ("DISTANC", "5.000000 5.660000"),
            ("COMPRES", "none"),
            ("LINEAR", "1.000000 0.000000"),
            ("WAVELEN", "1.541838 1.540560 1.544390 1.392220"),
            ("AXIS", "3"),
            ("DETTYPE", "CCD-LDI-PROTEUMF135 55.560000 0.660000 0 0.254000 0.050800 1"),
            ("NEXP", "2 567 64 0 1"),
            ("CCDPARM", "13.9 10.45 40.0 0.0 960000.0"),
            ("AUTORNG", "0.0 0.0 0.0 0.0 960000.0"),
        ]
        if overrides:
            merged: list[tuple[str, str]] = []
            seen: set[str] = set()
            for key, val in records:
                if key in overrides:
                    if overrides[key] is not None:
                        merged.append((key, overrides[key]))
                    seen.add(key)
                else:
                    merged.append((key, val))
            for key, val in overrides.items():
                if key not in seen and val is not None:
                    merged.append((key, val))
            records = merged
        if extra_records:
            records.extend(extra_records)

        header = bytearray()
        for key, val in records:
            rec = f"{key:<7s}:{val}".encode("ascii")
            header.extend(rec[:80].ljust(80, b" "))
        header.extend(b"\x1a\x04")
        if trailing_after_eof:
            header.extend(trailing_after_eof)
        header_len = hdrblks * 512
        if len(header) > header_len:
            raise ValueError("Synthetic header exceeds hdrblks * 512")
        header.extend(b"." * (header_len - len(header)))

        dtype_map = {1: "<u1", 2: "<u2", 4: "<u4"}
        raw_pixels = numpy.asarray(pixels, dtype=dtype_map[npixelb[0]]).tobytes()
        return bytes(header) + raw_pixels + tables

    def test_format100_basic_series_header_and_extension_agnostic_identify(self):
        pixels = numpy.arange(64, dtype=numpy.uint16).reshape(8, 8) + 100
        raw1 = self._make_sfrm_bytes(pixels, overrides={"START": "10.0", "INCREME": "0.5"})
        raw2 = self._make_sfrm_bytes(pixels + 5, overrides={"START": "10.5", "INCREME": "0.5"})

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "series_0001.sfrm"
            p2 = Path(tmpdir) / "series_0002.sfrm"
            p1.write_bytes(raw1)
            p2.write_bytes(raw2)

            with DataSet.new_from_file(p1) as dset:
                self.assertEqual(list(dset.series), [1, 2])
                frame = dset.frame
                self.assertEqual(frame.format, "SFRM")
                self.assertEqual(frame.detector, "CCD-LDI-PROTEUMF135")
                self.assertEqual(frame.serial_number, "541-26-01")
                self.assertEqual(frame.size, XYPair(8, 8))
                expected_px = (10.0 / 55.56) * (512.0 / 8.0)
                self.assertAlmostEqual(frame.pixel_size.x, expected_px, places=6)
                self.assertAlmostEqual(frame.pixel_size.y, expected_px, places=6)
                self.assertAlmostEqual(frame.distance, 56.6, places=6)
                rad = numpy.radians(-15.5)
                expected_cx = 4.5 + (56.6 / expected_px) * numpy.tan(rad)
                self.assertAlmostEqual(frame.center.x, expected_cx, places=4)
                self.assertAlmostEqual(frame.center.y, 8.0 - 3.75, places=4)
                self.assertAlmostEqual(frame.wavelength, 1.541838, places=6)
                self.assertAlmostEqual(frame.two_theta, -15.5, places=6)
                numpy.testing.assert_allclose(
                    frame.geometry.detector[0],
                    (numpy.cos(rad), 0.0, numpy.sin(rad)),
                    atol=1e-6,
                )
                numpy.testing.assert_allclose(frame.geometry.detector[1], (0.0, 1.0, 0.0), atol=1e-6)
                numpy.testing.assert_allclose(frame.geometry.beam, (0.0, 0.0, 1.0), atol=1e-6)
                chi_rad = numpy.radians(20.0)
                numpy.testing.assert_allclose(
                    frame.geometry.goniometer,
                    (-numpy.sin(chi_rad), numpy.cos(chi_rad), 0.0),
                    atol=1e-6,
                )
                self.assertAlmostEqual(frame.start_angle, 10.0, places=6)
                self.assertAlmostEqual(frame.delta_angle, 0.5, places=6)
                self.assertAlmostEqual(frame.exposure, 10.0, places=6)
                self.assertAlmostEqual(frame.cutoff_value, 960000.0, places=4)
                self.assertEqual(frame.data.dtype, numpy.int32)
                numpy.testing.assert_array_equal(frame.data, pixels.astype(numpy.int32))

            hdr_only = read_header(p1, frame=2)
            self.assertNotIn("data", hdr_only)
            self.assertAlmostEqual(hdr_only["start_angle"], 10.5, places=6)

            # Extension-agnostic identification (e.g., .001)
            p_num = Path(tmpdir) / "legacy.001"
            p_num.write_bytes(raw1)
            with DataSet.new_from_file(p_num) as dset_num:
                self.assertEqual(dset_num.frame.format, "SFRM")

    @staticmethod
    def _pad16(buf: bytes) -> bytes:
        rem = len(buf) % 16
        return buf if rem == 0 else buf + b"\x00" * (16 - rem)

    def test_format100_1byte_chained_over16_and_over32_tables(self):
        # 4x4 1-byte raster: two pixels == 255 -> over16 = [300, 65535]; over32 = [123456]
        raster = numpy.array(
            [
                [10, 20, 255, 40],
                [50, 60, 70, 80],
                [90, 255, 110, 120],
                [130, 140, 150, 160],
            ],
            dtype=numpy.uint8,
        )
        over16 = self._pad16(numpy.array([300, 65535], dtype="<u2").tobytes())
        over32 = self._pad16(numpy.array([123456], dtype="<u4").tobytes())
        raw = self._make_sfrm_bytes(
            raster,
            npixelb=(1, 1),
            noverfl=(-1, 2, 1),
            tables=over16 + over32,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "f100_1b_0001.sfrm"
            p.write_bytes(raw)
            with DataSet.new_from_file(p) as dset:
                expected = raster.astype(numpy.int32)
                expected[0, 2] = 300
                expected[2, 1] = 123456
                self.assertEqual(dset.frame.data.dtype, numpy.int32)
                numpy.testing.assert_array_equal(dset.frame.data, expected)

    def test_format100_2byte_baseline_signed_underflow_and_over32(self):
        # Baseline = 64; zeros are underflows (un-subtracted values: -5, 40), 65535 -> over32 = [70000]
        # Non-zero pixels had baseline subtracted on disk, so decoder adds +64 to them
        raster = numpy.array(
            [
                [0, 10, 20, 65535],
                [30, 0, 40, 50],
            ],
            dtype=numpy.uint16,
        )
        under = self._pad16(numpy.array([-5, 40], dtype="<i1").tobytes())
        over32 = self._pad16(numpy.array([70000], dtype="<u4").tobytes())
        raw = self._make_sfrm_bytes(
            raster,
            npixelb=(2, 1),
            noverfl=(2, 0, 1),
            tables=under + over32,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "f100_2b_0001.sfrm"
            p.write_bytes(raw)
            with DataSet.new_from_file(p) as dset:
                expected = numpy.array(
                    [
                        [-5, 74, 84, 70064],
                        [94, 40, 104, 114],
                    ],
                    dtype=numpy.int32,
                )
                self.assertEqual(dset.frame.data.dtype, numpy.int32)
                numpy.testing.assert_array_equal(dset.frame.data, expected)

    def test_format100_4byte_pixels(self):
        raster = numpy.array([[0, 100000], [200000, 300000]], dtype=numpy.uint32)
        raw = self._make_sfrm_bytes(raster, npixelb=(4, 0), noverfl=(-1, 0, 0))
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "f100_4b_0001.sfrm"
            p.write_bytes(raw)
            with DataSet.new_from_file(p) as dset:
                self.assertEqual(dset.frame.data.dtype, numpy.int32)
                numpy.testing.assert_array_equal(dset.frame.data, raster.astype(numpy.int32))

    def test_format86_ascii_overflows_and_dettype_distanc_fallbacks(self):
        raster = numpy.array([[10, 255, 30], [255, 50, 60]], dtype=numpy.uint8)
        # 16-byte ASCII entries: 9-char value + 7-char flat index (unsorted order)
        ascii_table = f"{123456:9d}{3:7d}{98765:9d}{1:7d}".encode("ascii").ljust(512, b"\x00")
        raw = self._make_sfrm_bytes(
            raster,
            fmt=86,
            version=7,
            hdrblks=5,
            npixelb=(1,),
            noverfl=(2,),
            overrides={
                "DETTYPE": "CCD-PXL-2K",
                "DISTANC": "6.000000",
                "CENTER": "1.5 1.0",
                "TYPE": "RAW",
                "AUTORNG": None,
                "CCDPARM": None,
                "MODEL": "SMART",
            },
            tables=ascii_table,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "smart_0001.gfrm"
            p.write_bytes(raw)
            with DataSet.new_from_file(p) as dset:
                frame = dset.frame
                self.assertEqual(frame.format, "SFRM")
                self.assertEqual(frame.detector, "CCD-PXL-2K")
                self.assertEqual(frame.serial_number, "00-000")
                expected_px = (10.0 / 56.02) * (512.0 / 2.0)
                self.assertAlmostEqual(frame.pixel_size.x, expected_px, places=6)
                # DISTANC[0]=6.0 + CmToGrid(CCD-PXL-2K)=0.8 -> 68.0 mm
                self.assertAlmostEqual(frame.distance, 68.0, places=6)
                expected_cx = 1.5 + (68.0 / expected_px) * numpy.tan(numpy.radians(-15.5))
                self.assertAlmostEqual(frame.center.x, expected_cx, places=4)
                self.assertAlmostEqual(frame.center.y, 2.0 - 1.0, places=4)
                self.assertAlmostEqual(frame.cutoff_value, 65535.0, places=4)
                expected = numpy.array([[10, 98765, 30], [123456, 50, 60]], dtype=numpy.int32)
                numpy.testing.assert_array_equal(frame.data, expected)

    def test_format86_v8_submnemonics_and_missing_dettype_default(self):
        raster = numpy.ones((4, 4), dtype=numpy.uint16)
        raw_v8 = self._make_sfrm_bytes(
            raster,
            fmt=86,
            version=8,
            npixelb=(2,),
            noverfl=(0,),
            overrides={
                "DETTYPE": "CCD-PXL PIXPERCM:80.0 CMTOGRID:0.75",
                "DISTANC": "10.0",
            },
        )
        raw_missing = self._make_sfrm_bytes(
            raster,
            fmt=86,
            version=7,
            npixelb=(2,),
            noverfl=(0,),
            overrides={"DETTYPE": None, "DISTANC": "10.0"},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "v8_0001.sfrm"
            p2 = Path(tmpdir) / "mw_0001.sfrm"
            p1.write_bytes(raw_v8)
            p2.write_bytes(raw_missing)

            h1 = read_header(p1)
            self.assertAlmostEqual(h1["pixel_size"]["x"], (10.0 / 80.0) * (512.0 / 4.0), places=6)
            self.assertAlmostEqual(h1["distance"], 107.5, places=6)

            h2 = read_header(p2)
            self.assertEqual(h2["detector"], "MULTIWIRE")
            self.assertAlmostEqual(h2["pixel_size"]["x"], (10.0 / 47.5) * (512.0 / 4.0), places=6)
            self.assertAlmostEqual(h2["distance"], 120.0, places=6)

    def test_header_edge_cases_eof_non_mult5_hdrblks_and_multitoken_nrows(self):
        raster = numpy.arange(16, dtype=numpy.uint16).reshape(4, 4)
        # Put a bogus START record after the \x1a\x04 terminator to ensure parsing stops at EOF
        stale_rec = f"{'START':<7s}:999.0".encode("ascii").ljust(80, b" ")
        raw = self._make_sfrm_bytes(
            raster,
            hdrblks=6,  # not a multiple of 5 (valid in Format 100)
            overrides={
                "START": "42.0",
                "NROWS": "4 1,-0.0014,",
                "NCOLS": "4 1",
            },
            extra_records=[
                ("CELL", "10.0 20.0 30.0 90.0 90.0"),
                ("CELL", "120.0"),
                ("DETPAR", "0 0 0 0.1 0.2"),
                ("DETPAR", "-0.3"),
            ],
            trailing_after_eof=b" " * 78 + stale_rec,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "edge_0001.sfrm"
            p.write_bytes(raw)
            with DataSet.new_from_file(p) as dset:
                self.assertEqual(dset.frame.size, XYPair(4, 4))
                self.assertAlmostEqual(dset.frame.start_angle, 42.0, places=6)
                numpy.testing.assert_array_equal(dset.frame.data, raster.astype(numpy.int32))

        from mxio.formats.sfrm import _read_raw_header

        fields, hdr_size = _read_raw_header(io.BytesIO(raw))
        self.assertEqual(hdr_size, 6 * 512)
        self.assertEqual(fields["CELL"].split(), ["10.0", "20.0", "30.0", "90.0", "90.0", "120.0"])
        self.assertEqual(fields["DETPAR"].split(), ["0", "0", "0", "0.1", "0.2", "-0.3"])

    def test_fail_fast_validation_errors(self):
        from mxio.formats.sfrm import SFRMDataSet

        raster = numpy.ones((4, 4), dtype=numpy.uint16)

        bad_wordord = self._make_sfrm_bytes(raster, overrides={"WORDORD": "1"})
        with self.assertRaises(ValueError):
            SFRMDataSet.parse_header_stream(io.BytesIO(bad_wordord))

        bad_longord = self._make_sfrm_bytes(raster, overrides={"LONGORD": "1"})
        with self.assertRaises(ValueError):
            SFRMDataSet.parse_header_stream(io.BytesIO(bad_longord))

        bad_compres = self._make_sfrm_bytes(raster, overrides={"COMPRES": "lzw"})
        with self.assertRaises(ValueError):
            SFRMDataSet.parse_header_stream(io.BytesIO(bad_compres))

        # Sentinel/table count mismatch (header claims 1 over32, raster has 0 pixels == 65535)
        over32 = self._pad16(numpy.array([70000], dtype="<u4").tobytes())
        mismatch = self._make_sfrm_bytes(raster, noverfl=(-1, 0, 1), tables=over32)
        with self.assertRaises(ValueError):
            SFRMDataSet().read_stream(io.BytesIO(mismatch))

    def test_sfrm_geometry_axes(self):
        from mxio.formats.sfrm import _build_sfrm_geometry, _transform_beam_center

        # AXIS 1 (2theta) and AXIS 2 (omega): goniometer parallel to vertical omega / 2theta axis (0, 1, 0)
        for axis in (1, 2):
            geom = _build_sfrm_geometry(22.0, axis, [22.0, 30.0, 10.0, 45.0])
            rad = numpy.radians(22.0)
            numpy.testing.assert_allclose(geom.goniometer, (0.0, 1.0, 0.0), atol=1e-6)
            numpy.testing.assert_allclose(
                geom.detector[0], (numpy.cos(rad), 0.0, numpy.sin(rad)), atol=1e-6
            )
            numpy.testing.assert_allclose(geom.detector[1], (0.0, 1.0, 0.0), atol=1e-6)
            center = _transform_beam_center(XYPair(500.0, 520.0), 56.6, 0.09, geom)
            self.assertAlmostEqual(center.x, 500.0 + (56.6 / 0.09) * numpy.tan(rad), places=6)
            self.assertAlmostEqual(center.y, 520.0, places=6)

        # AXIS 4 (chi): beam axis (0, 0, 1) rotated by omega around (0, 1, 0)
        geom_chi = _build_sfrm_geometry(0.0, 4, [0.0, 90.0, 0.0, 0.0])
        numpy.testing.assert_allclose(geom_chi.goniometer, (1.0, 0.0, 0.0), atol=1e-6)

        # AXIS 3 (phi): omega axis rotated by chi around chi_axis (at omega=0)
        geom_phi = _build_sfrm_geometry(-15.5, 3, [344.5, 0.0, 0.0, 90.0])
        numpy.testing.assert_allclose(geom_phi.goniometer, (-1.0, 0.0, 0.0), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
