import tempfile
import unittest
from pathlib import Path

import numpy

from mxio import (
    DataSet,
    Geometry,
    UnknownDataFormat,
    XYPair,
    build_frame,
    compress_sweeps,
    find_sweep,
    parse_sweep_name,
    split_frame_path,
)
from mxio.types import compute_frame_stats, default_geometry


class TestSweepAndPaths(unittest.TestCase):
    def test_split_frame_path_explicit_frame(self):
        path, frame = split_frame_path("/data/run_master.h5", frame=5)
        self.assertEqual(path, Path("/data/run_master.h5"))
        self.assertEqual(frame, 5)

    def test_split_frame_path_pseudo_path(self):
        path, frame = split_frame_path("/nonexistent/run_master.h5/000012")
        self.assertEqual(path, Path("/nonexistent/run_master.h5"))
        self.assertEqual(frame, 12)

    def test_split_frame_path_explicit_overrides_pseudo(self):
        path, frame = split_frame_path("/nonexistent/run_master.h5/000012", frame=3)
        self.assertEqual(path, Path("/nonexistent/run_master.h5"))
        self.assertEqual(frame, 3)

    def test_parse_sweep_name_standard(self):
        res = parse_sweep_name("thaumatin_0001.cbf")
        self.assertEqual(res["name"], "thaumatin")
        self.assertEqual(res["index"], 1)
        self.assertEqual(res["template"], "thaumatin_{field:>04}.cbf")
        self.assertEqual(res["glob"], "thaumatin_????.cbf")
        self.assertTrue(res["pattern"].match("thaumatin_0042.cbf"))
        self.assertIsNone(res["pattern"].match("other_0042.cbf"))

    def test_parse_sweep_name_single_unnumbered(self):
        res = parse_sweep_name("single_image.cbf")
        self.assertEqual(res["name"], "single_image.cbf")
        self.assertEqual(res["index"], 0)
        self.assertEqual(res["pattern"], "")

    def test_find_sweep_long_unseparated_digits_in_process(self):
        siblings = ["lysozyme_0111060100.osc", "lysozyme_0111060101.osc", "lysozyme_0111060102.osc"]
        res = find_sweep(Path("/fake/lysozyme_0111060100.osc"), filenames=siblings)
        self.assertEqual(res["name"], "lysozyme_0111060")
        self.assertEqual(res["index"], 100)
        self.assertEqual(res["template"], "lysozyme_0111060{field:>03}.osc")

    def test_compress_sweeps(self):
        self.assertEqual(compress_sweeps([]), [])
        self.assertEqual(compress_sweeps([1]), [(1, 1)])
        self.assertEqual(compress_sweeps([1, 2, 3, 4, 6, 7, 8, 11]), [(1, 4), (6, 8), (11, 11)])


class TestFrameStatsAndBuilder(unittest.TestCase):
    def test_compute_frame_stats_nonsquare_and_exact_overloads(self):
        # 10 rows x 4 cols: top-left quadrant is [:5, :2] (10 pixels)
        data = numpy.zeros((10, 4), dtype=numpy.int32)
        data[:5, :2] = 10
        data[9, 3] = 500  # overload outside quadrant
        data[0, 0] = 500  # overload inside quadrant
        stats = compute_frame_stats(data, cutoff_value=100)

        # Exact full-frame overload count is 2 (not 4*2=8)
        self.assertEqual(stats["overloads"], 2)
        # Quadrant [:5, :2] has 9 pixels of 10 and 1 pixel of 500 -> mean = 59.0
        self.assertAlmostEqual(stats["average"], 59.0)
        self.assertEqual(stats["maximum"], 500.0)
        self.assertEqual(stats["minimum"], 10.0)

    def test_build_frame_fills_default_geometry_and_stats(self):
        header = {
            "detector": "TEST",
            "format": "TEST",
            "filename": "test_0001.img",
            "pixel_size": XYPair(0.1, 0.1),
            "center": XYPair(5.0, 5.0),
            "size": XYPair(10, 10),
            "distance": 200.0,
            "two_theta": 0.0,
            "exposure": 1.0,
            "wavelength": 1.0,
            "start_angle": 0.0,
            "delta_angle": 0.5,
            "cutoff_value": 1000.0,
        }
        data = numpy.full((10, 10), 42, dtype=numpy.int32)
        frame = build_frame(header, data)
        self.assertIsInstance(frame.geometry, Geometry)
        self.assertEqual(frame.average, 42.0)
        self.assertEqual(frame.overloads, 0)
        self.assertEqual(frame.geometry, default_geometry(0.0))

    def test_unknown_data_format_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bogus = Path(tmpdir) / "unknown.bin"
            bogus.write_bytes(b"NOT A KNOWN DIFFRACTION FORMAT 1234567890")
            with self.assertRaises(UnknownDataFormat):
                DataSet.new_from_file(bogus)


if __name__ == "__main__":
    unittest.main()
