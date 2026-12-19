import os
import re
import tempfile
import unittest
from pathlib import Path

from mxio import DataSet, read_header
from mxio.formats.cbf import CBFDataSet


def _find_real_data_dir() -> Path | None:
    for candidate in (Path("/data/xtal/tests"), Path.home() / "Work" / "Test-Data"):
        if candidate.exists():
            return candidate
    return None


def _find_test_data(path: Path, regex: str) -> Path | None:
    pattern = re.compile(regex)
    if not path.exists():
        return None
    for file_path in path.iterdir():
        if pattern.match(file_path.name):
            return file_path
    return None


REAL_DATA_DIR = _find_real_data_dir()
TEST_DATA_REGEX = {
    "marccd": r"^.*_\d+\.img$",
    "smv": r"^.*_\d+\.img$",
    "cbf": r"^.*_\d+\.cbf$",
    "raxis": r"^.*_\d+\.osc$",
    "hdf5": r"^.*_master.h5$",
    "nexus": r"^.*\.nxs$",
    "mar345": r"^.*_\d+\.mar2300$",
    "sfrm": r"^.*_\d+\.sfrm$",
}


@unittest.skipUnless(REAL_DATA_DIR is not None, "Local beamline test data directory not available")
class DatasetTestCases(unittest.TestCase):
    def setUp(self) -> None:
        self.test_data = {
            "marccd": _find_test_data(REAL_DATA_DIR / "marccd", TEST_DATA_REGEX["marccd"]),
            "smv": _find_test_data(REAL_DATA_DIR / "smv", TEST_DATA_REGEX["smv"]),
            "cbf": _find_test_data(REAL_DATA_DIR / "cbf", TEST_DATA_REGEX["cbf"]),
            "raxis": _find_test_data(REAL_DATA_DIR / "raxis", TEST_DATA_REGEX["raxis"]),
            "hdf5": _find_test_data(REAL_DATA_DIR / "hdf5", TEST_DATA_REGEX["hdf5"]),
            "nexus": _find_test_data(REAL_DATA_DIR / "nexus", TEST_DATA_REGEX["nexus"]),
            "mar345": _find_test_data(REAL_DATA_DIR / "mar345", TEST_DATA_REGEX["mar345"]),
            "sfrm": _find_test_data(REAL_DATA_DIR / "sfrm", TEST_DATA_REGEX["sfrm"]),
        }

    def _assert_valid_format(self, key: str, *, export_cbf: bool = True) -> None:

        path = self.test_data[key]
        if not path or not path.exists():
            self.skipTest(f"Test data for {key} format not found in {REAL_DATA_DIR}")

        with DataSet.new_from_file(path) as dset:
            self.assertIsNotNone(dset.frame)
            frame = dset.frame
            self.assertIsNotNone(frame.data)
            self.assertEqual(frame.data.shape, (int(frame.size.y), int(frame.size.x)))
            self.assertGreater(frame.wavelength, 0.0)
            self.assertGreater(frame.distance, 0.0)

            hdr = read_header(path)
            self.assertNotIn("data", hdr)
            self.assertAlmostEqual(hdr["wavelength"], frame.wavelength, places=4)

            if export_cbf:
                with tempfile.TemporaryDirectory() as tmpdir:
                    out_path = Path(tmpdir) / f"{key}_0001.cbf"
                    CBFDataSet.save_frame(out_path, frame)
                    self.assertTrue(out_path.exists())
                    self.assertGreater(out_path.stat().st_size, 4096)

    def test_marccd_format(self):
        self._assert_valid_format("marccd")

    def test_smv_format(self):
        self._assert_valid_format("smv")

    def test_cbf_format(self):
        self._assert_valid_format("cbf", export_cbf=False)

    def test_raxis_format(self):
        self._assert_valid_format("raxis")

    def test_hdf5_format(self):
        self._assert_valid_format("hdf5")

    def test_nexus_format(self):
        self._assert_valid_format("nexus")

    def test_mar345_format(self):
        self._assert_valid_format("mar345")

    def test_sfrm_format(self):
        self._assert_valid_format("sfrm")
        sample = REAL_DATA_DIR / "sfrm" / "4DD4_01_0001.sfrm"
        if sample.exists():
            import numpy

            with DataSet.new_from_file(sample) as dset:
                frame = dset.frame
                self.assertEqual(frame.format, "SFRM")
                self.assertEqual(frame.detector, "CCD-LDI-PROTEUMF135")
                self.assertEqual(frame.serial_number, "541-26-01")
                self.assertAlmostEqual(frame.distance, 56.6, places=3)
                self.assertAlmostEqual(frame.pixel_size.x, 0.09, places=3)
                self.assertAlmostEqual(frame.two_theta, -15.5, places=3)
                rad = numpy.radians(-15.5)
                expected_cx = 506.869232 + (frame.distance / frame.pixel_size.x) * numpy.tan(rad)
                self.assertAlmostEqual(frame.center.x, expected_cx, places=3)
                self.assertAlmostEqual(frame.center.y, 1024.0 - 499.897034, places=3)
                numpy.testing.assert_allclose(
                    frame.geometry.detector[0],
                    (numpy.cos(rad), 0.0, numpy.sin(rad)),
                    atol=1e-6,
                )
                numpy.testing.assert_allclose(frame.geometry.detector[1], (0.0, 1.0, 0.0), atol=1e-6)
                numpy.testing.assert_allclose(frame.geometry.beam, (0.0, 0.0, 1.0), atol=1e-6)
                self.assertAlmostEqual(numpy.linalg.norm(frame.geometry.goniometer), 1.0, places=6)
                self.assertEqual(frame.data.dtype, numpy.int32)
                self.assertEqual(int(frame.data.max()), 7182)
                self.assertEqual(int(frame.data.sum()), 111736596)


if __name__ == "__main__":
    unittest.main()
