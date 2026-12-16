import os
import tempfile
import unittest
from pathlib import Path

from mxio import DataSet, read_header
from mxio.formats.cbf import CBFDataSet


def _find_real_data_dir() -> Path | None:
    for candidate in (Path("/data/Xtal/tests"), Path("/home/michel/Work/Test-Data")):
        if candidate.exists():
            return candidate
    return None


REAL_DATA_DIR = _find_real_data_dir()


@unittest.skipUnless(REAL_DATA_DIR is not None, "Local beamline test data directory not available")
class DatasetTestCases(unittest.TestCase):
    def setUp(self) -> None:
        if REAL_DATA_DIR == Path("/data/Xtal/tests"):
            self.test_data = {
                "marccd": REAL_DATA_DIR / "marccd" / "marccd_001.img",
                "smv": REAL_DATA_DIR / "smv" / "smv_1_002.img",
                "cbf": REAL_DATA_DIR / "cbf" / "minicbf_0898.cbf",
                "raxis": REAL_DATA_DIR / "raxis" / "lysozyme_0111060520.osc",
                "hdf5": REAL_DATA_DIR / "hdf5" / "lysotest5_data_000028.h5",
                "nexus": REAL_DATA_DIR / "nexus" / "Mtb_MTR_std_pfGDR_8_2.nxs",
                "mar345": REAL_DATA_DIR / "mar345" / "example.mar2300",
            }
        else:
            self.test_data = {
                "marccd": REAL_DATA_DIR / "marccd" / "insulin_001.img",
                "smv": REAL_DATA_DIR / "smv" / "ALS831_lyso_Gd_010.img",
                "cbf": REAL_DATA_DIR / "cbf" / "thaumatin_0001.cbf",
                "raxis": REAL_DATA_DIR / "raxis" / "lysozyme_0111060100.osc",
                "hdf5": REAL_DATA_DIR / "hdf5" / "thau_8_master.h5",
                "nexus": REAL_DATA_DIR / "nexus" / "xtal_1_5.nxs",
                "mar345": REAL_DATA_DIR / "mar345" / "VTA_01_003.mar2300",
            }

    def _assert_valid_format(self, key: str, *, export_cbf: bool = True) -> None:
        path = self.test_data[key]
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


if __name__ == "__main__":
    unittest.main()
