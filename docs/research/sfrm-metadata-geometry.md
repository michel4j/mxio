# Research: Bruker/Siemens SFRM Metadata, Units, and Geometry Mapping

**Ticket:** [michel4j/mxio#3](https://github.com/michel4j/mxio/issues/3)  
**Primary Sources:**
1. **Bruker BIS Frame File Formats Specification** (`BISFrameFileFormats.pdf`, *SAXS / GADDS Software Reference Manual*, Appendix A, M86-E00005-0600, attached to [cctbx/cctbx_project#65](https://github.com/cctbx/cctbx_project/issues/65)).
2. **`cctbx/dxtbx`** (`main` @ `817535a9`): [`FormatBruker.py`](https://github.com/cctbx/dxtbx/blob/817535a9819f995c84d3b728578cfdc244cdf8ad/src/dxtbx/format/FormatBruker.py), [`FormatBrukerModern.py`](https://github.com/cctbx/dxtbx/blob/817535a9819f995c84d3b728578cfdc244cdf8ad/src/dxtbx/format/FormatBrukerModern.py) (including [PR #910](https://github.com/cctbx/dxtbx/pull/910) / commit `18367cae`), [`FormatBrukerFixedChi.py`](https://github.com/cctbx/dxtbx/blob/817535a9819f995c84d3b728578cfdc244cdf8ad/src/dxtbx/format/FormatBrukerFixedChi.py).
3. **`cctbx/cctbx_project`** (`master` @ `f4bdcce4`): [`iotbx/detectors/bruker.py`](https://github.com/cctbx/cctbx_project/blob/f4bdcce4b1c7d290255731f36cf07e5a2a08cb00/iotbx/detectors/bruker.py), [`iotbx/detectors/bruker.cpp`](https://github.com/cctbx/cctbx_project/blob/f4bdcce4b1c7d290255731f36cf07e5a2a08cb00/iotbx/detectors/bruker.cpp).
4. **`silx-kit/fabio`** (`main` @ `7557d5b7`): [`src/fabio/bruker100image.py`](https://github.com/silx-kit/fabio/blob/7557d5b7250953fc6db628d814c8d2e1e91d911b/src/fabio/bruker100image.py), [`src/fabio/brukerimage.py`](https://github.com/silx-kit/fabio/blob/7557d5b7250953fc6db628d814c8d2e1e91d911b/src/fabio/brukerimage.py).
5. **`mxio` codebase**: `mxio/types.py`, `mxio/formats/smv.py`, `mxio/formats/marccd.py`, `mxio/formats/raxis.py`, `mxio/formats/cbf.py`.
6. **Empirical corpus**: `/data/xtal/tests/sfrm/` (777 `.sfrm` frames across 5 runs `4DD4_01`–`4DD4_05`, all Format 100 / Version 15, `CCD-LDI-PROTEUMF135` on `MACH3 [541-26-01] with KAPPA [49.99403]`).

---

## Summary Table: Recommended SFRM → `ImageFrame` Mapping

| `ImageFrame` Field | Units | SFRM Header Source | Formula / Selection Rule |
|---|---|---|---|
| `format` | — | `FORMAT` | `"SFRM"` (or `"SFRM100"` / `"SFRM86"`; check repo ADR/spec) |
| `size` | px | `NCOLS`, `NROWS` | `XYPair(int(NCOLS[0]), int(NROWS[0]))` (`x = cols/fast`, `y = rows/slow`) |
| `pixel_size` | mm | `DETTYPE`, `NROWS` | `px = (10.0 / pix512percm) * (512.0 / nrows)`; `XYPair(px, px)` (with fallback table for Format 86) |
| `distance` | mm | `DISTANC`, `DETTYPE` | `10.0 * DISTANC[1]` if 2nd value present, else `10.0 * (DISTANC[0] + cm_to_grid)` |
| `center` | px | `CENTER`, `TYPE`, `NROWS` | Use `(CENTER[2], CENTER[3])` if 4 values & `"UNWARP"` in `TYPE`, else `(CENTER[0], CENTER[1])`; flip Y: `XYPair(cx, nrows - cy)` |
| `wavelength` | Å | `WAVELEN` | `float(WAVELEN[0])` (Kα weighted mean) |
| `two_theta` | deg | `ANGLES` | `ANGLES[0]` normalized to `(-180.0, 180.0]` via `((v + 180.0) % 360.0) - 180.0` |
| `start_angle` | deg | `START`, `ANGLES`, `AXIS` | `float(START[0])` (fallback `ANGLES[AXIS - 1]` if `START` missing) |
| `delta_angle` | deg | `INCREME`, `RANGE` | `float(INCREME[0])` (signed; fallback `float(RANGE[0])` if `INCREME` missing) |
| `exposure` | s | `CUMULAT`, `ELAPSDA`, `NEXP`, `VERSION` | `CUMULAT` (if `VERSION == 5`, use `ELAPSDA[0]`; if `CUMULAT == 0`, use `ELAPSDA[-1] * NEXP[0]`) |
| `cutoff_value` | counts | `AUTORNG`, `CCDPARM` | `AUTORNG[4]` if `> 0`, else `CCDPARM[4]` if `> 0`, else `65535.0` |
| `detector` | — | `DETTYPE` | `DETTYPE.split()[0]` (fallback `"MULTIWIRE"` per spec, or `"UNKNOWN"`) |
| `serial_number` | — | — (`MODEL`) | `""` or default `"00-000"` (SFRM has no detector S/N; `MODEL` bracketed value is goniometer S/N) |
| `sensor_thickness` | mm | `PHD` (v18+) | `0.0` (default; v18 stores phosphor thickness in `PHD[1]` without documented unit conversion) |

---

## 1. `DETTYPE` and Pixel-Size Calculation

### Specification (`BISFrameFileFormats.pdf`)
- **Format (`§A-6`, pp. A-11–A-12):**
  - Version 7: `DETTYPE` is a string only (default `"MULTIWIRE"` if omitted).
  - Version 8+: `DETTYPE` adds sub-mnemonics `PIXPERCM:` and `CMTOGRID:`.
  - Version 9–10: `DETTYPE: <name> <Pix512PerCM> <CmToGrid> <0.00> <BrassHoleSpacingCm> <BeWindowThicknessCm>`.
  - Version 11+ (Format 100): `DETTYPE: <name> <Pix512PerCM> <CmToGrid> <Circular(0/1)> <BrassHoleSpacingCm> <BeWindowThicknessCm> <AccuratelyTimed(0/1)>`.
- **Scaling formula (`§A-6` p. A-11, `§A-8` p. A-15):**
  > *"For historical reasons, pixpercm is always in vertical 512 mode. If you rotate a rectangular frame image, this value changes by the frame image dimension ratio... For rectangular images, you must use the number of rows."*
  ```
  PixelSizeMm = (10.0 / Pix512PerCM) * (512.0 / NROWS)
  ```
  Note: `NROWS` may have multiple tokens in Version 16+/18+ (e.g., `1024 2` for panel count, or `1024 1,-0.0014,` for CMOS shutterless skew), so always parse `int(NROWS.split()[0])` (`BISFrameFileFormats.pdf` §A-6 p. A-9, §A-7 p. A-14).

### `dxtbx` vs `fabio` Implementations
- **`dxtbx` `FormatBrukerModern.py:147` (`CMOS-PHOTONI*`) & `FormatBrukerFixedChi.py:75`:**
  Uses `pixel_mm = 5.0 / float(DETTYPE.split()[1])`. This **hardcodes `NROWS = 1024`** (`10.0 * 512 / 1024 = 5.0`). It works for PHOTON II (`NROWS = 1024, NCOLS = 768`, verified in `tests/format/test_FormatBrukerModern.py:79`), but produces wrong pixel sizes for `512×512` or `2048×2048` frames.
- **`dxtbx` `FormatBrukerModern.py:156` (DECTRIS PADs in Bruker wrapper):**
  For `DETTYPE` starting with `EIGER`, `QUADRO`, or `DECTRIS-ELA`, `dxtbx` hardcodes `pixel_mm = 0.075` (75 µm) rather than reading `DETTYPE[1]`.
- **`iotbx/detectors/bruker.cpp:131-132` (used by `FormatBruker.py`):**
  `pixsizemm = 5.0 / pixpercm; if (nhoriz == 512) pixsizemm *= 2.0;` — only handles 512 and 1024, and mistakenly branches on `NCOLS` (`nhoriz`) instead of `NROWS`.
- **`silx-kit/fabio` (`brukerimage.py`, `bruker100image.py`):**
  Stores `header["DETTYPE"]` as an unparsed string; does not compute pixel size.

### CCD vs CMOS Detectors & Format 86 Fallback Table
- Both Bruker CCDs (`CCD-LDI-*`, `CCD-PXL-*`) and Bruker CMOS detectors (`CMOS-PHOTON*`) populate `Pix512PerCM` and `CmToGrid` on `DETTYPE` and follow the same `(10.0 / Pix512PerCM) * (512.0 / NROWS)` formula.
- When `DETTYPE` is missing (Format 86 / pre-Version 7) or lacks numeric `Pix512PerCM`/`CmToGrid` fields, `BISFrameFileFormats.pdf` (`§A-6` p. A-11, `§A-8` pp. A-15–G-16) specifies:
  - Missing `DETTYPE` → default `"MULTIWIRE"`.
  - Missing `Pix512PerCM` / `CmToGrid` → look up by `DETTYPE` prefix/name:

| `DETTYPE` | `PIXPERCM` (512 mode) | `CMTOGRID` (cm) |
|---|---:|---:|
| `MULTIWIRE` (default) | `47.5` | `2.0` |
| `CCD-PXL-2K` | `56.02` | `0.8` |
| `CCD-PXL-ARR` | `32.00` | `0.4` |
| `CCD-PXL-KAF1500` | `51.2` | `0.8` |
| `CCD-PXL-L6500N` / `CCD-PXL-L6500F` | `32.00` | `1.5` |
| `CCD-PXL-L6000` | `56.02` | `0.3` |
| `CCD-PXL-KAF2` / `CCD-PXL-KAF` / `CCD-PXL-MSPD` / `CCD-PXL` | `81.92` | `0.8` |
| `CCD-LDI` | `83.333` | `0.8` |

  - In Version 8+ Format 86 headers, `DETTYPE` may contain named sub-mnemonics `PIXPERCM:<val>` and `CMTOGRID:<val>` instead of positional floats; a parser should check for those before falling back to the table.

### Empirical Check (`/data/xtal/tests/sfrm/`)
- All 777 frames: `DETTYPE: CCD-LDI-PROTEUMF135  55.560000   0.660000    0 0.254000    0.050800    1`, `NROWS: 1024`, `NCOLS: 1024`.
- `PixelSizeMm = (10.0 / 55.56) * (512.0 / 1024.0) = 0.0899928 mm` (~90 µm; 1024 px × 0.090 mm = 92.16 mm side, 130.3 mm diagonal for PROTEUM F135).

---

## 2. `DISTANC` (Nominal vs Calibrated, cm → mm)

### Specification (`BISFrameFileFormats.pdf`)
- **`§A-6` p. A-10:**
  - Version 1 (`1R`): Sample-to-detector-face distance in **cm**.
  - Version 11+/12 (`2R`): Adds 2nd value = sample-to-detection-layer (grid/phosphor) distance in **cm**.
- **`§A-8` pp. A-15, G-16:**
  > *"OK, the detector face to sample distance is NOT the distance you want. Instead you want what is commonly called the crystallographic distance or the detector detection layer to sample distance... You want the second field of the DISTANC: header line. If missing, simple take the first field and add the CmToGrid value."*

### `dxtbx` vs `fabio` Implementations
- **`dxtbx` `FormatBrukerModern.py:158` & `FormatBrukerFixedChi.py:77`:** `distance_mm = 10.0 * float(DISTANC.split()[1])` (uses 2nd value directly, converting cm → mm).
- **`iotbx/detectors/bruker.cpp:108` + `bruker.py:23`:** reads 1st value `distance_cm` + `DETTYPE[2]` (`delta` = `CmToGrid`) and computes `10.0 * (distance_cm + distance_delta)`.
- **`fabio`:** stores raw `DISTANC` string in `header["DISTANC"]` without unit conversion.

### Empirical Check (`/data/xtal/tests/sfrm/`)
- All 777 frames: `DISTANC: 5.000000                            5.660000`, `DETTYPE[2]` (`CmToGrid`) = `0.660000`.
- `5.000000 + 0.660000 = 5.660000 cm` → **`56.60 mm`**. Both `10.0 * DISTANC[1]` and `10.0 * (DISTANC[0] + CmToGrid)` agree identically.
- Matches `mxio` convention: `ImageFrame.distance` is in **mm** (`smv.py:73`, `marccd.py:63`, `raxis.py:99`, `cbf.py:216,432`).

---

## 3. `CENTER` (Raw vs Unwarped, Indexing, and Y-Axis Convention)

### Specification (`BISFrameFileFormats.pdf`)
- **`§A-6` p. A-10:**
  - Version 1–10 (`2R`): `X, Y` of direct beam **at `2-theta = 0`**. Raw center for raw frames; unwarped center for unwarped frames.
  - Version 11+ / Format 100 (`4R`): `Xraw, Yraw, Xunw, Yunw` — pair `[0, 1]` is raw (pre-spatial-correction), pair `[2, 3]` is unwarped (spatially corrected).
  - Spatial correction status (`§A-6` p. A-10 `WARPFIL`, `§A-8` p. A-15): *"A filename on WARPFIL does NOT mean that spatial correction was performed. See TYPE and string 'UNWARP' to determine that."*
- **Pixel storage order vs header pixel coordinates:**
  - **Binary pixel array (`§A-3` p. A-3, `§A-4` p. A-5):** Row 0 is the **upper-left** corner of the image, viewed from source toward detector (`data[0, 0]` = upper-left, CRT raster-scan order).
  - **Header pixel coordinates (`§A-6` p. A-10 `MAXXY`):** *"X,Y pixel # of maximum counts (from lower corner of 0,0)"* — **0-based** with X left→right and **Y bottom→top**.

### `dxtbx` vs `fabio` Implementations
- **`dxtbx` `FormatBrukerModern.py:137-146` (after [PR #910](https://github.com/cctbx/dxtbx/pull/910), commit `18367cae`):**
  ```python
  beam_y, beam_x = (float(bp) for bp in self.header_dict["CENTER"].split()[:-3:-1])
  # ...
  # CENTER y is counted from the bottom of the image
  beam_y = int(self.header_dict["NROWS"].split()[0]) - beam_y
  ```
  - Taking the last two floats (`[:-3:-1]`) selects `(Xunw, Yunw)` for 4-value headers and `(X, Y)` for 2-value headers.
  - PR #910 verified on 5 real Photon II/III datasets that flipping `beam_y = NROWS - center_y` with `slow = (0, -1, 0)` fixed indexing from ~50% (RMSD 0.5–1.2 px) to 95–99% (RMSD 0.14–0.36 px).
- **`dxtbx` `FormatBrukerFixedChi.py:76`:** uses `CENTER[:2]` without Y-flip (uses `slow = (0, 1, 0)` and swaps `[1], [0]`).
- **`iotbx/detectors/bruker.cpp:114-116,193`:** misinterprets the 4 `CENTER` values as `(cx1024, cy1024, cx512, cy512)` (a legacy bug) and flips the pixel array itself (`ky = 1023 - k`) when loading.
- **`fabio`:** keeps `data` in file raster order (row 0 = top) and leaves `CENTER` unparsed.

### Empirical Verification (`/data/xtal/tests/sfrm/`)
Checking `MAXXY` against `np.unravel_index(np.argmax(data), data.shape)` on the first frame of all 5 runs:

| Frame | `np.argmax` `(row, col)` | `(col, NROWS - 1 - row)` | Header `MAXXY` `(X, Y)` | Match? |
|---|---|---|---|---|
| `4DD4_01_0001.sfrm` | `(503, 241)` | `(241, 520)` | `(241.0, 520.0)` | Exact |
| `4DD4_02_0001.sfrm` | `(467, 455)` | `(455, 556)` | `(455.0, 556.0)` | Exact |
| `4DD4_03_0001.sfrm` | `(358, 447)` | `(447, 665)` | `(447.0, 665.0)` | Exact |
| `4DD4_04_0001.sfrm` | `(607, 803)` | `(803, 416)` | `(803.0, 416.0)` | Exact |
| `4DD4_05_0001.sfrm` | `(604, 773)` | `(773, 419)` | `(773.0, 419.0)` | Exact |

This confirms empirically:
1. Binary pixel storage is **top-to-bottom** (`row = 0` at top), matching `mxio`'s NumPy array convention.
2. Header `(X, Y)` coordinates are **0-based from bottom-left** (integer pixel index `Y = (NROWS - 1) - row`; continuous edge coordinate `y_top = NROWS - y_bottom`, differing by at most 0–1 px depending on pixel-center vs pixel-edge origin).
3. On `/data/xtal/tests/sfrm/`, `TYPE: UNWARPED` and `CENTER: 503.839996 497.820007 506.869232 499.897034` → unwarped `(506.869232, 499.897034)` → flipped `XYPair(506.869232, 1024 - 499.897034) = XYPair(506.869232, 524.102966)`.

### Comparison with Existing `mxio` Formats
- `mxio/formats/smv.py:78`: `center = XYPair(x_center, size.y - y_center)` — flips bottom-up SMV Y to top-down array Y using `size.y - y`.
- `mxio/formats/marccd.py:61`: `XYPair(gonio_fields[1]/1e3, gonio_fields[2]/1e3)` — already top-down.
- `mxio/formats/cbf.py:217,440`: `XYPair(ix, iy)` — already top-down.
- `mxio/formats/raxis.py:97`: `XYPair(*info["center"])` — paired with custom `Geometry`.

Using `XYPair(cx, size.y - cy)` for SFRM is directly consistent with both `mxio/formats/smv.py` and `dxtbx` `FormatBrukerModern.py`.

---

## 4. `ANGLES`, `AXIS`, `START`, `INCREME`, `RANGE`, `ENDING`, and `two_theta`

### Specification (`BISFrameFileFormats.pdf`)
- **`ANGLES` (`§A-6` p. A-9):** 4 floats `[2theta, omega, phi, chi]` in Eulerian space at frame start, stored as **positive modulo 360** in `[0.000, 359.999]`.
- **`ENDING` (`§A-6` p. A-11):** 4 floats `[2theta, omega, phi, chi]` at frame end, also `[0.000, 359.999]`.
- **`AXIS` (`§A-6` p. A-10):** 1-based Fortran index into `ANGLES`: `0=none, 1=2-theta, 2=omega (default), 3=phi, 4=chi` (GADDS adds `5=X, 6=Y, 7=Z`).
- **`START` (`§A-6` p. A-8):** Starting scan angle in degrees (`[0, 360)`), equal to `ANGLES[AXIS - 1]`.
- **`RANGE` (`§A-6` p. A-8):** Scan range in degrees (**unsigned**).
- **`INCREME` (`§A-6` p. A-9):** Scan angle increment between frames in degrees (**signed**).

### `dxtbx` Handling
- `FormatBrukerModern.py:221-226` & `FormatBrukerFixedChi.py:106-111`: read `START[0]` and `INCREME[0]`; if `INCREME < 0`, negate both `start` and `incr` (and flip the goniometer axis sign) because `dxtbx` requires `osc_width > 0`.
- `two_theta = float(ANGLES.split()[0])` (`FormatBrukerModern.py:129`, `FormatBrukerFixedChi.py:68`), passed directly to `rotate_around_origin(..., two_theta, deg=True)`.

### Empirical Check (`/data/xtal/tests/sfrm/`)

| Run | Frames | `AXIS` | `ANGLES[0]` (`2θ`) | Normalized `2θ` | `START` (frame 1 → last) | `INCREME` | `RANGE` |
|---|---:|---:|---:|---:|---|---|---|
| `4DD4_01` | 404 | `3` (phi) | `344.500000` | `-15.5°` | `345.790009` → `187.289963` | `0.499969`–`0.500031` | `0.500000` |
| `4DD4_02` | 76 | `2` (omega) | `352.000000` | `-8.0°` | `355.829987` → `33.329987` | `0.499969`–`0.500031` | `0.500000` |
| `4DD4_03` | 69 | `2` (omega) | `12.000000` | `+12.0°` | `338.230011` → `12.230011` | `0.499969`–`0.500031` | `0.500000` |
| `4DD4_04` | 103 | `2` (omega) | `22.000000` | `+22.0°` | `323.059998` → `14.059998` | `0.499969`–`0.500031` | `0.500000` |
| `4DD4_05` | 125 | `2` (omega) | `22.000000` | `+22.0°` | `291.179993` → `353.180023` | `0.499969`–`0.500031` | `0.500000` |

Key observations:
1. **`two_theta` normalization:** Bruker's `[0, 360)` storage writes `-15.5°` as `344.5°` and `-8.0°` as `352.0°`. Normalizing `two_theta` to `(-180, 180]` via `((two_theta + 180.0) % 360.0) - 180.0` preserves identical `sin`/`cos` values in `default_geometry(two_theta)` while giving human- and CBF-compatible signed angles (`format_minicbf_header` writes `# Detector_2theta {frame.two_theta:0.4f} deg.`).
2. **`INCREME` vs `RANGE`:** `INCREME` is signed (crucial for negative-direction scans) and matches `dxtbx`, though motor/float32 jitter produces `0.499969`–`0.500031` around `0.500000` (`RANGE`). If `INCREME` is absent or `0.0` (e.g., still frame or legacy header), fall back to `RANGE`.

---

## 5. `WAVELEN`, Exposure Time, Saturation, and Detector Identity

### `WAVELEN`
- **Spec (`§A-6` p. A-10):**
  - Versions 1–7, 9–10 (`3R`): `[Kα_avg, Kα1, Kα2]`.
  - Versions 8+, 11+ (`4R`): `[Kα_avg, Kα1, Kα2, Kβ]`.
- All readers (`FormatBrukerModern.py:97`, `FormatBrukerFixedChi.py:102`, `bruker.cpp:111`) use `WAVELEN[0]` (Å).
- Empirical `/data/xtal/tests/sfrm/`: `1.541838  1.540560  1.544390  1.392220` (Cu Kα mean, Kα1, Kα2, Kβ) → `wavelength = 1.541838`.

### Exposure Time (`ELAPSDR`, `ELAPSDA`, `CUMULAT`)
- **Spec (`§A-6` p. A-8; `§A-8` p. G-16 *"Actual Frame Time"*):**
  - `CUMULAT`: Accumulated frame exposure time in seconds. For CCD & BIS frames, sums correlated exposures and **excludes** fast rescans and attenuated retakes.
  - `ELAPSDR` / `ELAPSDA`: Requested / actual times for last exposure(s); in Version 13+ BIS frames, lists `AX, MX, NX, 1X` images in reverse order.
  - Spec algorithm (`§A-8` p. G-16):
    1. Start with `CUMULAT`.
    2. If `VERSION == 5` (legacy FRAMBO where `CUMULAT` accumulated across the whole run), use `ELAPSDA[0]`.
    3. If `CUMULAT == 0`, use `ELAPSDA[-1] * NEXP[0]`.
- **`dxtbx`:** Does not parse exposure time; hardcodes `exposure_times=1` in `FormatBruker.py:150`, `FormatBrukerModern.py:230`, `FormatBrukerFixedChi.py:115`.
- **Empirical `/data/xtal/tests/sfrm/`:**
  - Normal frames: `NEXP[0] = 2` (correlated sum), `ELAPSDR = ELAPSDA = 5.0 5.0`, `CUMULAT = 10.0`.
  - Frames with 8× fast rescan (`AUTORNG[2] = 8.0`): `ELAPSDR = ELAPSDA = 0.625 5.0 5.0`, `CUMULAT = 10.0`.
  - Reading `ELAPSDA[0]` would erroneously yield `0.625 s` on rescan frames, whereas `CUMULAT` consistently gives `10.0 s`.

### Saturation / `cutoff_value` (`CCDPARM`, `AUTORNG`, `MAXIMUM`)
- **Spec (`§A-6` p. A-12; `§A-8` p. G-16):**
  - `CCDPARM` (`5R`): `[readnoise, e/ADU, e/photon, bias, full_scale]`.
  - `AUTORNG` (`5R`): `[gain, high_speed_time, scale, offset, full_linear_scale]`.
  - *"Any pixel above the Linear Dynamic range is considered a saturated pixel... If full linear scale [`AUTORNG[4]`] is zero, then `CCDPARM` full scale [`CCDPARM[4]`] is the full linear scale (BIS frames)... If the full well is zero, use 65,535."*
  - `MAXIMUM` (`§A-6` p. A-8) is the maximum pixel count observed in **that frame**, NOT the detector cutoff/saturation value.
- **`dxtbx`:** `FormatBrukerModern.py:132` and `bruker.cpp:127-128` use `CCDPARM[4]`; `FormatBrukerFixedChi.py:69` hardcodes `60000`.
- **Empirical `/data/xtal/tests/sfrm/`:** `CCDPARM[4] = 960000.0`, `AUTORNG[4] = 960000.0`, while `MAXIMUM` varies per frame (`2105`–`9564`).
- **Recommended `mxio` precedence:** `AUTORNG[4]` if present & `> 0`, else `CCDPARM[4]` if present & `> 0`, else `65535.0`.

### Detector Name & `serial_number` (`DETTYPE`, `MODEL`)
- `DETTYPE.split()[0]` is the detector/chip identifier (e.g., `CCD-LDI-PROTEUMF135`, `CMOS-PHOTONII`, `CCD-PXL-KAF2`); defaults to `MULTIWIRE` if missing (`§A-6` p. A-11).
- `MODEL` identifies the **diffractometer/goniometer** and often embeds the **goniometer serial number** in square brackets, e.g., `MACH3 [541-26-01] with KAPPA [49.99403]` or `D8 [05-1234] with KAPPA[49.9876]` (`§A-6` p. A-7).
- Bruker SFRM headers do **not** record a detector serial number (`iotbx/detectors/bruker.cpp:177`: `(detector serial number) -- no such data on our frames currently`). Leaving `serial_number` at `ImageFrame`'s default (`"00-000"`) or `""` (matching `smv.py` / `marccd.py:55`) avoids conflating the goniometer S/N with a detector S/N.

---

## 6. Alignment and Edge Cases with `mxio`'s `default_geometry(two_theta)` and `ImageFrame`

`mxio/types.py:113-123` defines:
```python
def default_geometry(two_theta: float) -> Geometry:
    two_theta_radians = float(numpy.radians(two_theta))
    return Geometry(
        detector=(
            (1.0, 0.0, 0.0),
            (0.0, float(numpy.cos(two_theta_radians)), float(-numpy.sin(two_theta_radians))),
        ),
        beam=(0.0, 0.0, 1.0),
        goniometer=(1.0, 0.0, 0.0),
    )
```

### Edge Cases to Account For in ADR / Implementation (#5)
1. **Detector `2theta` swing axis depends on diffractometer geometry (`MODEL`):**
   - `default_geometry(two_theta)` rotates the slow axis `(0, 1, 0)` around the horizontal X axis `(1, 0, 0)` (vertical `2theta` swing, as on synchrotron ADSC/SMV setups).
   - Bruker vertical-axis instruments (D8 QUEST/VENTURE with PHOTON II–IV, `FormatBrukerModern.py:146,163-164`) swing `2theta` horizontally around the vertical Y axis `(0, 1, 0)`, rotating the **fast** axis while keeping `slow = (0, -1, 0)` fixed.
   - Horizontal-axis Bruker instruments (`FixedChiStage` in `FormatBrukerFixedChi.py:83-84`, `MACH3` Kappa) swing `2theta` around `-fast = (-1, 0, 0)`, rotating `slow`.
   - Thus `default_geometry(two_theta)` is only an approximation for Bruker SFRM; if exact 3D detector vectors are needed later, they require `MODEL`/`DETTYPE`-aware geometry construction.
2. **Multi-axis goniometer (`AXIS=2` omega vs `AXIS=3` phi, non-zero `chi`/`kappa`):**
   - `ImageFrame` carries only a single `start_angle`, `delta_angle`, and single `Geometry.goniometer` vector, whereas Bruker runs alternate between omega (`AXIS=2`) and phi (`AXIS=3`) scans at arbitrary `chi` (e.g., `4DD4_01` is a phi scan at `chi=20°`, `4DD4_02`–`05` are omega scans at `chi=274.6°/78.0°/23.25°/352.7°`). `default_geometry` fixes `goniometer=(1.0, 0.0, 0.0)` regardless of `AXIS`.
3. **`CENTER` is always at `2theta = 0`:**
   - Verified in `/data/xtal/tests/sfrm/`: `CENTER` stays constant `(506.87, 499.90)` across all 5 runs even as `2theta` varies across `-15.5°`, `-8.0°`, `+12.0°`, `+22.0°`. When `two_theta != 0`, `ImageFrame.center` represents the `2theta = 0` beam-center reference point on the detector, not the direct-beam intersection pixel.
4. **Pixel statistics (`compute_frame_stats`) vs header `MINIMUM`/`MAXIMUM`/`NOVER64`:**
   - `build_frame()` (`mxio/types.py:149-160`) automatically populates `average`, `minimum`, `maximum`, `sigma`, `overloads` via `compute_frame_stats(data, cutoff_value)` whenever any of those keys are omitted from `header`.
   - SFRM headers provide full-frame `MINIMUM`/`MAXIMUM` (not `average`/`sigma`), whereas `compute_frame_stats` computes stats on the upper-left quadrant and counts `data >= cutoff_value` for `overloads`. Omitting stats keys in `parse_header_stream` (like `smv.py`, `raxis.py`, `cbf.py`) keeps `ImageFrame` behavior uniform across `mxio` plugins.
5. **Units of `two_theta` across `mxio`:**
   - `smv.py`, `raxis.py`, `cbf.py`, and `default_geometry()` all store `two_theta` in **degrees** (note `marccd.py:64` is an outlier storing radians and should not be copied).
6. **Shutterless CMOS skewed frames (Version 18+):**
   - `NROWS` and `NCOLS` may carry extra tokens (`1024 1,-0.0014,`) for rolling-shutter skew (`§A-7` p. A-14). Splitting on whitespace and taking token `[0]` safely extracts the integer pixel dimensions.
