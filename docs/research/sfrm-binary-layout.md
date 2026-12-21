# Bruker/Siemens SFRM Format 100 and Format 86: Binary Layout & Pixel Decoding

Research findings for [michel4j/mxio#2](https://github.com/michel4j/mxio/issues/2), verified against primary specifications, reference implementations, and the local `/data/xtal/tests/sfrm/` File Series (`4DD4_01`–`4DD4_05`, 777 Frames).

## Primary Sources

1. **Bruker Official Specification — *Area Detector Frame Formats* (Appendix A, M86-E00005 / SAXS Software Reference Manual, rev. Nov 2016)**: `BISFrameFileFormats.pdf` attached to [`cctbx/cctbx_project#65`](https://github.com/cctbx/cctbx_project/issues/65) ([`BISFrameFileFormats.zip`](https://github.com/cctbx/cctbx_project/files/1262952/BISFrameFileFormats.zip)).
2. **`silx-kit/fabio`** (commit [`7557d5b7`](https://github.com/silx-kit/fabio/tree/7557d5b7250953fc6db628d814c8d2e1e91d911b)):
   - [`src/fabio/bruker100image.py`](https://github.com/silx-kit/fabio/blob/7557d5b7250953fc6db628d814c8d2e1e91d911b/src/fabio/bruker100image.py) (Format 100 reader/writer)
   - [`src/fabio/brukerimage.py`](https://github.com/silx-kit/fabio/blob/7557d5b7250953fc6db628d814c8d2e1e91d911b/src/fabio/brukerimage.py) (Format 86 reader/writer)
3. **`cctbx/dxtbx`** (commit [`817535a9`](https://github.com/cctbx/dxtbx/tree/817535a9819f995c84d3b728578cfdc244cdf8ad)):
   - [`src/dxtbx/format/FormatBruker.py`](https://github.com/cctbx/dxtbx/blob/817535a9819f995c84d3b728578cfdc244cdf8ad/src/dxtbx/format/FormatBruker.py)
   - [`src/dxtbx/format/FormatBrukerModern.py`](https://github.com/cctbx/dxtbx/blob/817535a9819f995c84d3b728578cfdc244cdf8ad/src/dxtbx/format/FormatBrukerModern.py)
   - [`src/dxtbx/format/FormatBrukerFixedChi.py`](https://github.com/cctbx/dxtbx/blob/817535a9819f995c84d3b728578cfdc244cdf8ad/src/dxtbx/format/FormatBrukerFixedChi.py)
4. **`cctbx/cctbx_project`** (commit [`f4bdcce4`](https://github.com/cctbx/cctbx_project/tree/f4bdcce4b1c7d290255731f36cf07e5a2a08cb00)):
   - [`iotbx/detectors/bruker.cpp`](https://github.com/cctbx/cctbx_project/blob/f4bdcce4b1c7d290255731f36cf07e5a2a08cb00/iotbx/detectors/bruker.cpp) (legacy 1024×1024 reader)

---

## 1. File Framing & Header Layout

Both Format 86 and Format 100 share the same top-level sequential layout (`BISFrameFileFormats.pdf` §A-3, §A-4):

```text
+-------------------------------------------------------+ offset 0
| ASCII Header (HDRBLKS * 512 bytes)                    |
|   Fixed 80-byte unterminated records: KEY    :VALUE   |
|   Terminated by \x1a\x04 + '.' padding                |
+-------------------------------------------------------+ offset HDRBLKS * 512
| Binary Pixel Block (NROWS * NCOLS * NPIXELB[0] bytes) |
|   Little-endian unsigned integer raster, row-major    |
+-------------------------------------------------------+ offset + pixel_bytes
| Underflow / Overflow Table(s)                         |
|   Format 100: binary tables, each padded to 16 bytes  |
|   Format 86:  ASCII table, padded to 512 bytes        |
+-------------------------------------------------------+
| Optional Trailer(s) (rare; byte offset in TRAILER)    |
+-------------------------------------------------------+
```

### Identification & `HDRBLKS`

- **First 240 bytes** (`BISFrameFileFormats.pdf` §A-1, §A-8):
  - Bytes `0..79`: `FORMAT :` — `86` or `100` (does not depend on filename extension; `.sfrm` and `.gfrm` can be either).
  - Bytes `80..159`: `VERSION:` — integer `1`–`19` (`6` obsolete; `11`–`18` typical for Format 100; `FORMAT: 100 VERSION: 1` was early beta equivalent to version 11).
  - Bytes `160..239`: `HDRBLKS:` — header size in **512-byte blocks**. Total header byte length is `512 * HDRBLKS`.
- **Format 86 vs. Format 100 `HDRBLKS` rule** (`BISFrameFileFormats.pdf` §A-3, §A-4, §A-6):
  - **Format 86**: `HDRBLKS` **must be a multiple of 5** (`5 * 512 = 2560` bytes = 32 × 80-byte records) so the header holds an integral number of 80-byte records.
  - **Format 100**: The multiple-of-5 restriction was **eliminated** in the spec (`BISFrameFileFormats.pdf` §A-3, §A-6), though in practice headers are still commonly `10` or `15` blocks (`15 * 512 = 7680` = 96 × 80-byte records).
  - *Implementation caveat*: `dxtbx` `FormatBruker.read_header_lines` (lines 47–48) ignores `HDRBLKS` if `val % 5 != 0`, and `fabio` (`bruker100image.py:186,203`) always reads 5 blocks first and then `512 * (nhdrblks - 5)`. A robust reader should read the first 240 bytes, parse `HDRBLKS`, and read the remaining `512 * HDRBLKS - 240` bytes.

### 80-Byte Records, `KEY    :VALUE` Format & Special Cases

- Each record is **80 ASCII bytes**, unterminated (no `\r` or `\n`).
- Standard layout: 7-character left-justified uppercase key padded with spaces + `:` at column 7 + 72-character value payload (`record[0:7].strip()`, `record[7] == ':'`, `record[8:80]`).
- **`CFR:` exception** (`BISFrameFileFormats.pdf` §A-6 offset 95; `fabio` `bruker100image.py:328`; `dxtbx` `FormatBrukerFixedChi.py:30`):
  - Version 12/15 21CFRPart11 checksum line uses a 4-character prefix `CFR:` (colon at byte 3, not byte 7). Splitting on the first `:` (`record.split(":", 1)`) handles both standard 7-char keys and `CFR:` cleanly.
- **Value formatting: Format 86 vs. Format 100** (`BISFrameFileFormats.pdf` §A-3, §A-6 p. A-13):
  - **Format 86**: Fixed-width, right-justified Fortran/C fields (`%10d`, `2I12`..`6I12`, `F14.7`).
  - **Format 100**: Free-format, left-justified space-separated fields (`%-71ld`, `%-35ld`, `%-23ld`, `%-17lf`, etc.), all whitespace is ASCII space (no tabs, nulls, or linefeeds).
- **Header terminator & padding** (`BISFrameFileFormats.pdf` §A-3, §A-4):
  - After the last header record, unused header bytes are padded with `Ctrl-Z` (`0x1A`), `Ctrl-D` (`0x04`), and ASCII dots (`.`).
  - **Empirical gotcha**: In `/data/xtal/tests/sfrm/4DD4_01_0001.sfrm` (`HDRBLKS = 15`, 96 records), record 95 (byte 7520) is `b'\x1a\x04' + b'.' * 78`, and record 96 (byte 7600) contains a stale blank `b'TITLE  :' + b' ' * 72`. Parsers **must stop** scanning header records upon encountering `\x1a` (or `\x1a\x04`) so trailing garbage/stale records are not parsed.

### Repeated Keys

Multiple header keys intentionally span consecutive 80-byte records (`BISFrameFileFormats.pdf` §A-6):

| Key | Record Offsets | Structure |
| --- | --- | --- |
| `TITLE` | 11–18 (8 lines) | Free-text user comments |
| `CELL` | 48–49 (2 lines) | 6 reals (`a, b, c, alpha, beta, gamma`; 5 + 1) |
| `MATRIX` | 50–51 (2 lines) | 9 reals (orientation matrix; 5 + 4) |
| `DETPAR` | 67–68 (2 lines) | 6 reals (`dX, dY, dDist, Pitch, Roll, Yaw`; 5 + 1) |
| `OCTMASK` | 74–75 (2 lines) | 8 ints (`MinX, MinX+Y, MinY, MaxX-Y, MaxX, MaxX+Y, MaxY, MaxY-X`; 6 + 2) |
| `ESDCELL` | 76–77 (2 lines) | 6 reals (5 + 1) |

Both `fabio` (`brukerimage.py:199-203`, `bruker100image.py:194-198`) and `dxtbx` (`FormatBruker.parse_header:70-73`) concatenate repeated keys with `\n` (`os.linesep`), so `.split()` on numeric continuation keys (`CELL`, `MATRIX`, `DETPAR`, `OCTMASK`, `ESDCELL`) automatically flattens all values in order. *(Note: `FormatBrukerFixedChi.py:35` overwrites repeated keys—do not copy that pattern.)*

---

## 2. Binary Pixel Layout

### Pixel Array & `NPIXELB`

- Begins immediately at byte offset `512 * HDRBLKS` with no delimiters and no trailing 512-byte padding before the underflow/overflow tables (`BISFrameFileFormats.pdf` §A-1, §A-3; `fabio` `bruker100image.py:245-248`; `dxtbx` `FormatBrukerModern.py:250-276`).
- Total primary pixel block size: `NROWS * NCOLS * NPIXELB[0]` bytes.
  - Note: In Version 16/18 headers, `NROWS` and `NCOLS` may carry extra fields (tile count and CMOS rolling-shutter skew `dz/dy`, `dz/dx`), so always parse the **first whitespace-delimited token** (`NROWS.split()[0]`, `NCOLS.split()[0]`) (`BISFrameFileFormats.pdf` §A-6, §A-7; `fabio` `bruker100image.py:216-219`; `dxtbx` `FormatBrukerModern.py:273-274`).
- **`NPIXELB` fields** (`BISFrameFileFormats.pdf` §A-6):
  - **Field 0** (Format 86 & Format 100): bytes per pixel in the primary image block: `1`, `2`, or `4`.
    - `1` → `uint8` (sentinel `255` for overflow; sentinel `0` for underflow in Format 100 when `NOVERFL[0] >= 0`).
    - `2` → `uint16` (sentinel `65535` for overflow; sentinel `0` for underflow in Format 100 when `NOVERFL[0] >= 0`).
    - `4` → 32-bit integer (`uint32` in `fabio` `brukerimage.py:81` and Bruker spec §A-2/A-3 range `0..4294967295 - baseline`; `int32` in `fabio` `bruker100image.py:170`). `dxtbx` `FormatBrukerModern.py:266-271` only supports `1` and `2` bytes/pixel.
  - **Field 1** (Format 100 only): bytes per entry in the **underflow table** (`0`, `1`, or `2` per `BISFrameFileFormats.pdf` §A-6; `fabio` `bruker100image.py:264-265` also allows `4`).
    - *Signedness divergence*: `fabio` (`bruker100image.py:265`) decodes underflow entries as **signed** `int8`/`int16`/`int32`, whereas `dxtbx` (`FormatBrukerModern.py:264,290`) asserts `NPIXELB[1] == 1` and decodes as **unsigned** `uint8`. For standard CCD/CMOS baselines (`32` or `64`), non-negative un-subtracted pixel values `0..64` are identical in `int8` and `uint8`, whereas baselines `>= 128` (in 1-byte underflow tables) or negative raw values diverge.

### Endianness (`WORDORD`, `LONGORD`)

- `WORDORD`: byte order in a 16-bit word (`0` = LSB first / little-endian).
- `LONGORD`: word order in a 32-bit longword (`0` = LSW first / little-endian).
- **Always little-endian on disk**: `BISFrameFileFormats.pdf` §A-4 states emphatically:
  > *"BYTE ORDER OF PIXEL VALUES IN FRAMES WHICH ARE STORED IN THIS FORMAT ON DISK, TAPE, ETC. IS ALWAYS 'LITTLE-ENDIAN' (LSB first, even though the header contains a flag indicating the pixel byte ordering). Bruker does not support big-endian frames that otherwise look like this format."*
- Both `fabio` (`get_stype(..., "little")`) and `dxtbx` (`FormatBrukerModern.py:253-258`) unconditionally read little-endian. (If `WORDORD != 0` or `LONGORD != 0` were ever encountered, rejecting or warning is safer than silently misdecoding.)

### `COMPRES` and `LINEAR`

- **`COMPRES`** (`BISFrameFileFormats.pdf` §A-6): Compression scheme ID; the **only** defined value is `NONE` (case-insensitive; empirically `none` in `/data/xtal/tests/sfrm/`). The 8/16-bit + underflow/overflow encoding is controlled by `FORMAT`, `NPIXELB`, and `NOVERFL`, not `COMPRES`.
- **`LINEAR`** (`BISFrameFileFormats.pdf` §A-1, §A-2, §A-6): Two floats `A B` (slope, offset), typically `1.0 0.0`. For BOOSTER / PHOTON-100 floating-point frames (storing tenths of counts), `LINEAR` is `0.1 0.0`.
  - Spec §A-1: `D[] = A * I[] + B - baseline` (when producing baseline-subtracted floats).
  - `fabio` (`bruker100image.py:302-314`, `brukerimage.py:274-294`) applies `(data * A + B).astype(float32)` whenever `A != 1.0 or B != 0.0`.
  - `dxtbx` `FormatBrukerModern.py` does **not** apply `LINEAR` (returns integer ADU); `FormatBrukerFixedChi.py:121` notes `# FIXME implement get_raw_data including LINEAR factor`.

### Pixel Ordering (Raster Orientation)

- `BISFrameFileFormats.pdf` §A-3, §A-4:
  > *"The order of the pixels in the file corresponds to the display of pixels on a screen, like the raster-scan order of a CRT display. The first pixel in the file corresponds to the upper-left corner of the display, the 512th to the upper right, and the last pixel to the lower right... Frames display as if viewed from the source toward the detector."*
- Thus the binary array is **row-major `(NROWS, NCOLS)` with `(0, 0)` at the upper-left** (matching `fabio` `bruker100image.py:250` and `dxtbx` `FormatBrukerModern.py:279`).
- **Header coordinate origin caveat**: Bruker header coordinates `MAXXY` (`BISFrameFileFormats.pdf` §A-6: *"from lower corner of 0,0"*) and `CENTER` use a **bottom-left** Y origin: `y_bruker = (NROWS - 1) - row` (or `NROWS - y` as in `FormatBrukerModern.py:145`). Legacy `iotbx/detectors/bruker.cpp:193` transposed and Y-flipped into `ccdata[col][1023 - row]` to match Bruker's bottom-left `(x, y)` numbering.

---

## 3. Underflow & Overflow Table Layout and Decoding

### Format 100: Binary Tables (`NOVERFL` = 3 ints, 16-Byte Alignment)

In Format 100, `NOVERFL` contains **3 space-separated integers** (`BISFrameFileFormats.pdf` §A-1, §A-3, §A-6; `fabio` `bruker100image.py:252-298`; `dxtbx` `FormatBrukerModern.py:281-337`):

```text
NOVERFL: <n_under> <n_over16> <n_over32>
```

| Field | Meaning | Element Size | Sentinel in Image |
| --- | --- | --- | --- |
| `n_under` (`NOVERFL[0]`) | Underflow entry count; **`-1` = no baseline subtraction & no underflow table**; `0` = baseline subtracted, 0 underflows | `NPIXELB[1]` bytes (`1` or `2`) | `0` (when `n_under >= 0`) |
| `n_over16` (`NOVERFL[1]`) | 2-byte overflow entry count (1-byte primary pixels `>= 255`) | 2 bytes (`<u2`) | `255` (when `NPIXELB[0] == 1`) |
| `n_over32` (`NOVERFL[2]`) | 4-byte overflow entry count (pixels `>= 65535`) | 4 bytes (`<u4` / `<i4`) | `65535` (when `NPIXELB[0] < 4`) |

- **On-disk table sequence** (immediately following the primary pixel block; a table is **omitted** if its count `<= 0`):
  1. **Underflow table**: `n_under * NPIXELB[1]` bytes, zero-padded to a **multiple of 16 bytes**.
  2. **2-byte overflow table**: `n_over16 * 2` bytes, zero-padded to a **multiple of 16 bytes**.
  3. **4-byte overflow table**: `n_over32 * 4` bytes, zero-padded to a **multiple of 16 bytes**.
- **16-byte padding formula**: `padded_bytes = ((raw_bytes + 15) // 16) * 16` (equivalently `(raw_bytes + 15) & ~15`, as in `FormatBrukerModern.py:288,298,311` and `mround(to_read, 16)` in `fabio` `bruker100image.py:273`).
- **Decoding order** (`BISFrameFileFormats.pdf` §A-1; `fabio` `_merge_data:135-162`; `dxtbx` `FormatBrukerModern.py:295-336`):
  1. Widen primary pixel array to 32-bit integer.
  2. **2-byte overflows** (if `NPIXELB[0] == 1` and `n_over16 > 0`): replace every pixel `== 255` in raster order with the next `<u2` value from the 2-byte overflow table. *(Note: a 2-byte overflow value may itself be `255`, or `65535` if it also overflows 16 bits!)*
  3. **4-byte overflows** (if `NPIXELB[0] < 4` and `n_over32 > 0`): replace every pixel `== 65535` in raster order with the next `<u4` (or `<i4`) value from the 4-byte overflow table. Because step 2 runs first, 1-byte pixels `>= 65535` chain cleanly `255 → 65535 → true_value`.
  4. **Underflows & baseline** (only if `n_under != -1`; see §4 below).
- **Sentinel exactness** (`BISFrameFileFormats.pdf` §A-6): In Format 100, exact `0` (when `n_under >= 0`), `255` (when `NPIXELB[0] == 1`), and `65535` (when `NPIXELB[0] < 4`) are **always** stored in their respective tables so every sentinel pixel has a 1-to-1 sequential table entry.

### `NOVER64` Is NOT a Binary Overflow Table

`NOVER64` is a **detector saturation diagnostic**, not a file-layout table (`BISFrameFileFormats.pdf` §A-6):
- Counts pixels exceeding the detector's `LinearThreshold` (typically 64K) per exposure (`1x`, `8x rescan`, `8x rescan + attenuator` in Version 11; `1x, nx, mx, ax` in Version 15), ignoring bad pixels.
- It adds **zero bytes** to the file (verified empirically below on 7 Frames in `/data/xtal/tests/sfrm/` with non-zero `NOVER64`).

### Format 86: 16-Byte ASCII Overflow Table (512-Byte Padding)

In Format 86, `NOVERFL` is a **single integer** `n_over` (`BISFrameFileFormats.pdf` §A-1, §A-4, §A-6; `fabio` `brukerimage.py:258-271, 461-485`):

- Immediately follows the binary pixel block.
- Consists of `n_over` fixed **16-byte ASCII** entries:
  - Bytes `0..8` (9 ASCII digits): integer pixel intensity (`0..999,999,999`).
  - Bytes `9..15` (7 ASCII digits): 0-based flat raster index `row * NCOLS + col` (`0..9,999,999`, which limits Format 86 to `2048 × 2048` pixels).
- Padded to a multiple of **512 bytes** (`BISFrameFileFormats.pdf` §A-4 specifies null padding `\x00`; `fabio` `brukerimage.py:485` pads with `.` on write and reads exactly `n_over * 16` bytes on read).
- Decoding: widen pixel buffer to 32-bit unsigned integer; for each of the `n_over` 16-byte entries, parse `val = int(entry[0:9])`, `pos = int(entry[9:16])`, and set `flat[pos] = val`. Entries are usually sorted by `pos`, but the spec notes they are not guaranteed to be sorted; indexed assignment handles both.
- No underflow table and no baseline subtraction exist in Format 86.

---

## 4. `NEXP` Baseline Offset Semantics

### `NEXP` Fields (`BISFrameFileFormats.pdf` §A-6, offset 79)

| Index | Version | Meaning |
| --- | --- | --- |
| `NEXP[0]` | 7+ | Number of exposures (`1` = single, `2` = correlated sum) |
| `NEXP[1]` | 9+ | Per-exposure bias level in ADU (e.g., `566`–`568` in `4DD4`) |
| `NEXP[2]` | 10+ | **Baseline offset** (`0` multiwire, `32` most CCDs, `64` 2K CCDs / Proteum) |
| `NEXP[3]` | 10+ | Orientation (`SAXI$INVERTCCD`) |
| `NEXP[4]` | 10+ | Overscan flag (`1` if overscan used) |

*(Note: `BISFrameFileFormats.pdf` §A-8 p. G-16 contains a typo referring to baseline as "the second field of the NEXP header line"; §A-6 p. A-12, `fabio` `bruker100image.py:297`, `dxtbx` `FormatBrukerModern.py:180,327`, and `iotbx` `bruker.cpp:96` all confirm it is the **3rd field**, 0-based index `2`.)*

### Encoding & Decoding Formula (Interaction with Underflows)

Let `baseline = int(NEXP.split()[2])` (defaulting by `DETTYPE` if missing in Version < 10: `64` for `CCD-PXL-2K`, `32` for `CCD-PXL`, `0` for `MULTIWIRE`).

- **When `NOVERFL[0] == -1` (no baseline subtraction)**:
  - The encoder wrote raw pixel values directly (which **already include** the detector's inherent `baseline` pedestal).
  - **Decoder must NOT add `baseline`**: `decoded = raw_after_overflows`.
- **When `NOVERFL[0] >= 0` (baseline was subtracted during compression)**:
  - Before writing, the encoder replaced pixels `<= baseline` with `0` (storing their **original, un-subtracted** values in the underflow table) and subtracted `baseline` from all pixels `> baseline`.
  - **Decoder must** (`fabio` `bruker100image.py:156-162, 293-299`; `dxtbx` `FormatBrukerModern.py:321-336`):
    1. Identify `underflow_mask = (raw_after_overflows == 0)` **before** adding `baseline`.
    2. For all pixels where `~underflow_mask`: `decoded = raw_after_overflows + baseline`.
    3. For all pixels where `underflow_mask` (when `NOVERFL[0] > 0`): `decoded = underflow_table[i]` (**without** adding `baseline`, because the underflow table holds the un-subtracted pixel values).
- **Resulting intensity convention**:
  - In **both** branches (`NOVERFL[0] == -1` and `NOVERFL[0] >= 0`), both `fabio` and `dxtbx` return pixel values that **include the detector pedestal `NEXP[2]`**.
  - `dxtbx` `FormatBrukerModern.py:175-182` records `NEXP[2]` as `panel.pedestal` so downstream integration subtracts it when needed. (If net counts are desired directly, subtract `NEXP[2]` afterward, matching `BISFrameFileFormats.pdf` §A-1.)

---

## 5. Empirical Verification on `/data/xtal/tests/sfrm/`

### Corpus Survey (`4DD4_01`–`4DD4_05`, 777 Frames)

All 777 `.sfrm` files in `/data/xtal/tests/sfrm/` share identical binary framing:

| Header Field | Observed Values Across All 777 Frames |
| --- | --- |
| `FORMAT` | `100` (all 777) |
| `VERSION` | `15` (all 777) |
| `HDRBLKS` | `15` → `7,680` bytes (all 777) |
| `NROWS`, `NCOLS` | `1024`, `1024` (all 777) |
| `NPIXELB` | `2 1` (2-byte primary pixels, 1-byte underflow width; all 777) |
| `NOVERFL` | `-1 0 0` (no baseline subtraction, 0 overflows; all 777) |
| `NOVER64` | `0 0 0` (770), `1 0 0` (4), `2 0 0` (1), `0 1 0` (2) |
| `NEXP` | `2 {566,567,568} 64 0 1` (`baseline = 64`; all 777) |
| `WORDORD`, `LONGORD` | `0`, `0` (little-endian; all 777) |
| `COMPRES` | `none` (all 777) |
| `LINEAR` | `1.000000 0.000000` (all 777) |
| `TRAILER` | `0` (all 777) |
| `TYPE` | `UNWARPED` (all 777) |
| `DETTYPE` | `CCD-LDI-PROTEUMF135 55.560000 0.660000 0 0.254000 0.050800 1` |
| File size | `2,104,832` bytes = `7,680 + 1024 * 1024 * 2 + 0` (exact on all 777, including the 7 with non-zero `NOVER64`) |

### Frame-Level Verification: `4DD4_01_0001.sfrm`

Decoding bytes `7680..2104832` as `<u2` reshaped to `(1024, 1024)` (with no baseline addition because `NOVERFL[0] == -1`):

| Metric | Header Value | Decoded Array | Match? |
| --- | --- | --- | --- |
| File size | `15 * 512 + 1024 * 1024 * 2` = `2,104,832` | `2,104,832` bytes | Exact |
| `NCOUNTS[0]` | `111,736,596` | `111,736,596` | Exact (adding `NEXP[2]=64` would give `178,845,460`) |
| `MAXIMUM` | `7,182` | `7,182` | Exact |
| `MINIMUM` | `45` | `0` (`56` excluding masked border zeros) | See note below |
| `MAXXY` | `(241.0, 520.0)` | `argmax = (row=503, col=241)` | `col = 241`, `row = 1023 - 520 = 503` |

- **Note on `MINIMUM`**: `27,845` pixels in the corners outside the circular detector active area (`r >= 496.7` px from `(512, 512)`) are `0`, and the minimum non-zero pixel is `56`. `MINIMUM = 45` reflects the pre-unwarp / unmasked minimum written prior to `FRM2FRM 1.0.33` conversion (as noted in `TITLE`), whereas `MAXIMUM` and `NCOUNTS[0]` match the stored array exactly across every sampled Frame in `4DD4_01`–`4DD4_05`.
- **Note on `NOVER64`**: Frames with non-zero `NOVER64` (e.g., `4DD4_01_0193.sfrm` `1 0 0`, `4DD4_01_0310.sfrm` `2 0 0`, `4DD4_01_0318.sfrm` `0 1 0`) still have `NOVERFL = -1 0 0`, file size `2,104,832`, and `arr.max()` between `2,265` and `12,612`, confirming `NOVER64` is a raw-exposure saturation counter and not a binary overflow table.

### Orientation Verification vs. `4DD4_01_0001.png`

`4DD4_01_0001.png` is a `524 × 544` window screenshot containing a `512 × 512` diffraction display (`y = 26..537, x = 6..517`). Comparing the 2×2-downsampled `(1024, 1024)` array (clipped to `[45, 500]`) against all 8 dihedral orientations of the cropped PNG luminance:

| Orientation | Pearson `r` |
| --- | --- |
| **`orig` (`row 0` = top, `col 0` = left)** | **`+0.6619`** |
| `flipud` (`row 0` = bottom) | `+0.5051` |
| `rot90` (CCW) / `T_flipud` | `+0.2969` |
| `rot270` (CW) | `+0.2880` |
| `transpose` | `+0.2627` |
| `fliplr` | `+0.2517` |
| `rot180` | `+0.2462` |

Direct landmark verification on the cropped `512 × 512` PNG confirms `orig` (`row 0` = top, `col 0` = left) unambiguously:
- The vertical black beamstop shadow extends **upward** from the beam center in the PNG, matching the low-intensity vertical stripe in rows `0..450`, col `~337` of `arr`.
- The three brightest Bragg spots in `arr` — `(row=503, col=241)`, `(row=738, col=406)`, and `(row=431, col=280)` — land directly on saturated white (`RGB = (255, 255, 255)`) in the PNG at half-resolution `(251, 120)`, `(369, 203)`, and `(215, 140)`, whereas under `flipud` those coordinates land on dark background.

---

## 6. Key Divergences & Edge Cases for `mxio`

1. **Header termination**: Stop parsing 80-byte records at `\x1a` / `\x1a\x04` (avoids stale post-terminator records such as record 96 `TITLE  :` in `4DD4`). Do not require `HDRBLKS % 5 == 0` for Format 100. Handle 4-char `CFR:` keys.
2. **Underflow table signedness & width**: `BISFrameFileFormats.pdf` allows `NPIXELB[1]` ∈ `{0, 1, 2}`; `fabio` reads signed `int{8*bpp}` while `dxtbx` asserts `NPIXELB[1] == 1` and reads `uint8`. Decide explicitly in [michel4j/mxio#4](https://github.com/michel4j/mxio/issues/4).
3. **Pedestal & `LINEAR` policy**: Both `fabio` and `dxtbx` keep `NEXP[2]` pedestal in the decoded array (not subtracting it); `fabio` applies `LINEAR` (`A * data + B` → `float32`) when non-identity, while `dxtbx` returns raw integer ADU. Decide explicitly in [michel4j/mxio#4](https://github.com/michel4j/mxio/issues/4).
4. **Coordinate origin**: Binary raster is top-left `(row=0, col=0)`, whereas Bruker header `CENTER` and `MAXXY` are bottom-left (`y_bruker = (NROWS - 1) - row`).
