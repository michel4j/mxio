# HDF5/NXmx `pixel_mask` Schema & MX Consumer Requirements

Research findings for [michel4j/mxio#12](https://github.com/michel4j/mxio/issues/12), verified against primary NeXus specifications, DECTRIS EIGER documentation, and consumer source code (`dxtbx`, `nxmx`, `neggia`, `durin`, and `autoPROC`).

## Primary Sources

1. **NeXus Standard Definitions (`nexusformat/definitions`)** (commit [`3b20fbcc`](https://github.com/nexusformat/definitions/tree/3b20fbcc0c77eecaf2245c94f8be88eb781a1cc1)):
   - [`base_classes/NXdetector.nxdl.xml`](https://github.com/nexusformat/definitions/blob/3b20fbcc0c77eecaf2245c94f8be88eb781a1cc1/base_classes/NXdetector.nxdl.xml#L654-L712) (`pixel_mask_applied`, `pixel_mask`)
   - [`applications/NXmx.nxdl.xml`](https://github.com/nexusformat/definitions/blob/3b20fbcc0c77eecaf2245c94f8be88eb781a1cc1/applications/NXmx.nxdl.xml#L617-L671) (`pixel_mask_applied`, `pixel_mask`)
2. **DECTRIS EIGER / SIMPLON HDF5 Specification**:
   - DECTRIS EIGER / EIGER2 FileWriter & NeXus Header Documentation (`pixel_mask`, `pixel_mask_applied`, `detectorSpecific/pixel_mask`).
3. **`dials/nxmx`** (commit [`5fed4d72`](https://github.com/dials/nxmx/tree/5fed4d72aa8682effc7b2d45c45a5cfcbacc99b8)):
   - [`src/nxmx/__init__.py`](https://github.com/dials/nxmx/blob/5fed4d72aa8682effc7b2d45c45a5cfcbacc99b8/src/nxmx/__init__.py#L890-L942) (`NXdetector.pixel_mask_applied`, `NXdetector.pixel_mask`)
4. **`cctbx/dxtbx`** (commit [`4dcb1ba0`](https://github.com/cctbx/dxtbx/tree/4dcb1ba02900eabf953de85e5c41b044e544d29e)):
   - [`src/dxtbx/nexus/__init__.py`](https://github.com/cctbx/dxtbx/blob/4dcb1ba02900eabf953de85e5c41b044e544d29e/src/dxtbx/nexus/__init__.py#L502-L523) (`get_static_mask`)
   - [`src/dxtbx/format/FormatNXmx.py`](https://github.com/cctbx/dxtbx/blob/4dcb1ba02900eabf953de85e5c41b044e544d29e/src/dxtbx/format/FormatNXmx.py#L118-L162)
   - [`src/dxtbx/format/FormatNXmxEigerFilewriter.py`](https://github.com/cctbx/dxtbx/blob/4dcb1ba02900eabf953de85e5c41b044e544d29e/src/dxtbx/format/FormatNXmxEigerFilewriter.py#L43-L119)
   - [`src/dxtbx/format/FormatHDF5EigerNearlyNexus.py`](https://github.com/cctbx/dxtbx/blob/4dcb1ba02900eabf953de85e5c41b044e544d29e/src/dxtbx/format/FormatHDF5EigerNearlyNexus.py#L372-L411)
   - [`src/dxtbx/format/nexus.py`](https://github.com/cctbx/dxtbx/blob/4dcb1ba02900eabf953de85e5c41b044e544d29e/src/dxtbx/format/nexus.py#L1494-L1545) (`MaskFactory`)
   - [`src/dxtbx/format/nxmx_writer.py`](https://github.com/cctbx/dxtbx/blob/4dcb1ba02900eabf953de85e5c41b044e544d29e/src/dxtbx/format/nxmx_writer.py#L409-L413)
5. **`dectris/neggia`** (XDS plugin, commit [`31844506`](https://github.com/dectris/neggia/tree/31844506d59422a99de3fd1824f8c132d69a0ab9)):
   - [`README.md`](https://github.com/dectris/neggia/blob/31844506d59422a99de3fd1824f8c132d69a0ab9/README.md)
   - [`src/dectris/neggia/plugin/H5ToXds.cpp`](https://github.com/dectris/neggia/blob/31844506d59422a99de3fd1824f8c132d69a0ab9/src/dectris/neggia/plugin/H5ToXds.cpp#L50-L84) & [`#L218-L305`](https://github.com/dectris/neggia/blob/31844506d59422a99de3fd1824f8c132d69a0ab9/src/dectris/neggia/plugin/H5ToXds.cpp#L218-L305) (`preprocessPixelMask`, `setPixelMask`, `applyMaskAndTransformToInt32`)
   - [`src/dectris/neggia/user/Dataset.cpp`](https://github.com/dectris/neggia/blob/31844506d59422a99de3fd1824f8c132d69a0ab9/src/dectris/neggia/user/Dataset.cpp#L100-L160) (chunking and filter support)
   - [`bin/check_h5_compatibility.py`](https://github.com/dectris/neggia/blob/31844506d59422a99de3fd1824f8c132d69a0ab9/bin/check_h5_compatibility.py#L152-L210)
6. **`DiamondLightSource/durin`** (XDS plugin, commit [`ae3251dd`](https://github.com/DiamondLightSource/durin/tree/ae3251dd3d94f5578ff2de4a85c7cf177904c764)):
   - [`src/file.c`](https://github.com/DiamondLightSource/durin/blob/ae3251dd3d94f5578ff2de4a85c7cf177904c764/src/file.c#L655-L701) & [`#L948-L959`](https://github.com/DiamondLightSource/durin/blob/ae3251dd3d94f5578ff2de4a85c7cf177904c764/src/file.c#L948-L959)
   - [`src/plugin.c`](https://github.com/DiamondLightSource/durin/blob/ae3251dd3d94f5578ff2de4a85c7cf177904c764/src/plugin.c#L24-L56) (`COPY_AND_MASK`, `APPLY_MASK`)
7. **Global Phasing `autoPROC` / `imginfo` Documentation** (`globalphasing.com`):
   - EIGER HDF5 processing notes (compression/plugin compatibility with `durin`/`neggia` and `imginfo` header extraction).

---

## 1. HDF5 Paths, Hard Links, and `pixel_mask_applied`

### Path Divergence Across Consumers

The two paths in the wild are:
- **NXmx standard path**: `/entry/instrument/detector/pixel_mask` (`NXdetector.nxdl.xml:660`, `NXmx.nxdl.xml:624`)
- **DECTRIS EIGER legacy/vendor path**: `/entry/instrument/detector/detectorSpecific/pixel_mask`

Consumers disagree sharply on which path they check:

| Consumer | Paths Checked | Fallback? |
| --- | --- | --- |
| **DIALS / `dxtbx` `FormatNXmx`** (`dials/nxmx/__init__.py:941`) | `/entry/instrument/detector/pixel_mask` **only** | **No** — ignores `detectorSpecific/pixel_mask` |
| **DIALS / `dxtbx` `FormatHDF5EigerNearlyNexus`** (`dxtbx/format/nexus.py:1523-1543`) | `/entry/instrument/detector/pixel_mask`, then `detectorSpecific/pixel_mask` | Yes, **only if `pixel_mask_applied` exists** (see below) |
| **XDS via `dectris/neggia`** (`H5ToXds.cpp:236-238`) | `/entry/instrument/detector/detectorSpecific/pixel_mask` **only** | **No** — throws `H5Error(-4)` if absent |
| **XDS via `DiamondLightSource/durin`** (`file.c:949-959`) | `/entry/instrument/detector/pixel_mask`, then `detectorSpecific/pixel_mask` | Yes; falls back to all-zero mask with `WARNING` |
| **`autoPROC` (`imginfo` + XDS plugin)** | Reads header via `imginfo`, delegates frame reading to `neggia` or `durin` | Inherits active XDS plugin's requirement |

### Hard Link vs. Duplicate

Because `FormatNXmx` **only** reads `/entry/instrument/detector/pixel_mask` and `neggia` **only** reads `/entry/instrument/detector/detectorSpecific/pixel_mask`, a master file intended to be consumed by both DIALS and XDS (via Neggia) **must expose the dataset at both paths**.

- An **HDF5 hard link** (creating one dataset and hard-linking the second path to the same HDF5 object, e.g., `detector["pixel_mask"] = det_spec["pixel_mask"]` or vice versa) is the standard DECTRIS/NXmx idiom:
  - Zero storage duplication (both paths reference the identical HDF5 object header and data storage).
  - Indistinguishable from a regular dataset to `h5py`, `libhdf5` (`durin`), and `neggia`'s custom HDF5 parser (hard links resolve directly to the object header address).
- **Schema policy for `mxio`**:
  - Under `schema="nxmx"`: creating `/entry/instrument/detector/pixel_mask` and hard-linking `/entry/instrument/detector/detectorSpecific/pixel_mask` (or vice versa) satisfies both `FormatNXmx` and `neggia`/`durin` simultaneously.
  - Under `schema="hdf5"` (EIGER-style): creating `/entry/instrument/detector/detectorSpecific/pixel_mask` and hard-linking `/entry/instrument/detector/pixel_mask` satisfies `neggia`, `durin`, and `FormatHDF5EigerNearlyNexus` (which checks `detector/pixel_mask` first).

### `pixel_mask_applied` Conventions

- **Type & Location**: Scalar dataset (not an HDF5 attribute) at `/entry/instrument/detector/pixel_mask_applied` (`NXdetector.nxdl.xml:654`, `NXmx.nxdl.xml:617`), type `NX_BOOLEAN` (optional, `minOccurs="0"`). In HDF5, `NX_BOOLEAN` is stored as a scalar integer (`0`/`1`, `uint8`/`int32`) or HDF5 `bool` (`np.bool_`); `dials/nxmx` reads it via `bool(h5scalar(...))` (`nxmx/__init__.py:897`).
- **Semantic meaning** (`NXmx.nxdl.xml:618-621`, DECTRIS EIGER docs):
  - `True` (`1`): Hardware/FileWriter has **already applied** the pixel mask to the stored frame pixel values (DECTRIS overwrites masked pixels in the image array with $2^{\text{bit\_depth\_image}} - 1$, e.g., `65535` for 16-bit, or `0` with `mask_to_zero`).
  - `False` (`0`): Raw image pixels have **not** been pre-masked in-place; downstream analysis software must consult `pixel_mask`.
- **Consumer quirks (critical!)**:
  - `dxtbx` `FormatNXmx` (`dxtbx/nexus/__init__.py:502-523`): **Ignores `pixel_mask_applied`** — always reads and applies `nxdetector.pixel_mask` if present.
  - `dxtbx` `FormatHDF5EigerNearlyNexus` (`dxtbx/format/nexus.py:1520`): Checks `if "pixel_mask_applied" in handle and handle["pixel_mask_applied"]:`! Because `h5py.Dataset` is always truthy in Python regardless of its stored scalar value (`0` or `1`), **presence of the dataset** gates mask loading: if `pixel_mask_applied` is **omitted**, `MaskFactory` silently skips `pixel_mask` completely!
  - `neggia` and `durin`: **Ignore `pixel_mask_applied`** — both unconditionally apply `pixel_mask` to every frame returned to XDS.
- **Implication for `mxio`**: Always write `/entry/instrument/detector/pixel_mask_applied` as a scalar dataset alongside `pixel_mask` (with value `False`/`0` when raw frame pixels are not pre-overwritten with mask sentinels, or `True`/`1` if they are). This keeps NeXus semantics accurate while preventing `FormatHDF5EigerNearlyNexus`'s `MaskFactory` from silently dropping the mask.

---

## 2. Dtype, Shape, Compression, and Chunking

### Data Type (`uint32` vs. `int32`)

| Source / Consumer | Specification / Behavior |
| --- | --- |
| **NeXus `NXdetector` / `NXmx`** (`NXmx.nxdl.xml:624,653-654`) | `NX_INT` (32-bit integer; smaller bit widths permissible if upper bits unused). Note: bit 31 (`0x80000000`) is defined as "virtual pixel", which requires unsigned 32-bit (`uint32`) to avoid negative signed values. |
| **DECTRIS EIGER** | `uint32` (`<u4`). |
| **`dectris/neggia`** (`H5ToXds.cpp:219-300`, `README.md`, `check_h5_compatibility.py:162-178`) | Expects `uint32` (`check_h5_compatibility.py` warns on any other dtype). At runtime accepts `int8/16/32/64` and `uint8/16/32/64`, but **throws `std::out_of_range` if any element `< 0`**. |
| **`DiamondLightSource/durin`** (`file.c:665,686`) | Reads via `H5Dread(..., H5T_NATIVE_INT, ...)` — HDF5 transparently converts `uint32` or `int32`. |
| **`cctbx/dxtbx`** (`nexus/__init__.py:518`, `nxmx_writer.py:411`) | `get_static_mask` compares `pixel_mask[slices] == 0` in NumPy/flex (works for both `uint32` and `int32`). `nxmx_writer.py` writes `int32`. |

**Recommendation**: Use **`numpy.uint32`**. It matches DECTRIS EIGER, passes `neggia`'s `check_h5_compatibility.py` without warnings, avoids negative values if bit 31 is ever set, and works identically in `dxtbx`, `durin`, and `autoPROC`.

### Shape & Axis Order

- **Shape**: 2D `(ny, nx)` = `(slow, fast)` = `(height, width)`, matching the spatial axes of each frame `(ny, nx)` in `/entry/data/data_*` (shape `(n_frames, ny, nx)`).
  - `NXmx.nxdl.xml:626-629,667-670`: 2D `[i, j]` (slow, fast) for a static dataset-wide mask (or 3D `[nP, i, j]` for per-frame masks in `NXdetector`, though `NXmx` declares `rank="2"`).
  - `neggia` (`H5ToXds.cpp:240-243`): Asserts `dim.size() == 2` and assigns `dimy = dim[0]`, `dimx = dim[1]` (it literally uses `pixel_mask.shape` to report `(nx, ny)` to XDS!).
  - `durin` (`file.c:698`, `plugin.c:149`): Allocates `dims[1] * dims[2]` (`ny * nx`) and reads the entire 2D `pixel_mask` into it.
  - `dxtbx` (`FormatNXmxDLS.py:155-156`, `nexus/__init__.py:515-522`): Slices `pixel_mask` with module `(slow, fast)` slices matching `module/data_size = [ny, nx]`.

### Compression & Chunking

There is a direct tension between the NeXus prose recommendation and XDS plugin compatibility:

- **NeXus `NXmx.nxdl.xml:665`**: *"If provided, it is recommended that it be compressed."*
- **`dectris/neggia`** (`README.md`, `bin/check_h5_compatibility.py:152-157`, `user/Dataset.cpp:100-159`):
  - `README.md` and `check_h5_compatibility.py` explicitly state: **`pixel_mask` 2D data may not be chunked (`chunks=None`)**.
  - Even in recent `neggia` commits that fixed 2D chunk sizing (`Dataset.cpp:102-108`), `Dataset::read()` **only** supports raw uncompressed (`_filterId == -1`), `LZ4` (`32004`), and `bitshuffle+LZ4` (`32008`) — **gzip/deflate (`filterId == 1`) throws a runtime error!**
- **`DiamondLightSource/durin` & `autoPROC`**:
  - Standard `libhdf5` reads contiguous uncompressed datasets natively with zero plugin dependencies. Global Phasing's `autoPROC` notes explicitly warn that bitshuffle-compressed `pixel_mask` datasets have caused compatibility failures in older `durin` versions.
- **`cctbx/dxtbx`**: Uses `h5py` and reads contiguous uncompressed datasets directly.

**Recommendation**: Write `pixel_mask` **contiguous and uncompressed** (`chunks=None`, `compression=None`). Because `pixel_mask` is stored once per master file (not per frame), omitting compression has negligible disk overhead for typical MX datasets while guaranteeing 100% compatibility across `neggia`, `durin`, `autoPROC`, `dxtbx`, and `h5py` without requiring any HDF5 filter plugins.

---

## 3. Bitmask Flag Definitions & Consumer Interpretation

### Bit Flag Table (NXmx Standard vs. DECTRIS EIGER)

The DECTRIS EIGER bitfield is a strict subset (bits 0–4) of the NeXus `NXdetector` / `NXmx` bitfield (`NXdetector.nxdl.xml:673-693`, `NXmx.nxdl.xml:635-651`):

| Bit | Value | Hex | NXmx Meaning | DECTRIS EIGER Meaning |
| --- | --- | --- | --- | --- |
| 0 | `1` | `0x00000001` | Gap (pixel with no sensor) | Gap (inter-module) |
| 1 | `2` | `0x00000002` | Dead | Dead |
| 2 | `4` | `0x00000004` | Under-responding | Under-responding |
| 3 | `8` | `0x00000008` | Over-responding | Over-responding |
| 4 | `16` | `0x00000010` | Noisy | Noisy |
| 5 | `32` | `0x00000020` | Undefined / reserved | Reserved |
| 6 | `64` | `0x00000040` | Part of a cluster of problematic pixels (additive) | Reserved |
| 7 | `128` | `0x00000080` | Undefined / reserved | Reserved |
| 8 | `256` | `0x00000100` | User-defined mask (e.g. beamstop shadow) | Reserved |
| 9–30 | — | — | Undefined / reserved | Reserved |
| 31 | `2147483648` | `0x80000000` | Virtual pixel (interpolated corner/edge pixel) | Reserved |

Multiple conditions are combined with bitwise OR. The NXmx prose specifies that normal analysis software should reject a pixel when `(mask & 0x0000FFFF) != 0`, whereas upper-16-bit tag bits (such as bit 31) should not alone cause rejection.

### Actual Consumer Bitmask Behavior (Critical Divergences!)

Every major consumer deviates from the NXmx `0x0000FFFF` rule in a different way:

| Consumer | Exact Mask Test in Source | Masked / Untrusted Semantics | Bits Ignored! |
| --- | --- | --- | --- |
| **DIALS / `dxtbx` `FormatNXmx`** (`dxtbx/nexus/__init__.py:518`) | `pixel_mask[slices] == 0` | **Any non-zero bit** (bits 0–31) → `False` (untrusted); `0` → `True` (trusted) | None (even bit 31 is masked!) |
| **DIALS / `dxtbx` `FormatHDF5EigerNearlyNexus`** (`dxtbx/format/nexus.py:1514`) | `data_as_flex == 0` | **Any non-zero bit** (bits 0–31) → `False` (untrusted) | None |
| **XDS via `dectris/neggia`** (`H5ToXds.cpp:224-230`) | `if (m & 0x1) → -1; else if (m & 0x1e) → -2; else → 0` | Bit 0 (`0x1`) → **`-1`** (gap/unmeasured); Bits 1–4 (`0x1e` = `30`) → **`-2`** (defective) | **Bits 5–31 ignored** (including bit 8 user-defined!) |
| **XDS via `DiamondLightSource/durin`** (`plugin.c:33-36,50-53`) | `if (m & 0xFF) out = -1; if (m & 30) out = -2;` | Bits 0–7 (`0xFF`) → **`-1`**; Bits 1–4 (`30`) → **`-2`** (overrides `-1` if both set) | **Bits 8–31 ignored** (including bit 8 user-defined!) |
| **XDS (`DEFPIX` / `INTEGRATE`)** | Reads plugin-returned `int32` pixels | Negative pixel values (`-1`, `-2`) are excluded as untrusted/defective | — |

**Key design takeaway for `mxio`**:
- **Never rely solely on bit 8 (`0x100`, NXmx user-defined mask)** if the mask must be honored by XDS via `neggia` or `durin` — **both plugins ignore bit 8 completely!**
- To guarantee a pixel is masked across **all** MX consumers (DIALS, XDS/Neggia, XDS/Durin, autoPROC):
  - Use **bit 0 (`1`, `0x1`)** for geometric/unmeasured gaps, inactive borders, or shadowed regions without valid sensor signal (mapped to `-1` by both `neggia` and `durin`, and `False` by `dxtbx`).
  - Use **bit 1 (`2`, `0x2`)** (or the appropriate bit in `1..4`, `0x1e`) for dead, defective, or bad pixels (mapped to `-2` by both `neggia` and `durin`, and `False` by `dxtbx`).
  - Note: in `neggia`, bit 0 takes precedence over bits 1–4 (`if & 0x1 ... else if & 0x1e`), whereas in `durin`, bits 1–4 overwrite bit 0 (`if & 0xFF ...; if & 30 ...`). Both `-1` and `-2` are negative and excluded by XDS.
  - Avoid setting upper-word tag bits (e.g., bit 31) on valid pixels if DIALS compatibility matters, because `dxtbx` treats any `pixel_mask != 0` as untrusted.

---

## 4. Is an All-Zero `pixel_mask` Required or Optional?

| Consumer | Behavior When `pixel_mask` Is Absent |
| --- | --- |
| **NeXus `NXmx` spec** (`NXmx.nxdl.xml:624`) | Marked `recommended="true"` (not strictly required by schema). |
| **DIALS / `dxtbx` `FormatNXmx`** (`dxtbx/nexus/__init__.py:509-514`) | **Optional** — `get_static_mask` returns `None` cleanly. |
| **DIALS / `dxtbx` `FormatHDF5EigerNearlyNexus`** (`dxtbx/format/nexus.py:1517-1545`) | **Optional** — returns `None` if absent. |
| **`DiamondLightSource/durin`** (`file.c:954-959`) | **Optional (with warning)** — logs `WARNING: Could not find pixel mask - no masking will be applied` to `stderr` and synthesizes an all-zero buffer. |
| **`dectris/neggia`** (`H5ToXds.cpp:234-305,470`) | **STRICTLY REQUIRED** — `plugin_get_header` calls `setPixelMask()`, which opens `/entry/instrument/detector/detectorSpecific/pixel_mask` and uses its 2D shape for `(nx, ny)`. If missing, `neggia` **aborts with `H5Error(-4)`** (`NEGGIA ERROR: CANNOT READ PIXEL MASK FROM ...`) and XDS fails to open the dataset! |

**Conclusion**: Although `pixel_mask` is optional in the NXmx schema and in `dxtbx`, **always writing a 2D `uint32` `pixel_mask` (all zeros when no pixels are masked)** is **mandatory** for `neggia` / XDS compatibility and eliminates `stderr` warnings in `durin`.

---

## 5. Summary Recommendations for `mxio`

For maximum interoperability across DIALS/`dxtbx`, XDS (`neggia` & `durin`), and `autoPROC`:

1. **Always emit `pixel_mask`** (all-zero `uint32` array of shape `(ny, nx)` when no pixels are masked) — required by `neggia`, silences `durin` warnings, recommended by `NXmx`.
2. **Expose at both paths via HDF5 hard link**:
   - `/entry/instrument/detector/pixel_mask` (required by `dxtbx` `FormatNXmx`, preferred by `durin`)
   - `/entry/instrument/detector/detectorSpecific/pixel_mask` (hardcoded in `neggia`, fallback in `durin` and `FormatHDF5EigerNearlyNexus`)
   - Hard-linking incurs zero extra disk space and works identically under both `schema="nxmx"` and `schema="hdf5"`.
3. **Always emit `/entry/instrument/detector/pixel_mask_applied`** as a scalar boolean/int (`False`/`0` unless raw frame pixels were overwritten in-place with mask sentinels) so `FormatHDF5EigerNearlyNexus` `MaskFactory` does not silently skip the mask.
4. **Dtype, shape, and storage**: `numpy.uint32`, shape `(ny, nx)` `(slow, fast)`, **contiguous and uncompressed** (`chunks=None`, `compression=None`) to satisfy `neggia` (`check_h5_compatibility.py` rejects chunked `pixel_mask` and `neggia` lacks gzip/deflate) and avoid `durin`/`autoPROC` filter issues.
5. **Bitmask encoding**: Use bits `0..4` (`0x1` = gap/inactive/shadowed, `0x2` = dead/defective, `0x4` = under-responding, `0x8` = over-responding, `0x10` = noisy). Do **not** rely on bit 8 (`0x100`) alone because both `neggia` and `durin` ignore it, and do **not** set bit 31 on valid pixels because `dxtbx` rejects any `pixel_mask != 0`.
