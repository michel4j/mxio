# DECTRIS Eiger ZeroMQ Stream `dheader` `pixel_mask` Wire Format

Research findings for [michel4j/mxio#13](https://github.com/michel4j/mxio/issues/13), verified against official DECTRIS SIMPLON API specifications, production synchrotron receivers, and real captured Eiger DCU ZeroMQ multipart streams.

## Primary Sources

1. **DECTRIS Official Specification — *EIGER R/X SIMPLON 1.6 API Reference* (v1.3.2)**: [`SIMPLON_APIReference_v1p6.pdf`](https://media.dectris.com/SIMPLON_APIReference_v1p6.pdf) (§4.1 Table 4.1 `pixel_mask` p. 15; §4.4.1–4.4.2 Stream Subsystem pp. 28–30).
2. **DECTRIS Official Specification — *SIMPLON 1.8 API Reference* (v3.2)**: [`simplon_apireference_v1p8.pdf`](https://media.dectris.com/filer_public/6d/57/6d5779b4-2c8c-45a7-8792-6ef447f1ddde/simplon_apireference_v1p8.pdf) (§5.1 Table 5.1 `pixel_mask` / `threshold/n/pixel_mask` / `mask_to_zero` pp. 18–23; `darray` p. 26; §5.4.1–5.4.3 Stream Subsystem & Legacy Stream V1 pp. 39–45).
3. **DECTRIS Official Documentation Repository — `dectris/documentation`**:
   - [`filewriter/README.md`](https://github.com/dectris/documentation/blob/main/filewriter/README.md) (`hdf5 nexus v2024.2 nxmx` multi-channel `pixel_mask` layout)
   - [`stream_v2/README.md`](https://github.com/dectris/documentation/blob/main/stream_v2/README.md) (Stream V2 CBOR `start` message `pixel_mask` map)
4. **`DiamondLightSource/eiger-detector`** (commit [`5013edf6`](https://github.com/DiamondLightSource/eiger-detector/tree/5013edf626a3591714617156b3564c72a8398d12)):
   - [`cpp/data/common/include/EigerDefinitions.h`](https://github.com/DiamondLightSource/eiger-detector/blob/5013edf626a3591714617156b3564c72a8398d12/cpp/data/common/include/EigerDefinitions.h)
   - [`cpp/data/eigerfan/src/EigerFan.cpp`](https://github.com/DiamondLightSource/eiger-detector/blob/5013edf626a3591714617156b3564c72a8398d12/cpp/data/eigerfan/src/EigerFan.cpp)
   - [`cpp/data/frameReceiver/src/EigerFrameDecoder.cpp`](https://github.com/DiamondLightSource/eiger-detector/blob/5013edf626a3591714617156b3564c72a8398d12/cpp/data/frameReceiver/src/EigerFrameDecoder.cpp)
   - Real captured Eiger 4M DCU `dheader-1.0` multipart frames [`cpp/data/test/testdata/streamfile_1`..`streamfile_9`](https://github.com/DiamondLightSource/eiger-detector/tree/5013edf626a3591714617156b3564c72a8398d12/cpp/data/test/testdata)
5. **`SaschaAndresGrimm/EIGERStreamReceiver`** (DECTRIS reference Python receiver, commit [`86f8d972`](https://github.com/SaschaAndresGrimm/EIGERStreamReceiver/tree/86f8d97219710aec36ecc7ca73671fbe25d20397)):
   - [`fileWriter/stream2hdf.py`](https://github.com/SaschaAndresGrimm/EIGERStreamReceiver/blob/86f8d97219710aec36ecc7ca73671fbe25d20397/fileWriter/stream2hdf.py)
   - [`fileWriter/fileWriter.py`](https://github.com/SaschaAndresGrimm/EIGERStreamReceiver/blob/86f8d97219710aec36ecc7ca73671fbe25d20397/fileWriter/fileWriter.py)
   - Captured stream frames [`testScripts/streamData/streamData.000001`..`000009`](https://github.com/SaschaAndresGrimm/EIGERStreamReceiver/tree/86f8d97219710aec36ecc7ca73671fbe25d20397/testScripts/streamData)
6. **Additional Reference Simulators / Receivers**:
   - `DiamondLightSource/tickit-devices` [`src/tickit_devices/eiger/stream/eiger_stream.py`](https://github.com/DiamondLightSource/tickit-devices/blob/f8e19ad8840c8e26c2594c6d51695a55af9887d7/src/tickit_devices/eiger/stream/eiger_stream.py)
   - `LiberTEM/LiberTEM-rs` [`libertem_dectris/src/base_types.rs`](https://github.com/LiberTEM/LiberTEM-rs/blob/main/libertem_dectris/src/base_types.rs), [`background_thread.rs`](https://github.com/LiberTEM/LiberTEM-rs/blob/main/libertem_dectris/src/background_thread.rs)
   - `michel4j/sim-mx` [`src/simmx/eiger/stream.py`](https://github.com/michel4j/sim-mx/blob/b11e143610331253961d1a814847af1ff062ca59/src/simmx/eiger/stream.py)

---

## 1. Stream V1 `dheader` Protocol Version & Multipart Frame Layout

### `dheader-1.0` vs. `dheader-1.1`

- Both **SIMPLON 1.6** (§4.4.2, p. 29) and **SIMPLON 1.8** (§5.4.3 "Legacy Stream (V1) Data Access", p. 45) define **`"htype": "dheader-1.0"`** exclusively.
- **No `dheader-1.1` exists** in official DECTRIS SIMPLON 1.6 or 1.8 specifications or in any surveyed synchrotron receiver (`EIGERStreamReceiver`, `DiamondLightSource/eiger-detector`, `tickit-devices`, `LiberTEM-rs`). DECTRIS's successor protocol is **Stream V2** (TCP port `31001`, single-part CBOR messages; SIMPLON 1.8 §5.4.2, Table 5.17).
- Defensive matching with `htype.startswith("dheader")` (already used in `src/mxio/formats/eiger.py:357,417`) and `htype.startswith("dpixelmask")` remains good practice for forward compatibility.

### Multipart Layout (`header_detail = "all"`)

Stream V1 sends one ZeroMQ `PUSH`/`PULL` multipart Global Header message on TCP port `9999` after `arm` (SIMPLON 1.6 §4.4.2 pp. 29–30; SIMPLON 1.8 §5.4.3 p. 45; `EigerDefinitions.h:119-127`):

| 0-Based Index | SIMPLON Part | Condition | Format | Contents |
| --- | --- | --- | --- | --- |
| `0` | Part 1 | Always | JSON | `{"htype": "dheader-1.0", "series": <int>, "header_detail": "all" \| "basic" \| "none"}` |
| `1` | Part 2 | `"basic"` or `"all"` | JSON | Detector configuration dictionary (`{<param>: <value>}`). Max 1D arrays; **`flatfield`, `pixel_mask`, and `countrate_correction_table` are explicitly excluded**. |
| `2` | Part 3 | `"all"` only | JSON | Flatfield header: `{"htype": "dflatfield-1.0", "shape": [x, y], "type": "float32"}` |
| `3` | Part 4 | `"all"` only | Raw binary | Flatfield data blob (`x * y * 4` bytes, `<f4`) |
| **`4`** | **Part 5** | **`"all"` only** | **JSON** | **Pixel Mask header: `{"htype": "dpixelmask-1.0", "shape": [x, y], "type": "uint32"}`** |
| **`5`** | **Part 6** | **`"all"` only** | **Raw binary** | **Pixel Mask data blob (`x * y * 4` bytes, `<u4`)** |
| `6` | Part 7 | `"all"` only | JSON | Countrate table header: `{"htype": "dcountrate_table-1.0", "shape": [x, y], "type": "float32"}` (e.g., `[2, 1000]` or `[2, 4000]`) |
| `7` | Part 8 | `"all"` only | Raw binary | Countrate table data blob (`x * y * 4` bytes, `<f4`) |
| `8` *(or trailing)* | Appendix | Optional (if `header_appendix` non-empty) | String / JSON bytes | User-configured `stream/config/header_appendix` payload |

### `dpixelmask-1.0` JSON Header Keys, Compression, Byte Order & Axis Order

- **JSON keys** (SIMPLON 1.6 p. 29; SIMPLON 1.8 p. 45; verified on `streamfile_5`):
  ```json
  {"htype": "dpixelmask-1.0", "shape": [2070, 2167], "type": "uint32"}
  ```
  - `"htype"`: `"dpixelmask-1.0"`
  - `"shape"`: `[x, y]` — `[width, height]` = `[ncols, nrows]` (fast axis first).
  - `"type"`: `"uint32"` (32-bit unsigned integer; may be `"undefined"` when unavailable — see §3).
  - **No `"encoding"` key and no `"size"` key** (unlike `dimage_d-1.0`, which carries `"encoding"` and `"size"`).
- **Compression**: **None (raw uncompressed binary buffer)**. Neither `lz4` nor `bslz4` is applied to `dpixelmask-1.0`, `dflatfield-1.0`, or `dcountrate_table-1.0` (SIMPLON 1.6 §4.4.2; SIMPLON 1.8 §5.4.3; `stream2hdf.py:251`; `streamfile_4`/`streamfile_6`/`streamfile_8` exact byte counts).
- **Byte order**: **Little-endian (`<u4`)**.
  - Although SIMPLON §5.4.3 does not emit an endianness tag in `dpixelmask-1.0`, the DCU is x86_64 little-endian, SIMPLON's `darray` specification (SIMPLON 1.8 p. 26) explicitly defines `"<u4"` / `"<f4"`, and empirical verification on `streamfile_6` (below) confirms `<u4` unambiguously.
  - Parsers should decode explicitly as little-endian (`numpy.dtype(meta["type"]).newbyteorder("<")`) rather than relying on host byte order.
- **Axis / reshape order**: `"shape": [x, y]` must be reversed to `(y, x)` = `tuple(meta["shape"][::-1])` for C-contiguous `(nrows, ncols)` NumPy arrays — matching `EigerStream.parse_image` (`src/mxio/formats/eiger.py:501`) and `EIGERStreamReceiver` (`stream2hdf.py:251`).

### Empirical Verification on Captured Eiger 4M Stream (`streamfile_1`..`streamfile_9`)

Inspecting `DiamondLightSource/eiger-detector/cpp/data/test/testdata/streamfile_1`..`streamfile_9` (a real Eiger 4M DCU `header_detail="all"` capture):

- `streamfile_1` (57 B): `{"header_detail":"all","htype":"dheader-1.0","series":6}`
- `streamfile_3` (64 B): `{"htype":"dflatfield-1.0","shape":[2070,2167],"type":"float32"}`; `streamfile_4`: `17,942,760` B = `2070 * 2167 * 4`
- `streamfile_5` (63 B): `{"htype":"dpixelmask-1.0","shape":[2070,2167],"type":"uint32"}`; `streamfile_6`: `17,942,760` B = `2070 * 2167 * 4`
- `streamfile_7` (67 B): `{"htype":"dcountrate_table-1.0","shape":[2,4000],"type":"float32"}`; `streamfile_8`: `32,000` B = `2 * 4000 * 4`
- `streamfile_9` (19 B): `{"acqID": "test_1"}`

Decoding `streamfile_6` as `<u4`:
- Unique values & counts: `{0: 4235177, 1: 250330, 2: 100, 4: 16, 8: 13, 16: 54}` — exact DECTRIS bits 0–4 (`0x01`, `0x02`, `0x04`, `0x08`, `0x10`). Under `>u4`, the same bytes decode to `{0, 16777216, 33554432, 67108864, 134217728, 268435456}`, proving little-endian `<u4`.
- Reshaping to `(2167, 2070)` (`shape[::-1]`) yields **111 full-gap rows** (3 horizontal 37-pixel module gaps starting at row 514: `4 * 514 + 3 * 37 = 2167`) and **10 full-gap columns** (vertical inter-module gap at cols `1030..1039`: `2 * 1030 + 10 = 2070`). Reshaping to `(2070, 2167)` destroys the vertical gap (`0` full-gap cols), proving `[x, y] → (y, x)`.

---

## 2. Bitmask Flags & Dtype: Eiger Stream vs. Eiger HDF5 Master Files

### Bitmask Semantics (Identical Across Stream V1 and HDF5 Master Files)

Both Stream V1 (`dpixelmask-1.0`) and the DECTRIS HDF5 FileWriter export the same SIMPLON `detector/config/pixel_mask` array verbatim (SIMPLON 1.6 Table 4.1 p. 15; SIMPLON 1.8 Table 5.1 pp. 19, 23; `stream2hdf.py:251`):

| Bit | Mask (Hex) | Decimal | DECTRIS Meaning |
| --- | --- | --- | --- |
| Bit 0 | `0x00000001` | `1` | **Gap** (pixel with no sensor / module gap) |
| Bit 1 | `0x00000002` | `2` | **Dead** pixel |
| Bit 2 | `0x00000004` | `4` | **Under-responding** pixel |
| Bit 3 | `0x00000008` | `8` | **Over-responding** pixel |
| Bit 4 | `0x00000010` | `16` | **Noisy** pixel |
| Bits 5–31 | `0xFFFFFFE0` | — | **Undefined / reserved** (custom masks uploaded via `PUT .../config/pixel_mask` may set additional non-zero bits) |

- **Dtype**: `uint32` (`<u4`) in both Stream V1 (`dpixelmask-1.0`) and Eiger HDF5 master files (`/entry/instrument/detector/detectorSpecific/pixel_mask`, and multi-channel NXmx `/entry/instrument/detector/<CHANNELNAME>_channel/pixel_mask`).
- **Bitwise combinations**: Flags are OR-ed per pixel (e.g., dead + noisy = `0x12` = `18`); `0` means valid/unmasked pixel.
- **Interaction with `pixel_mask_applied` and `mask_to_zero`** (SIMPLON 1.8 Table 5.1 pp. 18–20):
  - When `pixel_mask_applied == True` (default), pixels with any non-zero bit in `pixel_mask` are written into image frames as `(2**bit_depth_image) - 1` (e.g., `65535` for `uint16`, `4294967295` for `uint32`), or `0` when `mask_to_zero == True`.
  - Note: `EigerStream.parse_image` (`src/mxio/formats/eiger.py:539-540`) views unsigned image data as signed (`int16`/`int32`), so `(2**bit_depth_image) - 1` appears as `-1` in `ImageFrame.data`.
- **Multi-threshold EIGER2 note** (SIMPLON 1.8 Table 5.1 p. 19; `dectris/documentation/filewriter/README.md`; `stream_v2/README.md`):
  - In Stream V1, `dpixelmask-1.0` transmits `pixel_mask`, which SIMPLON 1.8 maps to `threshold/1/pixel_mask`.
  - In Stream V2 (CBOR `start` message) and the `"hdf5 nexus v2024.2 nxmx"` FileWriter, `pixel_mask` is keyed per channel (`threshold_1`, `threshold_2`, `difference`, where `p_diff = p_lower | p_upper`).

---

## 3. Edge Cases & `mxio` Implementation Notes

1. **`header_detail == "basic"` (SIMPLON 1.6 default)**:
   - Only Parts 1–2 (indices `0..1`, plus optional `header_appendix` at index `2`) are transmitted.
   - No `dpixelmask-1.0` frame is sent; `pixel_mask` must be `None`.
2. **`header_detail == "none"`**:
   - Only Part 1 (index `0`, plus optional `header_appendix` at index `1`) is transmitted; neither detector config nor `dpixelmask-1.0` is present.
   - **Existing gap in `src/mxio/formats/eiger.py:455`**: `parse_header` currently does `info = json.loads(message[1])` unconditionally, which raises `IndexError` on a 1-part `header_detail="none"` message (or misinterprets `header_appendix` as detector config if 2 parts arrive).
3. **Empty or `"undefined"` `dpixelmask-1.0` blobs when `header_detail == "all"`**:
   - Real DCU capture `SaschaAndresGrimm/EIGERStreamReceiver/testScripts/streamData/streamData.000005`..`000006` emits:
     ```json
     {"htype":"dpixelmask-1.0","shape":[],"type":"undefined"}
     ```
     followed by a **0-byte** blob (same for `dflatfield-1.0` in `streamData.000003`..`000004`).
   - `michel4j/sim-mx` (`src/simmx/eiger/stream.py:109-115`) emits:
     ```json
     {"htype":"dpixelmask-1.0","shape":[0,0],"type":"uint32"}
     ```
     followed by `b""`.
   - Parsers **must** treat `type == "undefined"`, `len(shape) != 2`, `0 in shape`, `len(blob) == 0`, or `len(blob) != shape[0] * shape[1] * dtype.itemsize` as "no pixel mask" (`None`) rather than raising.
4. **Omitted, reordered, or non-standard appendix frames & `header_appendix`**:
   - **Spec vs. practice on `header_appendix`**: SIMPLON 1.8 §5.4.3 lists `header_appendix` as *"only if `header_detail` is `'all'`"* (and SIMPLON 1.6 p. 30 had a copy-paste typo reading *"Countrate Table data blob"*), whereas `DiamondLightSource/eiger-detector` (`EigerFan.cpp:508-552`) explicitly checks `ZMQ_RCVMORE` and accepts a trailing `header_appendix` for `"none"` (index `1`), `"basic"` (index `2`), and `"all"` (index `8`).
   - **Non-standard `htype` in simulators**: `DiamondLightSource/tickit-devices` (`eiger_stream.py:72`) emits `"htype": "flatfield-1.0"` (missing leading `d`) for Part 3 while still emitting `"dpixelmask-1.0"` for Part 5.
   - **Recommended parsing strategy for `EigerStream.parse_header`**: Instead of hardcoding `message[4]` / `message[5]`, iterate over `message[2:]` (when `header_detail == "all"` or `len(message) > 2`), inspecting JSON header frames and matching `htype.startswith("dpixelmask")` paired with the immediately following frame `message[i + 1]`. This cleanly tolerates omitted calibration blocks, reordered blocks, unknown future blocks, `flatfield-1.0` typos, and trailing `header_appendix` frames.
