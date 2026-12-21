# mxio

**mxio** is a Python I/O library for X-ray area detector diffraction data across synchrotron beamline and laboratory file formats as well as live detector streams.

It provides a unified interface over one-file-per-Frame **File Series** and multi-Frame **Containers**, automatically identifying formats via an extensible plugin registry and normalizing detector headers, experimental geometry, and 2D pixel intensity arrays into consistent Python data structures.

## Features

- **Automatic format detection**: Identifies files by binary signatures and structure through `mxio.plugins` entry points.
- **Unified DataSet API**: Traverse File Series and multi-Frame Containers identically with random access (`get_frame`), sequential navigation (`next_frame`, `prev_frame`), iteration (`frames`), and Sweep discovery (`get_sweeps`).
- **Normalized metadata & geometry**: Every `ImageFrame` exposes consistent units and fields (`wavelength`, `distance`, `pixel_size`, `center`, `size`, `start_angle`, `delta_angle`, `two_theta`, `exposure`, `cutoff_value`, `geometry`, and pixel statistics).
- **Fast header-only reading**: Inspect Frame metadata via `read_header()` without decompressing pixel arrays.
- **Export support**: Write DataSets or iterables of `ImageFrame` objects to HDF5/NXmx Containers (with Bitshuffle-LZ4, Gzip, or uncompressed storage) and export individual Frames to byte-offset compressed mini-CBF.
- **Live detector streams**: Decode live Dectris Eiger ZeroMQ multipart streams (`dheader-1.0` / `dimage-1.0`).

## Supported File Format Plugins

Built-in plugins are registered under the `mxio.plugins` entry point group:

| Plugin | Class | Kind | Capabilities | Formats / Detectors |
| :--- | :--- | :--- | :--- | :--- |
| `CBF` | `mxio.formats.cbf.CBFDataSet` | File Series | Read, Write (mini-CBF) | Full-CBF and mini-CBF (`SLS_1.0`, `PILATUS_1.2`) via `pycbf` |
| `HDF5` | `mxio.formats.hdf5.HDF5DataSet` | Container | Read, Write | Dectris Eiger HDF5 and NeXus NXmx (`.h5`, `.nxs`) with Bitshuffle-LZ4 / Gzip |
| `MARCCD` | `mxio.formats.marccd.MarCCDDataSet` | File Series | Read | MarCCD / Rayonix TIFF (`.mccd`, `.tif`) |
| `MAR345` | `mxio.formats.mar345.MAR345DataSet` | File Series | Read | MAR345 image plate (big- and little-endian) |
| `RAXIS` | `mxio.formats.raxis.RAXISDataSet` | File Series | Read | Rigaku R-AXIS image plate / area detector |
| `SMV` | `mxio.formats.smv.SMVDataSet` | File Series | Read | ADSC Quantum, Saturn, Brandeis CCD, NOIR-1, R-AXIS4 SMV |
| `SFRM` | `mxio.formats.sfrm.SFRMDataSet` | File Series | Read | Bruker / Siemens SFRM (Format 86 and Format 100) |

### Live Streams

In addition to disk-backed plugins, `mxio.formats.eiger.EigerStream` decodes live Dectris Eiger ZeroMQ multipart streams supporting both LZ4 and Bitshuffle-LZ4 pixel encodings (requires the `stream` optional dependency group).

## Installation

Requires **Python 3.9–3.x** (`>=3.9,<4.0`).

### Using `pip`

```bash
pip install mxio
```

To include optional dependencies (`lz4`, `pyzmq`) for live Eiger ZeroMQ streams:

```bash
pip install "mxio[stream]"
```

### Using `uv`

```bash
uv add mxio
# or with live stream support:
uv add "mxio[stream]"
```

### From Source

```bash
git clone https://github.com/michel4j/mxio.git
cd mxio
uv sync --all-extras
```

Run the test suite:

```bash
uv run python -m unittest
```

## Usage Examples

### Opening a DataSet and Inspecting a Frame

Use `mxio.read_image()` with a context manager to open any supported File Series member or Container master file:

```python
import mxio

with mxio.read_image("path/to/lysozyme_0001.cbf") as dset:
    print(f"DataSet: {dset.name} ({dset.size} frames)")
    print(f"Sweeps:  {dset.get_sweeps()}")

    frame = dset.frame
    print(f"Detector:   {frame.detector} ({frame.format})")
    print(f"Size:       {frame.size.x} x {frame.size.y} px")
    print(f"Pixel size: {frame.pixel_size.x} x {frame.pixel_size.y} mm")
    print(f"Beam center:{frame.center.x}, {frame.center.y} px")
    print(f"Distance:   {frame.distance} mm")
    print(f"Wavelength: {frame.wavelength} A")
    print(f"Oscillation:{frame.start_angle} + {frame.delta_angle} deg")
    print(f"Array:      {frame.data.shape}, dtype={frame.data.dtype}")
```

### Navigating and Iterating Over Frames

```python
import mxio

# Open directly at a specific 1-based Frame index
with mxio.read_image("path/to/run_master.h5", frame=10) as dset:
    frame_10 = dset.frame
    frame_11 = dset.next_frame()
    frame_10_again = dset.prev_frame()
    frame_50 = dset.get_frame(50)

    # Iterate through all Frames in the DataSet
    for frame in dset.frames():
        print(dset.index, frame.start_angle, frame.maximum)
```

Backwards-compatible Container pseudo-paths (e.g., `"path/to/run_master.h5/000010"`) are also accepted by `read_image()` and `read_header()`.

### Reading Header Metadata Without Pixel Data

`mxio.read_header()` parses normalized metadata without decoding or decompressing pixel arrays:

```python
import mxio

header = mxio.read_header("path/to/run_master.h5", frame=5)
print(header["detector"], header["wavelength"], header["start_angle"])
```

### Saving a DataSet to HDF5 / NXmx

Convert any opened `DataSet` (or any iterable of `ImageFrame` objects) into an NXmx or Eiger HDF5 Container with `mxio.save_dataset()`:

```python
import mxio

with mxio.read_image("path/to/lysozyme_0001.cbf") as dset:
    master_path = mxio.save_dataset(
        "output/lysozyme_master.h5",
        dset,
        schema="nxmx",            # "nxmx" or "hdf5"
        frames_per_file=200,      # max Frames per external chunk file
        compression="bitshuffle", # "bitshuffle", "gzip", or None
        overwrite=True,
    )
    print(f"Wrote {master_path}")
```

### Exporting a Single Frame to mini-CBF

```python
import mxio
from mxio.formats.cbf import CBFDataSet

with mxio.read_image("path/to/run_master.h5", frame=1) as dset:
    CBFDataSet.save_frame("output/frame_0001.cbf", dset.frame)
```

### Consuming a Live Eiger ZeroMQ Stream

```python
from mxio.formats.eiger import EigerStream

# Consume a single Series (stops automatically at dseries_end)
with EigerStream("tcp://eiger-host:9999", socket_type="PULL", timeout=10.0) as stream:
    for frame in stream:
        print(f"{stream.name} Frame {stream.index}/{stream.size}: max={frame.maximum}")
```

To consume multiple consecutive Series over one connection:

```python
from mxio.formats.eiger import EigerStream

with EigerStream("tcp://eiger-host:9999", socket_type="PULL") as stream:
    for series in stream.iter_series():
        print(f"Starting {series.name} ({series.size} frames)")
        for frame in series:
            print(f"  Frame {stream.index}: max={frame.maximum}")
```

For custom ZeroMQ socket handling, `EigerStream()` can still be used offline without `pyzmq` by calling `parse_header(parts)` and `parse_image(parts)` directly.

### Extending mxio with a Custom Format Plugin

Implement a subclass of `FileSeriesDataSet` (one file per Frame) or `ContainerDataSet` (multi-Frame archive):

```python
from typing import Any, BinaryIO
import numpy as np
from numpy.typing import NDArray
from mxio.dataset import FileSeriesDataSet


class CustomDataSet(FileSeriesDataSet):
    @classmethod
    def identify(cls, file: BinaryIO, extension: str) -> tuple[str, ...]:
        if file.read(4) == b"CSTM":
            return ("Custom Detector Image",)
        return ()

    @classmethod
    def parse_header_stream(
        cls,
        stream: BinaryIO,
        filename: str = "",
        tags: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        # Return normalized header dict matching mxio.types.HeaderAttrs
        ...

    def read_stream(
        self, stream: BinaryIO, filename: str = ""
    ) -> tuple[dict[str, Any], NDArray]:
        header = self.parse_header_stream(stream, filename=filename, tags=self.tags)
        data = np.zeros((int(header["size"].y), int(header["size"].x)), dtype=np.int32)
        return header, data
```

Register the module under the `mxio.plugins` entry point group in your package's `pyproject.toml`:

```toml
[project.entry-points."mxio.plugins"]
CUSTOM = "my_package.custom_format"
```

## License

MIT License — Copyright (c) 2020 Canadian Light Source, Inc. See [LICENSE](LICENSE).
