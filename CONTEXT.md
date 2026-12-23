# mxio

X-ray area detector diffraction image I/O across synchrotron beamline file formats and live detector streams.

## Language

**Frame**:
A single diffraction exposure consisting of detector header metadata, experimental geometry, and a 2D pixel intensity array.
_Avoid_: Image, exposure, slice

**DataSet**:
An ordered collection of Frames belonging to one diffraction data-collection run on disk.
_Avoid_: Run, scan, collection

**File Series**:
A DataSet stored as one file per Frame, linked by a shared filename template and numeric frame index.
_Avoid_: Image sequence, multi-file dataset

**Container**:
A DataSet stored as a multi-frame archive (such as HDF5 or NXmx) where many Frames live inside one master file or linked data sections.
_Avoid_: Archive, bundle, HDF5 series

**Sweep**:
A contiguous range `(start, end)` of integer Frame indices present in a DataSet.
_Avoid_: Wedge, range, segment

**Stream**:
A live network feed of diffraction Frames delivered over ZeroMQ rather than read from disk, which may carry one or more Series over a single connection.
_Avoid_: Live dataset, socket dataset

**Series**:
A single diffraction acquisition delivered over a Stream, bounded by a header, its sequence of Frames, and an end-of-series marker.
_Avoid_: Stream dataset, live run, acquisition

**Pixel Mask**:
A 2D per-pixel bitmask matching detector dimensions that flags unmeasured or defective pixels across a DataSet or Series.
_Avoid_: Bad pixel map, untrusted mask, static mask
