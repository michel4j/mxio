from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Optional, Union

import numpy
from numpy.typing import NDArray

from mxio.misc import bshuf
from mxio.types import (
    Geometry,
    ImageFrame,
    SIGNED_PIXEL_DTYPES,
    XYPair,
    build_frame,
    coerce_pixel_mask_uint32,
)

logger = logging.getLogger(__name__)

__all__ = [
    "EigerStream",
    "EigerSeries",
    "TYPES",
    "HEADER_FIELDS",
    "CONVERTERS",
]

TYPES = SIGNED_PIXEL_DTYPES

HEADER_FIELDS: dict[str, Any] = {
    "detector": "description",
    "serial_number": "detector_number",
    "two_theta": "two_theta_start",
    "pixel_size": ("x_pixel_size", "y_pixel_size"),
    "exposure": "count_time",
    "wavelength": "wavelength",
    "distance": "detector_distance",
    "center": ("beam_center_x", "beam_center_y"),
    "sensor_thickness": "sensor_thickness",
    "size": ("x_pixels_in_detector", "y_pixels_in_detector"),
    "count_cutoff": ("bit_depth_readout", "nframes_sum"),
}

CONVERTERS: dict[str, Callable[[Any], Any]] = {
    "pixel_size": lambda v: float(v) * 1000.0,
    "exposure": float,
    "wavelength": float,
    "distance": lambda v: float(v) * 1000.0,
    "center": float,
    "num_frames": int,
    "sensor_thickness": lambda v: float(v) * 1000.0,
    "size": int,
}


def _import_zmq() -> Any:
    """Import ``zmq`` lazily, raising an actionable error if missing."""
    try:
        import zmq
    except ImportError as exc:
        raise ImportError(
            "pyzmq is required for live EigerStream connections. "
            "Install it with: pip install 'mxio[stream]'"
        ) from exc
    return zmq


def _is_endpoint(value: Union[PathLike, str]) -> bool:
    """Return ``True`` if ``value`` looks like a ZeroMQ endpoint URL."""
    return isinstance(value, str) and "://" in value


def _resolve_socket_type(zmq_mod: Any, socket_type: Union[str, int]) -> int:
    """Resolve a ZeroMQ socket type name or constant to a ``zmq`` integer."""
    valid = {
        "PULL": zmq_mod.PULL,
        "SUB": zmq_mod.SUB,
    }
    if isinstance(socket_type, str):
        key = socket_type.upper()
        if key in valid:
            return valid[key]
    elif isinstance(socket_type, int) and not isinstance(socket_type, bool):
        if socket_type in valid.values():
            return socket_type
    raise ValueError(
        f"Unsupported socket_type {socket_type!r}; expected 'PULL' or 'SUB'."
    )


class EigerSeries:
    """A single diffraction Series received over an :class:`EigerStream`.

    Iterating over an :class:`EigerSeries` yields each :class:`ImageFrame`
    until the end-of-series marker (``dseries_end``) is received.
    """

    name: str
    size: int
    identifier: str
    header: dict[str, Any]

    def __init__(self, stream: EigerStream, header: Mapping[str, Any]) -> None:
        """Initialize an :class:`EigerSeries` bound to an active :class:`EigerStream`.

        :param stream: Parent :class:`EigerStream` receiving the Series messages.
        :param header: Normalized global header metadata parsed from ``dheader``.
        """
        self._stream = stream
        self.name = stream.name
        self.size = stream.size
        self.identifier = stream.identifier
        self.header = dict(header)
        self._exhausted = False

    def __repr__(self) -> str:
        """Return a developer-readable representation of this Series."""
        return (
            f"{self.__class__.__name__}(name={self.name!r}, "
            f"size={self.size!r}, identifier={self.identifier!r})"
        )

    def __iter__(self) -> Iterator[ImageFrame]:
        """Iterate over all :class:`ImageFrame` objects in this Series.

        :returns: Iterator yielding each decoded :class:`ImageFrame` until ``dseries_end``.
        :raises TimeoutError: If the underlying Stream times out waiting for a message.
        """
        if self._exhausted:
            return
        try:
            while True:
                frame = self._stream.next_frame()
                if frame is None:
                    self._exhausted = True
                    return
                yield frame
        finally:
            if not self._stream._in_series:
                self._exhausted = True


class EigerStream:
    """Live Eiger ZeroMQ multipart Stream client and standalone message parser.

    Can be used either as a high-level ZeroMQ client by providing an ``endpoint``
    URL (e.g. ``EigerStream("tcp://eiger-host:9999", socket_type="PULL")``) or as
    a low-level offline parser (``EigerStream()``) by calling :meth:`parse_header`
    and :meth:`parse_image` directly without requiring ``pyzmq``.
    """

    name: str
    directory: Path
    size: int
    index: int
    series: NDArray
    identifier: str
    global_header: dict[str, Any]
    geometry: Optional[Geometry]
    frame: Optional[ImageFrame]
    pixel_mask: Optional[NDArray[numpy.uint32]]
    endpoint: Optional[str]
    socket_type: Union[str, int]
    timeout: Optional[float]
    topic: bytes
    bind: bool

    def __init__(
        self,
        endpoint: Optional[Union[PathLike, str]] = None,
        socket_type: Union[str, int] = "PULL",
        *,
        directory: Optional[Union[PathLike, str]] = None,
        timeout: Optional[float] = None,
        topic: Union[bytes, str] = b"",
        bind: bool = False,
        context: Optional[Any] = None,
    ) -> None:
        """Initialize an :class:`EigerStream`.

        When ``endpoint`` is a ZeroMQ URL (containing ``"://"``), a ZeroMQ socket
        is created and connected (or bound when ``bind=True``) immediately. For
        backward compatibility, passing a :class:`os.PathLike` or a string without
        ``"://"`` as the first positional argument treats it as ``directory`` in
        offline parser-only mode.

        :param endpoint: ZeroMQ endpoint URL (e.g. ``"tcp://eiger-host:9999"``),
            or a legacy directory path when used in offline parser mode.
        :param socket_type: ZeroMQ socket type name (``"PULL"`` or ``"SUB"``) or
            corresponding ``zmq`` integer constant.
        :param directory: Optional base directory used to derive the Stream identifier.
        :param timeout: Optional receive timeout in seconds (``None`` blocks indefinitely).
        :param topic: Subscription topic prefix used when ``socket_type`` is ``"SUB"``.
        :param bind: If ``True``, bind the ZeroMQ socket instead of connecting.
        :param context: Optional external ``zmq.Context`` to reuse (not terminated on close).
        :raises ValueError: If both a positional directory and ``directory`` keyword
            are provided, or if ``socket_type`` or ``timeout`` is invalid.
        :raises ImportError: If ``endpoint`` is given and ``pyzmq`` is not installed.
        """
        resolved_endpoint: Optional[str]
        if endpoint is not None and not _is_endpoint(endpoint):
            if directory is not None:
                raise ValueError(
                    "Cannot pass both a positional directory and the directory keyword argument."
                )
            directory = endpoint
            resolved_endpoint = None
        else:
            resolved_endpoint = str(endpoint) if endpoint is not None else None

        self.name = ""
        self.directory = Path() if directory is None else Path(directory)
        self.size = 0
        self.index = 0
        self.series = numpy.array([], dtype=int)
        self.identifier = ""
        self.global_header = {}
        self.geometry = None
        self.frame = None
        self.pixel_mask = None

        self.endpoint = resolved_endpoint
        self.socket_type = socket_type
        self.timeout = timeout
        self.topic = topic.encode("utf-8") if isinstance(topic, str) else bytes(topic)
        self.bind = bind

        self._external_context = context
        self._context: Optional[Any] = None
        self._owns_context = False
        self._socket: Optional[Any] = None
        self._again_exc: type[BaseException] = TimeoutError
        self._in_series = False

        if self.endpoint is not None:
            self.connect()

    @property
    def is_connected(self) -> bool:
        """Return ``True`` if this Stream currently holds an open ZeroMQ socket."""
        return self._socket is not None

    def connect(self, endpoint: Optional[str] = None) -> EigerStream:
        """Open and connect (or bind) the ZeroMQ socket for this Stream.

        :param endpoint: Optional ZeroMQ endpoint URL overriding ``self.endpoint``.
        :returns: This :class:`EigerStream` instance.
        :raises ValueError: If no endpoint is configured, or if ``socket_type`` or
            ``timeout`` is invalid.
        :raises ImportError: If ``pyzmq`` is not installed.
        """
        if endpoint is not None:
            self.endpoint = endpoint
        if self.endpoint is None:
            raise ValueError("No ZeroMQ endpoint configured for EigerStream.connect().")
        if self.timeout is not None and self.timeout < 0:
            raise ValueError("timeout must be non-negative or None.")

        if self._socket is not None:
            self.close()

        zmq_mod = _import_zmq()
        sock_type = _resolve_socket_type(zmq_mod, self.socket_type)

        if self._external_context is not None:
            ctx = self._external_context
            owns_context = False
        else:
            ctx = zmq_mod.Context()
            owns_context = True

        sock = None
        try:
            sock = ctx.socket(sock_type)
            sock.setsockopt(zmq_mod.LINGER, 0)
            if sock_type == zmq_mod.SUB:
                sock.setsockopt(zmq_mod.SUBSCRIBE, self.topic)
            if self.timeout is not None:
                sock.setsockopt(zmq_mod.RCVTIMEO, int(self.timeout * 1000))
            if self.bind:
                sock.bind(self.endpoint)
            else:
                sock.connect(self.endpoint)
        except Exception:
            if sock is not None:
                sock.close(linger=0)
            if owns_context:
                ctx.term()
            raise

        self._context = ctx
        self._owns_context = owns_context
        self._socket = sock
        self._again_exc = zmq_mod.Again
        return self

    def close(self) -> None:
        """Close the ZeroMQ socket and terminate any owned ZeroMQ context."""
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        if self._owns_context and self._context is not None:
            self._context.term()
        self._context = None
        self._owns_context = False

    def __enter__(self) -> EigerStream:
        """Enter the context manager, connecting if an endpoint is configured.

        :returns: This :class:`EigerStream` instance.
        """
        if self._socket is None and self.endpoint is not None:
            self.connect()
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Exit the context manager and close the ZeroMQ connection."""
        self.close()

    def _recv_message(self) -> tuple[str, Sequence[bytes]]:
        """Receive one multipart ZeroMQ message and extract its ``htype``."""
        if self._socket is None:
            raise RuntimeError("EigerStream is not connected to a ZeroMQ endpoint.")
        try:
            parts = self._socket.recv_multipart()
        except self._again_exc as exc:
            raise TimeoutError(
                f"Timed out waiting for Eiger stream message after {self.timeout}s"
            ) from exc

        try:
            preamble = json.loads(parts[0])
            htype = str(preamble.get("htype", ""))
        except (IndexError, ValueError, TypeError, AttributeError):
            htype = ""
        return htype, parts

    def next_frame(self) -> Optional[ImageFrame]:
        """Receive and decode the next :class:`ImageFrame` from the live Stream.

        Automatically handles ``dheader`` messages to initialize Series metadata,
        skips ``dimage`` frames received before a ``dheader``, and ignores unknown
        message types.

        :returns: Next decoded :class:`ImageFrame`, or ``None`` when ``dseries_end``
            terminates the active Series.
        :raises RuntimeError: If the Stream is not connected to a ZeroMQ endpoint.
        :raises TimeoutError: If receiving a message exceeds ``self.timeout``.
        """
        while True:
            htype, parts = self._recv_message()
            if htype.startswith("dheader"):
                self.parse_header(parts)
            elif htype.startswith("dimage"):
                if not self._in_series:
                    logger.warning(
                        "Skipping Eiger dimage frame received before dheader."
                    )
                    continue
                return self.parse_image(parts)
            elif htype.startswith("dseries_end"):
                if not self._in_series:
                    logger.debug(
                        "Ignoring Eiger dseries_end received before dheader."
                    )
                    continue
                self._in_series = False
                return None
            else:
                logger.debug("Ignoring Eiger stream message with htype=%r.", htype)

    def frames(self, *, continuous: bool = False) -> Iterator[ImageFrame]:
        """Iterate over decoded :class:`ImageFrame` objects from the live Stream.

        :param continuous: If ``False`` (default), stop at ``dseries_end`` for the
            current Series. If ``True``, continue seamlessly across subsequent Series.
        :returns: Iterator yielding decoded :class:`ImageFrame` objects.
        :raises RuntimeError: If the Stream is not connected to a ZeroMQ endpoint.
        :raises TimeoutError: If receiving a message exceeds ``self.timeout``.
        """
        while True:
            frame = self.next_frame()
            if frame is None:
                if continuous:
                    continue
                return
            yield frame

    def __iter__(self) -> Iterator[ImageFrame]:
        """Iterate over :class:`ImageFrame` objects in the next or current Series.

        Equivalent to ``self.frames(continuous=False)``.

        :returns: Iterator yielding decoded :class:`ImageFrame` objects until ``dseries_end``.
        """
        return self.frames(continuous=False)

    def iter_series(self) -> Iterator[EigerSeries]:
        """Iterate over consecutive :class:`EigerSeries` received on this Stream.

        Each yielded :class:`EigerSeries` exposes Series metadata (``name``,
        ``size``, ``header``, ``identifier``) and can be iterated to consume its
        Frames. If the caller breaks out of a Series early, any remaining unread
        Frames of that Series are drained before yielding the next Series.

        :returns: Iterator yielding :class:`EigerSeries` instances.
        :raises RuntimeError: If the Stream is not connected to a ZeroMQ endpoint.
        :raises TimeoutError: If receiving a message exceeds ``self.timeout``.
        """
        while True:
            htype, parts = self._recv_message()
            if htype.startswith("dheader"):
                header = self.parse_header(parts)
                yield EigerSeries(self, header)
            elif htype.startswith("dseries_end"):
                self._in_series = False
            elif htype.startswith("dimage"):
                if not self._in_series:
                    logger.warning(
                        "Skipping Eiger dimage frame received before dheader."
                    )
                else:
                    logger.debug("Draining unconsumed Eiger dimage frame.")
            else:
                logger.debug("Ignoring Eiger stream message with htype=%r.", htype)

    def set_frame(
        self, header: Mapping[str, Any], data: Optional[NDArray], index: int = 1
    ) -> ImageFrame:
        """Build and store the current :class:`ImageFrame` and Frame index.

        :param header: Normalized Frame header mapping.
        :param data: Two-dimensional pixel intensity array, or ``None`` if decoding failed.
        :param index: 1-based Frame index within the Stream.
        :returns: Constructed :class:`ImageFrame`.
        """
        frame = build_frame(header, data)
        self.geometry = frame.geometry
        self.frame = frame
        self.index = index
        return frame

    def _parse_dpixelmask(self, message: Sequence[bytes]) -> Optional[NDArray[numpy.uint32]]:
        """Scan ``message[2:]`` for a ``dpixelmask`` JSON header + raw payload pair."""
        i = 2
        while i < len(message):
            part = message[i]
            try:
                header = json.loads(part)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                i += 1
                continue
            if not isinstance(header, dict):
                i += 1
                continue
            htype = header.get("htype")
            if not (isinstance(htype, str) and htype.startswith("dpixelmask")):
                i += 1
                continue

            if i + 1 >= len(message):
                logger.warning("Ignoring dpixelmask header with missing payload frame")
                return None

            payload = message[i + 1]
            raw_type = header.get("type")
            raw_shape = header.get("shape")
            if not isinstance(raw_type, str) or raw_type == "undefined":
                logger.warning("Ignoring dpixelmask with unsupported type %r", raw_type)
                return None
            if (
                not isinstance(raw_shape, (list, tuple))
                or len(raw_shape) != 2
                or not all(isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 for dim in raw_shape)
            ):
                logger.warning("Ignoring dpixelmask with invalid shape %r", raw_shape)
                return None

            try:
                dtype = numpy.dtype(raw_type)
            except TypeError:
                logger.warning("Ignoring dpixelmask with unrecognized dtype %r", raw_type)
                return None
            if dtype.kind not in ("i", "u", "b"):
                logger.warning("Ignoring dpixelmask with non-integer dtype %r", dtype)
                return None
            if dtype.byteorder == "=" and dtype.itemsize > 1:
                dtype = dtype.newbyteorder("<")

            shape_yx = (int(raw_shape[1]), int(raw_shape[0]))
            expected_bytes = shape_yx[0] * shape_yx[1] * dtype.itemsize
            if len(payload) != expected_bytes:
                logger.warning(
                    "Ignoring dpixelmask payload length mismatch: got %d bytes, expected %d for shape %s and dtype %s",
                    len(payload),
                    expected_bytes,
                    raw_shape,
                    dtype,
                )
                return None

            try:
                arr = numpy.frombuffer(payload, dtype=dtype).reshape(shape_yx)
                return coerce_pixel_mask_uint32(arr)
            except ValueError as exc:
                logger.warning("Ignoring invalid dpixelmask payload: %s", exc)
                return None
        return None

    def parse_header(self, message: Sequence[bytes]) -> dict[str, Any]:
        """Parse a multipart ``dheader-1.0`` message and initialize Stream metadata.

        :param message: Multipart ZeroMQ message frames containing JSON preamble and header.
        :returns: Normalized global header metadata dictionary for the Stream.
        """
        """Parse multipart ``dheader-1.0`` message and initialize stream metadata."""
        if len(message) < 2:
            raise ValueError("dheader message requires at least 2 parts")

        self.pixel_mask = None
        preamble = json.loads(message[0])
        info = json.loads(message[1])

        metadata: dict[str, Any] = {}
        for key, field in HEADER_FIELDS.items():
            converter = CONVERTERS.get(key, lambda v: v)
            try:
                if not isinstance(field, (tuple, list)):
                    metadata[key] = converter(info[field])
                else:
                    metadata[key] = tuple(converter(info[sub_field]) for sub_field in field)
            except (ValueError, KeyError, TypeError):
                pass

        for axis in ("chi", "kappa", "omega", "phi"):
            if info.get(f"{axis}_increment", 0) > 0:
                metadata["start_angle"] = info[f"{axis}_start"]
                metadata["delta_angle"] = info[f"{axis}_increment"]
                break

        if "count_cutoff" in metadata:
            metadata["count_cutoff"] = (
                2 ** metadata["count_cutoff"][0] * metadata["count_cutoff"][1]
            )

        self.name = f'series-{preamble["series"]}'
        self.size = int(info["nimages"]) * int(info["ntrigger"])
        self.series = numpy.arange(self.size, dtype=int) + 1
        self.global_header = metadata
        self.identifier = hashlib.blake2s(
            bytes(self.directory) + self.name.encode("utf-8"), digest_size=16
        ).hexdigest()
        self._in_series = True
        self.pixel_mask = self._parse_dpixelmask(message)
        return metadata

    def parse_image(self, message: Sequence[bytes]) -> ImageFrame:
        """Parse a multipart ``dimage-1.0`` message and update ``self.frame``.

        :param message: Multipart ZeroMQ message frames containing Frame info, pixel
            metadata, and compressed pixel bytes.
        :returns: Constructed :class:`ImageFrame` for the received message.
        """
        info = json.loads(message[0])
        metadata = json.loads(message[1])
        img_data = message[2]

        data_type = numpy.dtype(metadata["type"])
        shape = tuple(metadata["shape"][::-1])
        size = int(numpy.prod(shape))
        encoding = metadata["encoding"]
        if encoding[-1] in ("<", ">"):
            data_type = data_type.newbyteorder(encoding[-1])

        index = int(info["frame"]) + 1
        header: dict[str, Any] = {
            "format": "Eiger Stream",
            "detector": self.global_header["detector"],
            "two_theta": self.global_header["two_theta"],
            "pixel_size": XYPair(*self.global_header["pixel_size"]),
            "size": XYPair(*self.global_header["size"]),
            "exposure": self.global_header["exposure"],
            "cutoff_value": 2.8e6,
            "filename": self.name,
            "wavelength": self.global_header["wavelength"],
            "distance": self.global_header["distance"],
            "center": XYPair(*self.global_header["center"]),
            "start_angle": self.global_header["start_angle"]
            + index * self.global_header["delta_angle"],
            "delta_angle": self.global_header["delta_angle"],
            "sensor_thickness": self.global_header["sensor_thickness"],
        }

        data: Optional[NDArray]
        try:
            if encoding.startswith("lz4"):
                import lz4.block

                arr_bytes = lz4.block.decompress(
                    img_data, uncompressed_size=size * data_type.itemsize
                )
                raw_data = numpy.frombuffer(arr_bytes, dtype=data_type).reshape(*shape)
            elif encoding.startswith("bs"):
                raw_data = bshuf.decompress_lz4(img_data[12:], shape, data_type)
            else:
                raise RuntimeError(f"Unknown encoding {encoding}")
            signed_dtype = TYPES.get(metadata["type"], raw_data.dtype)
            data = raw_data.view(signed_dtype)
        except Exception as exc:
            logger.error("Error parsing frame data: %s", exc)
            data = None

        return self.set_frame(header, data, index)
