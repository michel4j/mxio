"""File Series path parsing and Sweep index compression utilities."""

from __future__ import annotations

import re
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Optional, Union

import numpy
from numpy.typing import ArrayLike

__all__ = [
    "split_frame_path",
    "parse_sweep_name",
    "find_sweep",
    "compress_sweeps",
]


def split_frame_path(
    filename: Union[PathLike, str],
    frame: Optional[int] = None,
) -> tuple[Path, Optional[int]]:
    """Normalize a file path and optional Frame index at the outer entry seam.

    Supports both the primary ``(path, frame=N)`` interface and backwards-compatible
    Container pseudo-paths such as ``/path/to/master.h5/000001``.

    :param filename: Path to a Frame file or Container pseudo-path.
    :param frame: Optional explicit Frame index overriding any pseudo-path suffix.
    :returns: Two-tuple of ``(resolved_path, frame_index)``.
    """
    path = Path(filename)
    if re.match(r"^\d+$", path.name) and not path.exists():
        pseudo_index = int(path.name)
        return path.parent, frame if frame is not None else pseudo_index
    return path, frame


def parse_sweep_name(file_name: str, name: str = r".+?") -> dict[str, Any]:
    """Parse a single filename into File Series metadata without touching the filesystem.

    :param file_name: Base filename of a single Frame file.
    :param name: Optional regex pattern matching the root DataSet name.
    :returns: Dictionary containing ``"name"``, ``"index"``, ``"template"``, ``"glob"``,
        ``"pattern"``, and ``"width"``.
    """
    pattern = re.compile(
        rf"^(?P<name>{name})"
        r"(?P<separator>[._-]?)"
        r"(?P<field>\d{3,12})"
        r"(?P<extension>(?:\.\D\w+)?)$"
    )
    matched = pattern.match(file_name)
    if not matched:
        return {
            "name": file_name,
            "index": 0,
            "template": file_name,
            "glob": file_name,
            "pattern": "",
            "width": 0,
        }

    params = matched.groupdict()
    root_name = params["name"]
    width = len(params["field"])
    index = int(params["field"])
    template = "{name}{separator}{{field:>0{width}}}{extension}".format(width=width, **params)
    glob = "{name}{separator}{wildcard}{extension}".format(
        width=width, wildcard="?" * width, **params
    )
    pattern_name = re.escape(root_name)
    frame_pattern = re.compile(
        r"^{pattern_name}{separator}(\d{{{width}}}){extension}$".format(
            pattern_name=pattern_name, width=width, **params
        )
    )
    return {
        "name": root_name,
        "index": index,
        "template": template,
        "glob": glob,
        "pattern": frame_pattern,
        "width": width,
    }


def _common_str_prefix(strings: Sequence[str]) -> str:
    if not strings:
        return ""
    s1 = min(strings)
    s2 = max(strings)
    for i, ch in enumerate(s1):
        if ch != s2[i]:
            return s1[:i]
    return s1


def find_sweep(
    path: Union[PathLike, str],
    name: str = r".+?",
    filenames: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Find the disk representation of a File Series from a single Frame path.

    :param path: Full path to one Frame file.
    :param name: Optional raw regex string representing the root name of the DataSet.
    :param filenames: Optional sibling filenames to inspect instead of scanning disk.
    :returns: Dictionary containing ``"name"``, ``"index"``, ``"template"``, ``"glob"``,
        and compiled ``"pattern"``.
    """
    file_path = Path(path)
    parsed = parse_sweep_name(file_path.name, name=name)
    frame_pattern = parsed["pattern"]
    width = parsed.pop("width")

    # Handle unusual frame names without a field separator (e.g. "run20210101001.img")
    if frame_pattern and width > 6:
        sibling_names = (
            filenames
            if filenames is not None
            else [p.name for p in file_path.parent.iterdir()]
        )
        matching = [n for n in sibling_names if frame_pattern.match(n)]
        if matching:
            common_name = _common_str_prefix(matching)
            # Keep at least 3 trailing digits for the frame field
            stem_end = len(file_path.name) - len(file_path.suffix)
            if len(common_name) > stem_end - 3:
                common_name = common_name[: max(0, stem_end - 3)]
            if common_name and common_name != parsed["name"]:
                return find_sweep(file_path, name=re.escape(common_name), filenames=sibling_names)

    return parsed


def compress_sweeps(series: ArrayLike) -> list[tuple[int, int]]:
    """Compress an ordered sequence of integer Frame indices into contiguous Sweeps.

    Example: ``[1, 2, 3, 4, 6, 7, 8, 11]`` becomes ``[(1, 4), (6, 8), (11, 11)]``.

    :param series: Ordered integer Frame indices.
    :returns: List of inclusive ``(start, end)`` Sweep index pairs.
    """
    arr = numpy.asarray(series, dtype=int)
    if arr.size == 0:
        return []
    splits = numpy.where(numpy.diff(arr) > 1)[0] + 1
    return [
        (int(sweep[0]), int(sweep[-1]))
        for sweep in numpy.split(arr, splits)
        if len(sweep)
    ]
