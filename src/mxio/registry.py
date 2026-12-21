"""Format plugin discovery and file identification registry."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, BinaryIO, Optional

if sys.version_info < (3, 10):
    from importlib_metadata import entry_points
else:
    from importlib.metadata import entry_points

if TYPE_CHECKING:
    from mxio.dataset import DataSet

__all__ = [
    "ensure_plugins_loaded",
    "reset_registry",
    "iter_format_classes",
    "identify_format",
]

_PLUGINS_LOADED = False


def ensure_plugins_loaded() -> None:
    """Load all registered ``mxio.plugins`` entry points once per process."""
    global _PLUGINS_LOADED
    if not _PLUGINS_LOADED:
        for plugin in entry_points(group="mxio.plugins"):
            plugin.load()
        _PLUGINS_LOADED = True


def reset_registry() -> None:
    """Reset plugin-loaded flag (intended for tests)."""
    global _PLUGINS_LOADED
    _PLUGINS_LOADED = False


def _collect_concrete_subclasses(base: type[DataSet]) -> list[type[DataSet]]:
    """Depth-first walk of concrete DataSet subclasses (deepest subclasses first)."""
    result: list[type[DataSet]] = []
    for sub in base.__subclasses__():
        # Visit children before parent so more-specific subclasses take precedence
        result.extend(_collect_concrete_subclasses(sub))
        if not getattr(sub, "__abstractmethods__", None):
            result.append(sub)
    return result


def iter_format_classes(base: type[DataSet]) -> list[type[DataSet]]:
    """Return all concrete :class:`DataSet` format classes with plugins loaded.

    :param base: Base :class:`DataSet` class whose subclasses should be collected.
    :returns: Concrete format subclasses ordered deepest-first.
    """
    ensure_plugins_loaded()
    return _collect_concrete_subclasses(base)


def identify_format(
    base: type[DataSet],
    file: BinaryIO,
    extension: str,
) -> tuple[Optional[type[DataSet]], tuple[str, ...]]:
    """Identify the best concrete :class:`DataSet` format class for ``file`` and ``extension``.

    Checks more-specific subclasses before base classes and resets stream position to 0
    between probes.

    :param base: Base :class:`DataSet` class to search under.
    :param file: Open binary stream positioned at the beginning of the file.
    :param extension: File extension including leading dot, if any.
    :returns: Two-tuple of ``(format_cls, tags)``, or ``(None, ())`` if unrecognized.
    """
    for fmt_cls in iter_format_classes(base):
        tags = fmt_cls.identify(file, extension)
        file.seek(0)
        if tags:
            return fmt_cls, tuple(tags)
    return None, ()
