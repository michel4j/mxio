"""Internal helper for importing ``pycbf`` without SWIG deprecation noise."""

from __future__ import annotations

import importlib
import warnings
from types import ModuleType


def import_pycbf(submodule: str | None = None) -> ModuleType:
    """Import ``pycbf`` (or a submodule) while suppressing SWIG ``DeprecationWarning``s."""
    target = f"pycbf.{submodule}" if submodule else "pycbf"
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"builtin type (SwigPyPacked|SwigPyObject|swigvarlink) has no __module__ attribute",
            category=DeprecationWarning,
        )
        return importlib.import_module(target)
