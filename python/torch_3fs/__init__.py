# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import atexit
import os
from typing import Any

from ._torch_3fs import EngineConfig, probe_environment, shutdown_engines
from .io_stream import ThreeFsBufferedReader, ThreeFsBufferedWriter

atexit.register(shutdown_engines)

_VALID_MODES = ("rb", "wb")


def open(
    path: os.PathLike[str] | str,
    mode: str = "rb",
    *,
    config: EngineConfig | None = None,
    **kwargs: Any,
):
    """Open a 3FS USRBIO-backed binary stream.

    Only ``"rb"`` and ``"wb"`` are supported. The write stream is append-only
    and atoms are published via ``rename`` on ``close()``.
    """
    if mode not in _VALID_MODES:
        raise ValueError(
            "torch_3fs.open only supports binary 'rb' and 'wb' modes "
            "(3FS USRBIO does not support O_APPEND or in-place random overwrite)"
        )
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"torch_3fs.open got unexpected keyword argument(s): {unexpected}")
    if mode == "wb":
        return ThreeFsBufferedWriter(path, config=config)
    return ThreeFsBufferedReader(path, config=config)


def __getattr__(name: str) -> Any:
    if name in ("safetensors", "dcp", "deepspeed"):
        import importlib

        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EngineConfig",
    "ThreeFsBufferedReader",
    "ThreeFsBufferedWriter",
    "open",
    "probe_environment",
    "shutdown_engines",
]
